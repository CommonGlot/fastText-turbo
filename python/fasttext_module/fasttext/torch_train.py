# Supervised training with PyTorch (GPU, Apple MPS or CPU) that writes ordinary fastText models.
#
#   model = fasttext.train_supervised_torch(input="train.txt", dim=96, epoch=2, lr=0.8, minn=2, maxn=5,
#                                           bucket=2000000, minCount=20000, crop=[...], device="cuda")
#   model.save_model("model.bin")      # a normal .bin: loads in fastText-turbo and in original fastText
#
# Same arguments as train_supervised, plus device, batch_size, workers and output_lr_scale. Everything that defines
# the model comes from the C++ library, so a PyTorch-trained model is an ordinary fastText model:
# - the dictionary, the initial input matrix and the argument checks come from FastText::prepareTraining (as train()),
# - the examples come from C++ TrainFeed workers that read the file as train()'s threads do: the same tokenizer,
#   word/character/word n-gram ids, crop and normalization augmentation, and choice of the target label,
# - the trained matrices go back into the C++ model (setMatrices), so predict, test, quantize and save_model are the
#   library's own.
#
# Training follows fastText's supervised SGD: hidden = mean of the input rows, softmax over all labels, learning rate
# lr * (1 - progress) with progress counted in tokens (epoch x the tokens of the file). fastText updates after every
# example; here an update covers a batch: every input row gets the sum of its examples' gradients (each example is
# one SGD step for the few rows it touches, as in fastText), and the output matrix gets the batch's summed gradient
# times output_lr_scale (default 1 / sqrt(batch_size); 1 / batch_size is the batch mean).
#
# Losses: softmax (for now; hierarchical softmax and one-vs-all are planned). PyTorch is needed only here:
# pip install fasttext-turbo[gpu].

import math
import queue
import threading
import time

import numpy as np

from . import FastText as _ft

_STOP = object()


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover
        raise ImportError("train_supervised_torch needs PyTorch: pip install fasttext-turbo[gpu]") from e
    return torch


def _device(torch, device):
    if device not in (None, "auto"):
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    # sparse gradients (one row per feature) are not supported on MPS; the CPU is faster for them there
    return torch.device("cpu")


def train_supervised_torch(*kargs, device=None, batch_size=1024, workers=None, output_lr_scale=None,
                           row_update="mean", **kwargs):
    """Train a supervised model with PyTorch and return it as a fastText model.

    Takes the arguments of train_supervised (input, lr, dim, epoch, minCount, minn, maxn, wordNgrams, bucket, loss,
    label, seed, thread, verbose, crop, crop_prob, ..., norm_prob) plus:
      device: "cuda", "cuda:1", "mps", "cpu" or None (CUDA if available, else CPU),
      batch_size: examples per update (default 1024),
      workers: C++ threads reading examples (default: `thread`),
      output_lr_scale: factor on the output matrix's summed batch gradient (default 1 / sqrt(batch_size)),
      row_update: "mean" (default): an input row gets the mean of the gradients of its occurrences in the batch,
        so a row used once is updated as by fastText and a row in every example (</s>, frequent words) cannot
        overshoot; "sum": the sum, i.e. one fastText step per occurrence, all from the same weights.
    """
    torch = _torch()
    args, manually_set = _ft.read_args(kargs, kwargs, _ft.supervised_arg_names, _ft.supervised_default)
    if args.get("autotuneValidationFile"):
        raise ValueError("autotune is not supported by train_supervised_torch")
    a = _ft._build_args(args, manually_set)
    if a.loss != _ft.loss_name.softmax:
        raise NotImplementedError("train_supervised_torch supports loss='softmax' for now")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if row_update not in ("mean", "sum"):
        raise ValueError('row_update must be "mean" or "sum"')
    ft = _ft._FastText(args=a)
    ft.f.prepareTraining(a)
    a = ft.f.getArgs()
    ntokens = ft.f.trainingTokens()
    total = a.epoch * ntokens
    dev = _device(torch, device)
    scale = (1.0 / math.sqrt(batch_size)) if output_lr_scale is None else float(output_lr_scale)
    torch.manual_seed(a.seed)

    inp = np.array(ft.f.getInputMatrix(), copy=True)  # fastText's own initialization (uniform +-1/dim)
    out = np.array(ft.f.getOutputMatrix(), copy=True)  # zeros, [labels, dim]
    emb = torch.nn.EmbeddingBag.from_pretrained(torch.from_numpy(inp), freeze=False, mode="mean", sparse=True).to(dev)
    W = torch.nn.Parameter(torch.from_numpy(out).to(dev))

    n_workers = max(1, int(workers or a.thread or 1))
    q = queue.Queue(maxsize=4 * n_workers)
    stop = threading.Event()

    def feed(w):
        f = _ft.fasttext.TrainFeed(ft.f, w, n_workers)
        try:
            while not stop.is_set():
                q.put(f.next(batch_size))
        except Exception as e:  # pragma: no cover - surfaced in the main thread
            q.put(e)

    threads = [threading.Thread(target=feed, args=(w,), daemon=True) for w in range(n_workers)]
    for t in threads:
        t.start()

    seen, steps, loss_avg, t0 = 0, 0, None, time.time()
    report_every = max(1, int(total // 50))
    next_report = report_every
    try:
        while seen < total:
            item = q.get()
            if isinstance(item, Exception):
                raise item
            ids, offsets, targets, _, tokens = item
            lr = a.lr * (1.0 - seen / total)
            ids_t = torch.from_numpy(ids.astype(np.int64)).to(dev, non_blocking=True)
            off_t = torch.from_numpy(offsets).to(dev, non_blocking=True)
            y = torch.from_numpy(targets.astype(np.int64)).to(dev, non_blocking=True)
            h = emb(ids_t, off_t)
            logits = h @ W.t()
            loss = torch.nn.functional.cross_entropy(logits, y, reduction="sum")
            emb.weight.grad = None
            W.grad = None
            loss.backward()
            with torch.no_grad():
                g = emb.weight.grad.coalesce()
                rows, vals = g.indices()[0], g.values()
                if row_update == "mean":
                    vals = vals / torch.bincount(ids_t, minlength=emb.weight.shape[0])[rows].unsqueeze(1).to(vals.dtype)
                emb.weight.index_add_(0, rows, vals, alpha=-lr)
                W.add_(W.grad, alpha=-lr * scale)
            seen += tokens
            steps += 1
            l = loss.item() / len(targets)
            loss_avg = l if loss_avg is None else 0.98 * loss_avg + 0.02 * l
            if not math.isfinite(l):
                raise RuntimeError("loss is not finite; lower lr or output_lr_scale")
            if a.verbose >= 2 and seen >= next_report:
                next_report += report_every
                rate = seen / max(1e-9, time.time() - t0) / max(1, a.thread)
                print(f"\rProgress: {100 * min(1, seen / total):5.1f}% words/sec/thread: {rate:9.0f} "
                      f"lr: {lr:9.6f} avg.loss: {loss_avg:9.6f}", end="", flush=True)
    finally:
        stop.set()
        while True:  # unblock the feeders
            try:
                q.get_nowait()
            except queue.Empty:
                break
        for t in threads:
            t.join(timeout=5)
    if a.verbose >= 2:
        print()

    ft.f.setMatrices(np.ascontiguousarray(emb.weight.detach().cpu().numpy(), dtype=np.float32),
                     np.ascontiguousarray(W.detach().cpu().numpy(), dtype=np.float32))
    ft.set_args(ft.f.getArgs())
    return ft
