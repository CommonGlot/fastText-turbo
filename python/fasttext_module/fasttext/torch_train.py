# Supervised training with PyTorch (GPUs, Apple MPS or CPU) that writes ordinary fastText models.
#
#   model = fasttext.train_supervised_torch(input="train.txt", dim=96, epoch=2, lr=0.8, minn=2, maxn=5,
#                                           bucket=2000000, minCount=20000, crop=[...], device="cuda")
#   model.save_model("model.bin")      # a normal .bin: loads in fastText-turbo and in original fastText
#
# Same arguments as train_supervised, plus device, batch_size, workers, output_lr_scale, row_update and sync_every.
# Everything that defines the model comes from the C++ library, so a PyTorch-trained model is an ordinary fastText
# model:
# - the dictionary, the initial input matrix and the argument checks come from FastText::prepareTraining (as train()),
# - the examples come from C++ TrainFeed workers that read the file as train()'s threads do: the same tokenizer,
#   word/character/word n-gram ids, crop and normalization augmentation, and choice of the target label,
# - the hierarchical-softmax tree is the library's own (built from the same label counts),
# - the trained matrices go back into the C++ model (setMatrices), so predict, test, quantize and save_model are the
#   library's own.
#
# Training follows fastText's supervised SGD: hidden = mean of the input rows; loss softmax over all labels,
# hierarchical softmax (binary logistic losses along the label's path in the tree) or one-vs-all (a binary logistic
# loss for every label); learning rate lr * (1 - progress), progress counted in tokens (epoch x the tokens of the
# file). fastText updates after every example; here an update covers a batch: every input row gets the mean of the
# gradients of its occurrences in the batch (row_update="mean"; "sum" = one fastText step per occurrence, all from
# the same weights), and the output matrix gets the batch's summed gradient times output_lr_scale (default
# 1 / sqrt(batch_size)).
#
# optimizer="adagrad" or "adam" replace fastText's SGD by adaptive per-parameter steps (lr is then that optimizer's
# learning rate); with many labels and large batches they learn much better than batched SGD. warmup ramps the
# learning rate up over the first share of training.
#
# Several devices (device=["cuda:0", "cuda:1", ...] or "cuda:all"): local SGD. Each device trains a copy of the model
# on its share of the examples; every sync_every updates the copies are merged. merge="mean" (default): plain averaging, with
# NCCL on CUDA. merge="touched": an input row gets the mean change of the copies that changed it, and an output
# (label) row the changes of the copies weighted by how many lines of that label each saw, so a row seen on one
# device keeps its whole update; it keeps a second copy of the weights per device. In our tests (a GlotLID subset
# with 40 lines for each of 178 labels, three seeds, and the eight Bag of Tricks datasets) both gave the same
# accuracy, so the cheaper mean is the default. The learning-rate schedule
# counts the tokens of all devices.
#
# PyTorch is needed only here: pip install fasttext-turbo[gpu].

import math
import queue
import threading
import time

import numpy as np

from . import FastText as _ft


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover
        raise ImportError("train_supervised_torch needs PyTorch: pip install fasttext-turbo[gpu]") from e
    return torch


def _devices(torch, device):
    if isinstance(device, (list, tuple)):
        return [torch.device(d) for d in device]
    if device == "cuda:all":
        n = torch.cuda.device_count()
        if n == 0:
            raise ValueError("device='cuda:all' but no CUDA device is available")
        return [torch.device("cuda", i) for i in range(n)]
    if device not in (None, "auto"):
        return [torch.device(device)]
    if torch.cuda.is_available():
        return [torch.device("cuda")]
    # sparse gradients (one row per feature) are not supported on MPS; the CPU is faster for them there
    return [torch.device("cpu")]


class _Replica:
    """One copy of the model on one device, and its update step."""

    def __init__(self, torch, dev, inp, out, loss, tree, optimizer, track=False):
        self.torch, self.dev, self.loss, self.optimizer = torch, dev, loss, optimizer
        self.emb = torch.nn.EmbeddingBag.from_pretrained(
            torch.from_numpy(inp.copy()), freeze=False, mode="mean", sparse=True).to(dev)
        self.W = torch.nn.Parameter(torch.from_numpy(out.copy()).to(dev))
        # for merge="touched": the weights at the last merge and the lines per label seen since
        self.track = track
        if track:
            self.start_emb = self.emb.weight.detach().clone()
            self.start_W = self.W.detach().clone()
            self.pos = torch.zeros(out.shape[0], device=dev)
        if optimizer == "adagrad":
            self.opts = [torch.optim.Adagrad([self.emb.weight], lr=1.0), torch.optim.Adagrad([self.W], lr=1.0)]
        elif optimizer == "adam":
            self.opts = [torch.optim.SparseAdam([self.emb.weight], lr=1.0), torch.optim.Adam([self.W], lr=1.0)]
        else:
            self.opts = None
        if loss == "hs":
            paths, codes = tree
            depth = max((len(p) for p in paths), default=0)
            n = len(paths)
            P = np.zeros((n, max(depth, 1)), dtype=np.int64)
            C = np.zeros((n, max(depth, 1)), dtype=np.float32)
            M = np.zeros((n, max(depth, 1)), dtype=np.float32)
            for i, (p, c) in enumerate(zip(paths, codes)):
                P[i, :len(p)] = p
                C[i, :len(c)] = c
                M[i, :len(p)] = 1.0
            self.P, self.C, self.M = (torch.from_numpy(x).to(dev) for x in (P, C, M))

    def to_device(self, batch):
        """A feed batch as tensors on this replica's device (int32 ids and offsets, copied through pinned memory
        on CUDA so the copy overlaps with the running step)."""
        torch = self.torch
        ids, offsets, targets, target_offsets, tokens = batch
        pin = self.dev.type == "cuda"

        def put(x):
            t = torch.from_numpy(np.ascontiguousarray(x))
            return (t.pin_memory() if pin else t).to(self.dev, non_blocking=pin)

        b = len(offsets)
        out = {"ids": put(ids), "offsets": put(offsets.astype(np.int32)), "b": b, "tokens": tokens}
        if self.loss == "ova":
            counts = np.diff(np.append(target_offsets, len(targets)))
            out["rows"] = put(np.repeat(np.arange(b, dtype=np.int64), counts))
            out["cols"] = put(targets.astype(np.int64))
        else:
            out["y"] = put(targets.astype(np.int64))
        return out

    def step(self, d, lr, scale, row_update):
        """One update on a batch from to_device. Returns the summed loss as a device tensor (no synchronization)."""
        torch, F = self.torch, self.torch.nn.functional
        ids_t, b = d["ids"], d["b"]
        h = self.emb(ids_t, d["offsets"])
        if self.loss == "softmax":
            loss = F.cross_entropy(h @ self.W.t(), d["y"], reduction="sum")
        elif self.loss == "hs":
            y = d["y"]
            nodes, codes, mask = self.P[y], self.C[y], self.M[y]
            logits = (self.W[nodes] * h.unsqueeze(1)).sum(-1)
            loss = F.binary_cross_entropy_with_logits(logits, codes, weight=mask, reduction="sum")
        else:  # ova: every label is a binary problem; the line's labels are the positives
            Y = torch.zeros((b, self.W.shape[0]), device=self.dev)
            Y[d["rows"], d["cols"]] = 1.0
            loss = F.binary_cross_entropy_with_logits(h @ self.W.t(), Y, reduction="sum")
        if self.track:
            y = d["y"] if self.loss != "ova" else d["cols"]
            self.pos += torch.bincount(y, minlength=self.pos.shape[0]).to(self.pos.dtype)
        self.emb.weight.grad = None
        self.W.grad = None
        if self.opts is not None:
            # adaptive optimizers: per-parameter step sizes, so no hand scaling; adam on the mean loss
            (loss / b if self.optimizer == "adam" else loss).backward()
            for o in self.opts:
                for g in o.param_groups:
                    g["lr"] = lr
                o.step()
            return loss.detach()
        loss.backward()
        with torch.no_grad():
            g = self.emb.weight.grad.coalesce()
            rows, vals = g.indices()[0], g.values()
            if row_update == "mean":
                cnt = torch.bincount(ids_t, minlength=self.emb.weight.shape[0])[rows]
                vals = vals / cnt.unsqueeze(1).to(vals.dtype)
            self.emb.weight.index_add_(0, rows, vals, alpha=-lr)
            self.W.add_(self.W.grad, alpha=-lr * scale)
        return loss.detach()


def _average(torch, replicas):
    """merge="mean": set every replica's weights to the mean of all replicas (on the first replica's device)."""
    with torch.no_grad():
        for get in (lambda r: r.emb.weight, lambda r: r.W):
            acc = get(replicas[0]).detach().clone()
            for r in replicas[1:]:
                acc += get(r).detach().to(acc.device)
            acc /= len(replicas)
            for r in replicas:
                get(r).copy_(acc.to(r.dev))


def _average_comm(torch, replicas):
    """merge="mean" on distinct CUDA devices: one NCCL reduce of each matrix onto the first device, divided by the
    number of copies, and one broadcast. The same mean as _average; sums run in another order, so the last float
    digits can differ."""
    import torch.cuda.comm as comm

    with torch.no_grad():
        devs = [r.dev.index for r in replicas]
        for get in (lambda r: r.emb.weight, lambda r: r.W):
            acc = comm.reduce_add([get(r).detach() for r in replicas], destination=devs[0])
            acc.div_(len(replicas))
            comm.broadcast(acc, out=[get(r).data for r in replicas])
            del acc


def _merge_touched_comm(torch, replicas):
    """merge="touched" on CUDA devices with collectives (torch.cuda.comm, NCCL): every device takes its change
    since the last merge and marks the rows it changed; the changes and marks are summed onto the first device in
    one reduce, the new rows are start + sum / marks there and are broadcast to every copy. The same update as
    _merge_touched, which moves every block through the first device in turn; sums run in another order, so the
    last float digits can differ."""
    import torch.cuda.comm as comm

    with torch.no_grad():
        r0 = replicas[0]
        devs = [r.dev.index for r in replicas]
        deltas = [r.emb.weight.detach() - r.start_emb for r in replicas]
        marks = [d.ne(0).any(1).to(torch.float32) for d in deltas]
        acc = comm.reduce_add(deltas, destination=devs[0])
        del deltas
        cnt = comm.reduce_add(marks, destination=devs[0])
        del marks
        r0.start_emb.add_(acc.div_(cnt.clamp_(min=1).unsqueeze(1)))
        del acc, cnt
        comm.broadcast(r0.start_emb, out=[r.start_emb for r in replicas])
        for r in replicas:
            r.emb.weight.data.copy_(r.start_emb)
        # labels: as in _merge_touched (a small matrix)
        dev0 = r0.dev
        pos = torch.stack([r.pos.to(dev0) for r in replicas])  # [replicas, labels]
        tot = pos.sum(0)
        w = torch.where(tot > 0, pos / tot.clamp(min=1), torch.full_like(pos, 1.0 / len(replicas)))
        new_W = r0.start_W.clone()
        for i, r in enumerate(replicas):
            new_W += w[i].unsqueeze(1) * (r.W.detach() - r.start_W).to(dev0)
        for r in replicas:
            r.W.copy_(new_W.to(r.dev))
            r.start_W.copy_(r.W)
            r.pos.zero_()


def _merge_touched(torch, replicas, block=262144):
    """merge="touched": from the weights at the last merge, add for every input row the mean change of the replicas
    that changed it, and for every label row the replicas' changes weighted by the lines of that label each saw
    (plain mean when none saw one). A rare label or n-gram trained on one device keeps its whole update. The input
    matrix is merged in blocks of rows, so the merge needs little memory beyond the copies themselves."""
    with torch.no_grad():
        r0 = replicas[0]
        dev0 = r0.dev
        rows = r0.emb.weight.shape[0]
        for a in range(0, rows, block):
            b = min(rows, a + block)
            start = r0.start_emb[a:b]
            acc = torch.zeros_like(start)
            cnt = torch.zeros(b - a, device=dev0)
            for r in replicas:
                delta = (r.emb.weight[a:b] - r.start_emb[a:b]).to(dev0)
                acc += delta
                cnt += (delta != 0).any(1).to(cnt.dtype)
                del delta
            new = start + acc / cnt.clamp(min=1).unsqueeze(1)
            for r in replicas:
                r.emb.weight[a:b].copy_(new.to(r.dev))
                r.start_emb[a:b].copy_(new.to(r.dev))
            del acc, cnt, new
        pos = torch.stack([r.pos.to(dev0) for r in replicas])  # [replicas, labels]
        tot = pos.sum(0)
        w = torch.where(tot > 0, pos / tot.clamp(min=1), torch.full_like(pos, 1.0 / len(replicas)))
        new_W = r0.start_W.clone()
        for i, r in enumerate(replicas):
            new_W += w[i].unsqueeze(1) * (r.W.detach() - r.start_W).to(dev0)
        for r in replicas:
            r.W.copy_(new_W.to(r.dev))
            r.start_W.copy_(r.W)
            r.pos.zero_()

def train_supervised_torch(*kargs, device=None, batch_size=1024, workers=None, output_lr_scale=None,
                           row_update="mean", sync_every=200, optimizer="sgd", warmup=0.01, dictionary=None,
                           merge="mean", **kwargs):
    """Train a supervised model with PyTorch and return it as a fastText model.

    Takes the arguments of train_supervised (input, lr, dim, epoch, minCount, minn, maxn, wordNgrams, bucket,
    loss = softmax | hs | ova, label, seed, thread, verbose, crop, crop_prob, ..., norm_prob) plus:
      device: "cuda", "cuda:1", "mps", "cpu", a list of devices, "cuda:all" (every GPU), or None (CUDA if available,
        else CPU),
      batch_size: examples per update and device (default 1024),
      workers: C++ threads reading examples (default: `thread`),
      output_lr_scale: factor on the output matrix's summed batch gradient (default 1 / sqrt(batch_size)),
      row_update: "mean" (default): an input row gets the mean of the gradients of its occurrences in the batch,
        so a row used once is updated as by fastText and a row in every example (</s>, frequent words) cannot
        overshoot; "sum": the sum, i.e. one fastText step per occurrence, all from the same weights,
      sync_every: with several devices, updates per device between two averages of the copies (default 200),
      optimizer: "sgd" (fastText's update, default), "adagrad" or "adam" (adaptive per-parameter steps; better with
        many labels and large batches; lr then is the optimizer's learning rate, e.g. 0.1-0.5 for adagrad and
        about 1e-3-1e-2 for adam),
      warmup: share of training over which the learning rate ramps up from 0 before the linear decay (default 0.01),
      dictionary: a file to cache the dictionary in: read when it was built from the same input file with the same
        dictionary settings, otherwise built (single-threaded, minutes on large corpora) and written there.
      merge: with several devices, "mean" (default) or "touched" (see the module notes).
      workers defaults to `thread`, at least 3 C++ feed threads per device (one thread makes ~180k GlotLID lines/s
        with crops; an L40S trains ~580k/s, four in one process ~2M/s).
    """
    torch = _torch()
    args, manually_set = _ft.read_args(kargs, kwargs, _ft.supervised_arg_names, _ft.supervised_default)
    if args.get("autotuneValidationFile"):
        raise ValueError("autotune is not supported by train_supervised_torch")
    a = _ft._build_args(args, manually_set)
    losses = {_ft.loss_name.softmax: "softmax", _ft.loss_name.hs: "hs", _ft.loss_name.ova: "ova"}
    if a.loss not in losses:
        raise NotImplementedError("train_supervised_torch supports loss='softmax', 'hs' and 'ova'")
    loss = losses[a.loss]
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if row_update not in ("mean", "sum"):
        raise ValueError('row_update must be "mean" or "sum"')
    if sync_every < 1:
        raise ValueError("sync_every must be >= 1")
    if optimizer not in ("sgd", "adagrad", "adam"):
        raise ValueError('optimizer must be "sgd", "adagrad" or "adam"')
    if not 0.0 <= warmup < 1.0:
        raise ValueError("warmup must be in [0, 1)")
    if merge not in ("touched", "mean"):
        raise ValueError('merge must be "touched" or "mean"')
    ft = _ft._FastText(args=a)
    ft.f.prepareTraining(a, dictionary or "")
    a = ft.f.getArgs()
    ntokens = ft.f.trainingTokens()
    total = a.epoch * ntokens
    devs = _devices(torch, device)
    scale = (1.0 / math.sqrt(batch_size)) if output_lr_scale is None else float(output_lr_scale)
    torch.manual_seed(a.seed)

    inp = np.array(ft.f.getInputMatrix(), copy=True)  # fastText's own initialization (uniform +-1/dim)
    out = np.array(ft.f.getOutputMatrix(), copy=True)  # zeros, [labels, dim]
    tree = ft.f.hierarchicalSoftmaxTree() if loss == "hs" else None
    track = len(devs) > 1 and merge == "touched"
    replicas = [_Replica(torch, d, inp, out, loss, tree, optimizer, track) for d in devs]
    comm_ok = all(d.type == "cuda" for d in devs) and len({d.index for d in devs}) == len(devs)
    if not track:
        merge_fn = _average_comm if comm_ok and len(devs) > 1 else _average
    elif comm_ok:
        merge_fn = _merge_touched_comm
    else:
        merge_fn = _merge_touched

    n_workers = max(1, int(workers or max(3 * len(devs), a.thread)))
    q = queue.Queue(maxsize=4 * n_workers + 2 * len(devs))
    stop = threading.Event()

    def feed(w):
        f = _ft.fasttext.TrainFeed(ft.f, w, n_workers)
        try:
            while not stop.is_set():
                item = f.next(batch_size)
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        pass
        except Exception as e:  # pragma: no cover - surfaced by the trainers
            q.put(e)

    feeders = [threading.Thread(target=feed, args=(w,), daemon=True) for w in range(n_workers)]
    for t in feeders:
        t.start()

    lock = threading.Lock()
    state = {"seen": 0, "loss": None, "error": None, "next_report": max(1, int(total // 50))}
    t0 = time.time()
    barrier = threading.Barrier(len(replicas), action=lambda: merge_fn(torch, replicas)) if len(replicas) > 1 else None

    def prefetch(r):
        """Moves batches from the shared feed queue to this replica's device ahead of the step."""
        try:
            while not stop.is_set():
                try:
                    item = q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if isinstance(item, Exception):
                    r.ready.put(item)
                    return
                d = r.to_device(item)
                while not stop.is_set():
                    try:
                        r.ready.put(d, timeout=0.1)
                        break
                    except queue.Full:
                        pass
        except Exception as e:  # pragma: no cover
            r.ready.put(e)

    def run(r):
        steps, pending, pending_n = 0, [], 0
        try:
            while True:
                with lock:
                    if state["seen"] >= total or state["error"] is not None:
                        break
                    progress = state["seen"] / total
                    lr = a.lr * (1.0 - progress) * (min(1.0, progress / warmup) if warmup > 0 else 1.0)
                    lr = max(lr, a.lr * 1e-4) if progress < warmup else lr
                d = r.ready.get()
                if isinstance(d, Exception):
                    raise d
                pending.append(r.step(d, lr, scale, row_update))
                pending_n += d["b"]
                with lock:
                    state["seen"] += d["tokens"]
                steps += 1
                # read the loss only now and then: .item() makes the CPU wait for the GPU
                if steps % 50 == 0:
                    lv = r.torch.stack(pending).sum().item() / max(1, pending_n)
                    pending, pending_n = [], 0
                    if not math.isfinite(lv):
                        raise RuntimeError("loss is not finite; lower lr or output_lr_scale")
                    with lock:
                        state["loss"] = lv if state["loss"] is None else 0.9 * state["loss"] + 0.1 * lv
                        if a.verbose >= 2 and state["seen"] >= state["next_report"]:
                            state["next_report"] += max(1, int(total // 50))
                            rate = state["seen"] / max(1e-9, time.time() - t0) / max(1, a.thread)
                            print(f"\rProgress: {100 * min(1, state['seen'] / total):5.1f}% words/sec/thread: "
                                  f"{rate:9.0f} lr: {lr:9.6f} avg.loss: {state['loss']:9.6f}", end="", flush=True)
                if barrier is not None and steps % sync_every == 0:
                    barrier.wait()
            if pending:
                lv = r.torch.stack(pending).sum().item() / max(1, pending_n)
                if not math.isfinite(lv):
                    raise RuntimeError("loss is not finite; lower lr or output_lr_scale")
        except threading.BrokenBarrierError:
            pass
        except Exception as e:
            with lock:
                state["error"] = e
            if barrier is not None:
                barrier.abort()
        finally:
            # a replica that stops leaves the others free to stop at their next sync
            if barrier is not None:
                barrier.abort()

    for r in replicas:
        r.ready = queue.Queue(maxsize=3)
    prefetchers = [threading.Thread(target=prefetch, args=(r,), daemon=True) for r in replicas]
    for t in prefetchers:
        t.start()

    try:
        if len(replicas) == 1:
            run(replicas[0])
        else:
            trainers = [threading.Thread(target=run, args=(r,)) for r in replicas]
            for t in trainers:
                t.start()
            for t in trainers:
                t.join()
            if state["error"] is None:
                merge_fn(torch, replicas)
    finally:
        stop.set()
        for t in feeders + prefetchers:
            t.join(timeout=5)
    if state["error"] is not None:
        raise state["error"]
    if a.verbose >= 2:
        print()

    r = replicas[0]
    ft.f.setMatrices(np.ascontiguousarray(r.emb.weight.detach().cpu().numpy(), dtype=np.float32),
                     np.ascontiguousarray(r.W.detach().cpu().numpy(), dtype=np.float32))
    ft.set_args(ft.f.getArgs())
    return ft
