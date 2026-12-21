# Prediction on GPUs (or any PyTorch device): FastText.predict(..., device=...). PyTorch is needed only here.
#
# Every model fastText can predict with runs here: softmax, hierarchical softmax, one-vs-all and negative
# sampling losses; character and word n-grams; quantized models (their matrices are rebuilt as floats once,
# row by row as fastText's addRowToVector gives them, and pruned n-gram buckets go through the prune map).
#
# Two ways to build the features, both with the CPU predict's labels (_plan decides once per model and devices):
# - "device" (all devices CUDA, Triton installed): the devices do all the work. A driver thread takes the next
#   batch, copies its lines' UTF-8 into pinned memory (getBytesList, C++ threads without the GIL), and its device
#   builds the features and their average (gpu_kernels.py).
# - "cpu" (any other device, or features="cpu"): the CPU builds each line's features (getFeaturesList) in C++
#   threads, and each device averages the input rows (an embedding bag).
# Then both share one output step (_top): softmax (cuBLAS GEMM, fp32, and one pass for the top label and its
# probability), hierarchical softmax (every leaf's log-probability, root first) or the sigmoid of each label
# (one-vs-all and negative sampling, fastText's sigmoid table).
# Batches go to whichever device is free, so faster devices take more of them. Each driver turns its batches
# into the result, so that work overlaps with the next batches. The driver waits for its device on an event
# without spinning, so the CPU stays free for the other drivers.
#
# Memory: the model is copied to every device (a clear error if it does not fit). Unless batch_size is
# given, the batch is sized from each device's free memory after the model is loaded.
#
# The result has the CPU predict's format and semantics: labels below the threshold are dropped (the
# threshold is on the probability, as in fastText), probabilities carry fastText's +1e-5 (predict returns
# exp(log(p + 1e-5))), and a line without features gets no prediction. Probabilities differ from the CPU's
# in the last float digits because the device sums in another order. as_arrays=True gives two arrays
# instead of lists: label ids (int32, n x k, -1 where no label) and probabilities (float32, 0 there).

import gc
import queue
import threading
import time

import numpy as np

_STOP = object()
# 16k-32k lines per batch were fastest on Tesla T4s (GlotLID v4, 2,060 labels); 64k was 13% slower.
MIN_BATCH, MAX_BATCH = 256, 32768
FEATURES_PER_LINE = 1024  # for sizing batches: GlotLID v4 averages ~650 rows per CommonLID line
HEAD_CHUNK = 4096  # lines per step of the hs and sigmoid output layers (bounds their temporaries)
# Automatic batches also hold at most about this much text (32,768 CommonLID lines of ~300 bytes), so that
# documents make many batches and every device gets some.
BATCH_TEXT = 32768 * 300
SPLIT_MIN = 8192  # lines; a smaller input runs as one batch (its setup on more devices costs more)
# features=None on one device with 32+ CPU threads: a model with word n-grams, no character n-grams and fewer
# than CPU_VOCAB words gets the features of short lines (mean under CPU_CHARS characters) from the CPU (A100, 32
# threads, 300-byte lines: Atlantic-CC 1.15-1.3x faster, the Dolma NSFW/hate models up to 1.12x; register with 852k
# words and every larger vocabulary is faster on the device; on 3.9 KB documents, on four devices and with 16
# threads (2080 Ti) the device is faster for every model, up to 2.3x)
CPU_VOCAB, CPU_THREADS, CPU_CHARS = 500000, 32, 1000


def drivers_per_device(on_device, threads):
    """Driver threads per device, each on its own stream (1-4 L40S, 4-48 CPU threads, GlotLID v4): 3 with the
    features on the device; with the features on the CPU 2 (3 with 32+ CPU threads: 9% faster on one device)."""
    return 3 if on_device or threads >= 32 else 2


def feature_pipelines(threads, ndev):
    """CPU feature pipelines (features on the CPU): fitted on 1-4 L40S x 4-48 threads (within 7% of the best
    count everywhere): one below 12 threads; else one more than the devices, at most 4, at least 5 threads each."""
    return 1 if threads < 12 else max(1, min(ndev + 1, 4, threads // 5))


def _torch():
    try:
        import torch
    except ImportError as e:
        raise ImportError("predict(..., device=...) needs PyTorch: pip install fasttext-turbo[gpu] "
                          "(or install torch for your CUDA version)") from e
    return torch


def _oom_types(torch):
    return tuple(t for t in (getattr(torch, "OutOfMemoryError", None),
                             getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)) if t)


_OUTPUT = {"softmax": "softmax", "hs": "hs", "ova": "sigmoid", "ns": "sigmoid"}


def _matrices(model):
    """Input and output matrices as float32 arrays; quantized ones are rebuilt from their codes."""
    if model.is_quantized():
        return model.f.getDenseRows(False), model.f.getDenseRows(True)
    return (np.ascontiguousarray(model.get_input_matrix(), dtype=np.float32),
            np.ascontiguousarray(model.get_output_matrix(), dtype=np.float32))


class _DeviceModel:
    """A model's matrices on each device, kept for later calls, and what runs where."""

    def __init__(self, model, devices):
        torch = _torch()
        loss = model.f.getArgs().loss.name
        if loss not in _OUTPUT:
            raise ValueError("predict on a device supports softmax, hs, ova and ns models (this one uses %s)" % loss)
        self.output = _OUTPUT[loss]
        self.devices = [torch.device(d) for d in devices]
        inp, out = (torch.from_numpy(x) for x in _matrices(model))
        self.dim, self.nlab = inp.shape[1], out.shape[0]
        self.nwords = inp.shape[0] - model.f.getArgs().bucket  # input rows: words, then the hash buckets
        need = (inp.numel() + out.numel()) * 4
        self.bags, self.outs, self.auto_batch = [], [], []
        for d in self.devices:
            try:
                self.bags.append(torch.nn.EmbeddingBag.from_pretrained(inp.to(d), mode="mean", freeze=True))
                self.outs.append(out.to(d))
            except _oom_types(torch) as e:
                raise MemoryError("the model (%.1f GB) does not fit on %s; use a device with more memory "
                                  "or the CPU (device=None)" % (need / 2 ** 30, d)) from e
            self.auto_batch.append(self._batch_for(torch, d))
        self.key = tuple(devices)
        self.cuda = all(d.type == "cuda" for d in self.devices)
        self.kernels = None  # gpu_kernels when every device is CUDA and Triton imports
        if self.cuda:
            try:
                from . import gpu_kernels
                self.kernels = gpu_kernels
            except ImportError:
                pass
        self.feats = None  # gpu_kernels.DeviceFeatures per device, built on first use
        self.dev_ok = None  # result of the first-use check of the feature kernel
        self.bufs = None
        if self.output == "hs":
            idx = _hs_paths(model.get_labels(include_freq=True)[1])
            dt = torch.int32 if self.kernels else torch.int64
            self.hs_idx = [torch.from_numpy(idx).to(d, dt) for d in self.devices]
        elif self.output == "sigmoid":
            self.sig = [torch.from_numpy(_sigmoid_table()).to(d) for d in self.devices]

    def features_on_device(self, model):
        if self.feats is None:
            vocab = model.f.getVocabTable()  # built once (C++, without the Python lock), copied to each device
            self.feats = [self.kernels.DeviceFeatures(model, d, bag.weight, vocab)
                          for d, bag in zip(self.devices, self.bags)]
        return self.feats

    def _batch_for(self, torch, d):
        """Lines per batch so that a batch uses at most a quarter of the device's free memory: per line
        the logits, a logsumexp temporary of the same size and the top k (3 x labels floats), the feature
        ids and the hidden vector."""
        per_line = 4 * (3 * self.nlab + 2 * FEATURES_PER_LINE + 2 * self.dim)
        if d.type == "cuda":
            free, _ = torch.cuda.mem_get_info(d)
        elif d.type == "mps" and hasattr(torch.mps, "recommended_max_memory"):
            # Apple GPUs share the system memory; Metal's recommended working set minus what is in use.
            free = max(0, torch.mps.recommended_max_memory() - torch.mps.current_allocated_memory())
        else:
            free = 2 ** 30  # CPU and other devices: no reliable free-memory query; 1 GB of work memory
        return int(max(MIN_BATCH, min(MAX_BATCH, free // 4 // per_line)))


def _top(torch, g, w, hid, kk, logits=None, lab=None, p=None):
    """The output step, shared by both pipelines: top-k label ids (int32) and probabilities (without fastText's
    +1e-5) of the hidden vectors hid [m, dim] on device w, as the CPU predict computes them. Softmax: one GEMM,
    then one pass for the top label (k = 1, CUDA) or top k and logsumexp. hs: every leaf's log-probability (the
    sum of log(sigmoid + 1e-5) from the root down, in float). sigmoid (ova, ns): fastText's table sigmoid of each
    label. logits, lab, p: optional output buffers (softmax uses logits [m, labels])."""
    dev, out = g.devices[w], g.outs[w]
    m = hid.shape[0]
    if lab is None:
        lab = torch.empty((m, kk), dtype=torch.int32, device=dev)
        p = torch.empty((m, kk), dtype=torch.float32, device=dev)
    if g.output == "softmax":
        logits = torch.mm(hid, out.T, out=logits) if logits is not None else hid @ out.T
        if kk == 1 and g.kernels:
            g.kernels.top1(logits, lab, p)
        else:
            top, ids = torch.topk(logits, kk, dim=1)
            torch.exp(top - torch.logsumexp(logits, dim=1, keepdim=True), out=p)
            lab.copy_(ids)
        return lab, p
    if g.output == "hs" and kk == 1 and g.kernels:
        # the whole batch in three launches: the GEMM, the log terms (2 x labels floats per line, within the
        # memory per line of the batch size) and the best leaf without the leaves' scores
        g.kernels.hs_top1(hid @ out[:g.nlab - 1].T, g.hs_idx[w], lab, p)
        return lab, p
    f64 = torch.float32 if dev.type == "mps" else torch.float64  # mps has no float64
    labs, ps = [], []
    for a in range(0, m, HEAD_CHUNK):
        h = hid[a:a + HEAD_CHUNK]
        if g.output == "hs":
            x = h @ out[:g.nlab - 1].T  # the internal nodes
            if g.kernels:
                score = g.kernels.hs_scores(x, g.hs_idx[w])
            else:  # PyTorch, one tree level at a time
                f = (1.0 / (1 + torch.exp((-x).to(f64)).float()).to(f64)).float()
                right = torch.log(f.to(f64) + 1e-5).float()
                left = torch.log((1.0 - f.to(f64)).float().to(f64) + 1e-5).float()
                terms = torch.cat([torch.stack([left, right], 2).reshape(h.shape[0], -1),
                                   torch.zeros((h.shape[0], 1), dtype=torch.float32, device=dev)], 1)
                score = torch.zeros((h.shape[0], g.nlab), dtype=torch.float32, device=dev)
                for j in range(g.hs_idx[w].shape[1]):  # root first, as the CPU adds them
                    score += terms[:, g.hs_idx[w][:, j]]
            top, ids = torch.topk(score, kk, dim=1)
            pk = (torch.exp(top.to(f64)) - 1e-5).float()
        else:
            x = h @ out.T
            i = ((x + 8.0) * 512.0 / 8.0 / 2.0).clamp(0, 512).long()
            pr = torch.where(x < -8, 0.0, torch.where(x > 8, 1.0, g.sig[w][i]))
            # sigmoids saturate, so labels often tie; among equal probabilities the CPU (findKBest) puts the
            # larger label id first: a stable sort of the labels in reverse order gives the same order
            if kk == 1:
                ids = (g.nlab - 1) - torch.argmax(torch.flip(pr, [1]), dim=1, keepdim=True)
                pk = torch.gather(pr, 1, ids)
            else:
                pk, ids = torch.sort(torch.flip(pr, [1]), dim=1, descending=True, stable=True)
                pk, ids = pk[:, :kk], (g.nlab - 1) - ids[:, :kk]
        labs.append(ids)
        ps.append(pk)
    # one join and copy per batch: a copy per chunk costs launches, which the drivers pay for under the GIL
    lab.copy_(labs[0] if len(labs) == 1 else torch.cat(labs))
    p.copy_(ps[0] if len(ps) == 1 else torch.cat(ps))
    return lab, p


def _hs_paths(counts):
    """fastText's Huffman tree (HierarchicalSoftmaxLoss::buildTree) from the label counts: for each label
    the indexes node * 2 + code of its path from the root down (code 1: the right child, log(f); 0: the
    left, log(1 - f)), padded with 2 * (labels - 1), which points to a zero term."""
    osz = len(counts)
    cnt = [int(c) for c in counts] + [10 ** 15] * (osz - 1)
    parent, binary = [-1] * (2 * osz - 1), [False] * (2 * osz - 1)
    leaf, node = osz - 1, osz
    for i in range(osz, 2 * osz - 1):
        mini = [0, 0]
        for j in range(2):
            if leaf >= 0 and cnt[leaf] < cnt[node]:
                mini[j] = leaf
                leaf -= 1
            else:
                mini[j] = node
                node += 1
        cnt[i] = cnt[mini[0]] + cnt[mini[1]]
        parent[mini[0]] = parent[mini[1]] = i
        binary[mini[1]] = True
    paths = []
    for i in range(osz):
        path, j = [], i
        while parent[j] != -1:
            path.append((parent[j] - osz) * 2 + int(binary[j]))
            j = parent[j]
        paths.append(path[::-1])
    depth = max(1, max(len(p) for p in paths))
    idx = np.full((osz, depth), 2 * (osz - 1), np.int64)
    for i, p in enumerate(paths):
        idx[i, :len(p)] = p
    return idx


def _sigmoid_table():
    """fastText's sigmoid table (Loss::Loss): 513 floats for x in [-8, 8]."""
    i = np.arange(513)
    x = (i * 16).astype(np.float32) / np.float32(512) - np.float32(8)
    e = np.exp(-x.astype(np.float64)).astype(np.float32)  # std::exp(float), correctly rounded
    return (1.0 / (1.0 + e.astype(np.float64))).astype(np.float32)


def _devices(device):
    if isinstance(device, str):
        return [device]
    return list(device)


def _plan(torch, model, g, features):
    """True if the devices build the features: every device CUDA, Triton installed, a model the kernel covers, and
    the first-use check passed (else the CPU builds them; features="device" then raises)."""
    if features == "cpu":
        return False
    ok = bool(g.kernels) and g.kernels.supported(model)
    if not ok:
        if features == "device":
            raise ValueError("features='device' needs CUDA devices and Triton")
        return False
    if g.dev_ok is None:
        g.dev_ok = _probe(torch, model, g, strict=features == "device")
    return g.dev_ok


def _probe(torch, model, g, strict):
    """Builds the features of a few lines on each device and compares their counts with the CPU's. False (and
    a warning) if Triton cannot compile or run the kernels here, or the counts differ: then the CPU builds the
    features."""
    lines = ["a probe line, ünïcöde 日本 \U0001f642", "__label__x y </s> z", "", "x"]
    try:
        feats = g.features_on_device(model)
        buf, off = model.f.getBytesList(lines, 0, len(lines), 1)
        want = np.diff(model.f.getFeaturesList(lines, 0, len(lines), 1)[1])
        n = len(lines)
        for w, (d, F) in enumerate(zip(g.devices, feats)):
            with torch.cuda.device(d):
                hid = torch.empty((n, g.dim), dtype=torch.float32, device=d)
                nf = torch.empty(n, dtype=torch.int32, device=d)
                F.hidden(torch.from_numpy(buf).to(d), torch.from_numpy(off).to(d), n, hid, nf)
                _top(torch, g, w, hid, 1)
                if not np.array_equal(nf.cpu().numpy(), want):
                    raise RuntimeError("features per line differ from the CPU's")
        return True
    except Exception as e:
        if strict:
            raise
        import warnings
        warnings.warn("fasttext: features on the device failed (%s: %s); the CPU builds them instead"
                      % (type(e).__name__, str(e)[:200]), RuntimeWarning, stacklevel=4)
        g.feats = None
        return False


def predict(model, lines, k, threshold, threads, device, on_unicode_error="strict", batch_size=None,
            producers=None, stats=None, device_workers=None, features=None, as_arrays=False):
    """See _predict. The scores are fp32 matrix products: TF32 (torch.set_float32_matmul_precision("high") or
    allow_tf32 in the caller's script) would round the inputs to 10 bits, so it is turned off for the call."""
    torch = _torch()
    m = torch.backends.cuda.matmul
    old = m.allow_tf32
    m.allow_tf32 = False
    try:
        return _predict(model, lines, k, threshold, threads, device, on_unicode_error, batch_size, producers,
                        stats, device_workers, features, as_arrays)
    finally:
        m.allow_tf32 = old


def _predict(model, lines, k, threshold, threads, device, on_unicode_error="strict", batch_size=None,
             producers=None, stats=None, device_workers=None, features=None, as_arrays=False):
    """lines: a list of str, each one line of text (a line break inside counts as a space).

    features: "device" (built on the devices; the CPU only copies the text), "cpu" (built by the CPU
    threads), or None: "device" when the devices can (CUDA with Triton), except where the CPU is faster
    (CPU_VOCAB: small word n-gram models, short lines, one device).

    device_workers: driver threads per device (default drivers_per_device), each on a stream of its own, so
    that one batch's copies and result overlap with another batch's work on the device.

    producers (features on the CPU only): the CPU threads are split among that many feature pipelines
    (default feature_pipelines). Each pipeline takes the next batch, builds its features with its share of the
    threads and queues it; each device's thread takes the next queued batch.

    stats: a dict to fill with where the time went (seconds summed per pipeline and per device worker)."""
    torch = _torch()
    devices = _devices(device)
    g = getattr(model, "_device_model", None)
    if g is None or g.key != tuple(devices):
        if g is not None:  # free the previous devices' copies before sizing batches on the new ones
            model._device_model = g = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        g = model._device_model = _DeviceModel(model, devices)
    on_dev = _plan(torch, model, g, features)
    names = model.get_labels(on_unicode_error=on_unicode_error)  # decoded as the CPU predict does
    kk = g.nlab if k <= 0 or k > g.nlab else k
    threads = max(1, int(threads))
    name_arr = np.array(names, dtype=object)

    def rows(p, lab, counts):
        """One batch in the CPU predict's format. The top k come sorted, so the labels above the threshold
        are a prefix of each row; lines without features get no prediction, as on the CPU."""
        probs = (p + np.float32(1e-5)).astype(np.float32)
        keep = (p >= threshold).sum(axis=1)
        keep[counts == 0] = 0
        if as_arrays:
            drop = np.arange(kk)[None, :] >= keep[:, None]
            return np.where(drop, -1, lab).astype(np.int32), np.where(drop, np.float32(0), probs)
        lab_rows = name_arr[lab].tolist()
        if (keep == kk).all():
            return lab_rows, list(probs)
        return [row[:c] for row, c in zip(lab_rows, keep)], [row[:c] for row, c in zip(probs, keep)]

    def run(dev, part):
        bs = int(batch_size) if batch_size else _auto_batch(part, min(g.auto_batch), len(g.devices))
        nwork = len(g.devices) * max(1, int(device_workers or drivers_per_device(dev, threads)))
        return (_predict_device if dev else _predict_cpu_features)(torch, model, g, part, kk, bs, threads, nwork,
                                                                   rows, producers)

    # The result is millions of new lists; Python's cyclic collector would walk them again and again while
    # the drivers wait for the GIL (up to 1.9x slower on four GPUs). Nothing here makes cycles.
    was_on = gc.isenabled()
    gc.disable()
    try:
        if on_dev and features is None and len(g.devices) == 1 and threads >= CPU_THREADS:
            a = model.f.getArgs()
            if a.wordNgrams > 1 and a.maxn == 0 and g.nwords < CPU_VOCAB and _mean_len(lines) < CPU_CHARS:
                on_dev = False
        results, st = run(on_dev, lines)
    finally:
        if was_on:
            gc.enable()
    if stats is not None:
        stats.update(st, features_on="device" if on_dev else "cpu")
        if g.cuda:
            stats.update(device_gb={str(d): {"allocated": torch.cuda.memory_allocated(d) / 2 ** 30,
                                             "peak": torch.cuda.max_memory_allocated(d) / 2 ** 30,
                                             "reserved": torch.cuda.memory_reserved(d) / 2 ** 30}
                                    for d in g.devices})
    if as_arrays:
        if not results:
            return np.zeros((0, kk), np.int32), np.zeros((0, kk), np.float32)
        return np.concatenate([r[0] for r in results]), np.concatenate([r[1] for r in results])
    all_labels, all_probs = [], []
    for lab_rows, prob_rows in results:
        all_labels.extend(lab_rows)
        all_probs.extend(prob_rows)
    return all_labels, all_probs


def _mean_len(lines):
    """Mean length in characters of up to 1,000 lines sampled evenly (1 at least)."""
    n = len(lines)
    step = max(1, n // 1000)
    return max(1.0, sum(len(lines[i]) for i in range(0, n, step)) / max(1, len(range(0, n, step))))


def _auto_batch(lines, bs, ndev):
    """The memory bound bs, lowered so that a batch holds at most BATCH_TEXT characters (mean length of up to
    1,000 sampled lines) and every device gets a batch (of SPLIT_MIN lines at least: small inputs stay on one)."""
    n = len(lines)
    if n == 0:
        return bs
    mean = _mean_len(lines)
    bs = min(bs, int(BATCH_TEXT / mean), max(-(-n // ndev), SPLIT_MIN))
    return int(max(MIN_BATCH, bs))


class _Batches:
    """Batch starts of n lines, handed out one at a time to the threads, and the first error of any thread."""

    def __init__(self, n, bs):
        self.starts = list(range(0, n, bs))
        self.results = [None] * len(self.starts)
        self.errors = []
        self._lock = threading.Lock()
        self._next = 0

    def take(self):
        """Index of the next batch, or None when all are taken or a thread failed."""
        with self._lock:
            b = self._next
            self._next += 1
        return None if self.errors or b >= len(self.starts) else b

    def run(self, target, count):
        """Runs target(j) on count threads; an exception in one stops the others and is raised here."""
        def wrap(j):
            try:
                target(j)
            except BaseException as e:  # passed on to the caller
                self.errors.append(e)
        ts = [threading.Thread(target=wrap, args=(j,)) for j in range(count)]
        for t in ts:
            t.start()
        return ts

    def join(self, ts):
        for t in ts:
            t.join()
        if self.errors:
            raise self.errors[0]


def _predict_device(torch, model, g, lines, kk, bs, threads, nwork, rows, producers):
    oom = _oom_types(torch)
    feats = g.features_on_device(model)
    n, ndev = len(lines), len(g.devices)
    # the CPU threads are shared among the drivers (for the copy of the text into pinned memory)
    share = [max(1, threads // nwork + (1 if j < threads % nwork else 0)) for j in range(nwork)]

    def alloc(dev, m):
        return dict(
            hoff=torch.empty(m + 1, dtype=torch.int64, pin_memory=True),
            doff=torch.empty(m + 1, dtype=torch.int64, device=dev),
            hid=torch.empty((m, g.dim), dtype=torch.float32, device=dev),
            nf=torch.empty(m, dtype=torch.int32, device=dev),
            logits=torch.empty((m if g.output == "softmax" else 1, g.nlab), dtype=torch.float32, device=dev),
            dlab=torch.empty((m, kk), dtype=torch.int32, device=dev),
            dp=torch.empty((m, kk), dtype=torch.float32, device=dev),
            hlab=torch.empty((m, kk), dtype=torch.int32, pin_memory=True),
            hp=torch.empty((m, kk), dtype=torch.float32, pin_memory=True),
            hnf=torch.empty(m, dtype=torch.int32, pin_memory=True))

    # all buffers up front; a batch size that does not fit is halved (kept for later calls)
    key = (bs, kk, nwork)
    if g.bufs is None or g.bufs[0] != key:
        g.bufs = None
        while True:
            try:
                g.bufs = (key, [alloc(g.devices[j % ndev], bs) for j in range(nwork)])
                break
            except oom:
                torch.cuda.empty_cache()
                if bs <= MIN_BATCH:
                    raise
                bs = max(MIN_BATCH, bs // 2)
                key = (bs, kk, nwork)
    jobs = _Batches(n, bs)
    clock = time.perf_counter
    st_copy, st_dev, st_rows = ([0.0] * nwork for _ in range(3))
    st_batches = [0] * nwork

    def drive(j):
        w = j % ndev
        dev, F, B = g.devices[w], feats[w], g.bufs[1][j]
        stream = torch.cuda.Stream(dev)
        with torch.inference_mode(), torch.cuda.device(dev), torch.cuda.stream(stream):
            ev = torch.cuda.Event(blocking=True)
            while (b := jobs.take()) is not None:
                s = jobs.starts[b]
                m = min(bs, n - s)
                t0 = clock()
                hbuf = B.get("hbuf")
                size, off = (None, None) if hbuf is None else model.f.getBytesList(lines, s, s + m, share[j], hbuf.numpy())
                if size is None:  # (re)size the text buffers: 25% more than this batch needs
                    if off is None:
                        off = model.f.getBytesList(lines, s, s + m, share[j])[1]
                    cap = max(1 << 20, int(off[-1] * 1.25))
                    B["hbuf"] = hbuf = torch.empty(cap, dtype=torch.uint8, pin_memory=True)
                    B["dbuf"] = torch.empty(cap, dtype=torch.uint8, device=dev)
                    size, off = model.f.getBytesList(lines, s, s + m, share[j], hbuf.numpy())
                B["hoff"][:m + 1].numpy()[:] = off
                t1 = clock()
                dbuf, doff, hid, nf = B["dbuf"], B["doff"], B["hid"][:m], B["nf"][:m]
                dbuf[:size].copy_(hbuf[:size], non_blocking=True)
                doff[:m + 1].copy_(B["hoff"][:m + 1], non_blocking=True)
                F.hidden(dbuf, doff, m, hid, nf, g.kernels.stage(g.kernels.segments(hbuf.numpy(), off), B, dev))
                _top(torch, g, w, hid, kk, B["logits"][:m] if g.output == "softmax" else None, B["dlab"][:m], B["dp"][:m])
                hlab, hp, hnf = B["hlab"][:m], B["hp"][:m], B["hnf"][:m]
                hlab.copy_(B["dlab"][:m], non_blocking=True)
                hp.copy_(B["dp"][:m], non_blocking=True)
                hnf.copy_(nf, non_blocking=True)
                ev.record(stream)
                ev.synchronize()
                t2 = clock()
                jobs.results[b] = rows(hp.numpy(), hlab.numpy(), hnf.numpy())
                st_copy[j] += t1 - t0
                st_dev[j] += t2 - t1
                st_rows[j] += clock() - t2
                st_batches[j] += 1

    t_start = clock()
    jobs.join(jobs.run(drive, nwork))
    return jobs.results, dict(wall=clock() - t_start, drivers=nwork, threads=share, batch_size=bs,
                              batches=len(jobs.starts), copy_text=st_copy, device=st_dev, device_rows=st_rows,
                              device_batches=st_batches)


def _predict_cpu_features(torch, model, g, lines, kk, bs, threads, nwork, rows, producers):
    oom = _oom_types(torch)
    n = len(lines)
    npro = feature_pipelines(threads, len(g.devices)) if producers is None else int(producers)
    npro = max(1, min(threads, npro))
    share = [threads // npro + (1 if i < threads % npro else 0) for i in range(npro)]
    work = queue.Queue(maxsize=2 * nwork + npro)
    jobs = _Batches(n, bs)
    lock = threading.Lock()
    done = [0]
    clock = time.perf_counter
    st_feat, st_put = [0.0] * npro, [0.0] * npro
    st_wait, st_score, st_rows = ([0.0] * nwork for _ in range(3))
    st_batches = [0] * nwork

    def produce(p):
        try:
            while (b := jobs.take()) is not None:
                s = jobs.starts[b]
                t0 = clock()
                ids, off = model.f.getFeaturesList(lines, s, s + bs, share[p])
                t1 = clock()
                work.put((b, ids, off))
                st_feat[p] += t1 - t0
                st_put[p] += clock() - t1
        finally:
            with lock:
                done[0] += 1
                last = done[0] == npro
            if last:
                for _ in range(nwork):
                    work.put(_STOP)

    def score(w, ids, off):
        """Top-k probabilities and label ids of the lines in (ids, off); halves on out of memory."""
        dev = g.devices[w]
        try:
            t_ids = torch.from_numpy(ids).to(dev)
            t_off = torch.from_numpy(off[:-1].astype(np.int32)).to(dev)
            lab, p = _top(torch, g, w, g.bags[w](t_ids, t_off), kk)
            return p.cpu().numpy(), lab.cpu().numpy()
        except oom:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            elif dev.type == "mps":
                torch.mps.empty_cache()
            m = len(off) - 1
            if m <= 1:
                raise
            h = m // 2
            a = score(w, ids[off[0]:off[h]], off[:h + 1] - off[0])
            b = score(w, ids[off[h]:off[m]], off[h:] - off[h])
            return np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]])

    def consume(j):
        w = j % len(g.devices)  # worker j drives device w
        dev = g.devices[w]
        stream = torch.cuda.Stream(dev) if dev.type == "cuda" else None
        try:
            with torch.inference_mode(), (torch.cuda.stream(stream) if stream else _null()):
                while True:
                    t0 = clock()
                    item = work.get()
                    t1 = clock()
                    st_wait[j] += t1 - t0
                    if item is _STOP:
                        return
                    b, ids, off = item
                    p, lab = score(w, ids, off)
                    t2 = clock()
                    jobs.results[b] = rows(p, lab, np.diff(off))
                    st_score[j] += t2 - t1
                    st_rows[j] += clock() - t2
                    st_batches[j] += 1
        except BaseException as e:
            jobs.errors.append(e)  # first, so that the producers stop taking batches
            while work.get() is not _STOP:  # let the producers finish
                pass

    t_start = clock()
    consumers = jobs.run(consume, nwork)
    jobs.join(jobs.run(produce, npro) + consumers)
    return jobs.results, dict(wall=clock() - t_start, producers=npro, threads=share, batch_size=bs,
                              batches=len(jobs.starts), features=st_feat, blocked_put=st_put, device_wait=st_wait,
                              device_score=st_score, device_rows=st_rows, device_batches=st_batches)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
