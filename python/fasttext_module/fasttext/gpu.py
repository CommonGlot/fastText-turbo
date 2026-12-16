# Prediction on GPUs (or any PyTorch device) for softmax, hs and ova models: FastText.predict(..., device=...).
# PyTorch is needed only here.
#
# Two ways, both with the CPU predict's labels:
# - "device" (CUDA with Triton, a model without word n-grams): the devices do all the work. Each device has
#   a few driver threads; a driver takes the next batch, copies its lines' UTF-8 into pinned memory
#   (getBytesList, C++ threads without the GIL), and its device builds the features and their average
#   (gpu_kernels.py), multiplies by the output matrix (cuBLAS, fp32) and takes the top label and its
#   probability in one pass over the logits (top k > 1: torch.topk). All buffers are allocated once per
#   call; the driver waits for its device on an event without spinning, so the CPU stays free for the
#   other drivers.
# - "cpu" (any other case): the CPU builds each line's features (getFeaturesList: words, character n-gram
#   buckets, word n-grams) in C++ threads, and each device averages the input rows (an embedding bag),
#   multiplies by the output matrix and takes the top k.
# Batches go to whichever device is free, so faster devices take more of them. Each driver also turns its
# batches into the result, so that work overlaps with the next batches.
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
# Threads per device (each on its own stream). Measured on 1-4 L40S, 16-48 CPU threads, GlotLID v4:
# 2 was best with 16 threads; with 48 threads 3 was 9% faster on one device and 3% on four (2% slower on two).
DEVICE_WORKERS = 2
FEATURES_PER_LINE = 1024  # generous: GlotLID v4 averages ~650 rows per CommonLID line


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


class _DeviceModel:
    """A model's input and output matrices on each device, kept for later calls."""

    def __init__(self, model, devices):
        torch = _torch()
        if model.is_quantized():
            raise ValueError("predict on a device needs an unquantized (.bin) model")
        loss = model.f.getArgs().loss.name
        if loss not in ("softmax", "hs", "ova"):
            raise ValueError("predict on a device supports softmax, hs and ova models (this one uses %s)" % loss)
        self.loss = loss
        self.devices = [torch.device(d) for d in devices]
        inp = torch.from_numpy(np.ascontiguousarray(model.get_input_matrix(), dtype=np.float32))
        out = torch.from_numpy(np.ascontiguousarray(model.get_output_matrix(), dtype=np.float32))
        self.dim, self.nlab = inp.shape[1], out.shape[0]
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
        if loss == "hs":
            idx = _hs_paths(model.get_labels(include_freq=True)[1])
            self.hs_idx = [torch.from_numpy(idx).to(d) for d in self.devices]
            self.hs_kernel = None  # Triton on CUDA: the leaves' scores in one kernel (else PyTorch, per level)
            if all(d.type == "cuda" for d in self.devices):
                try:
                    from .gpu_kernels import hs_scores
                    self.hs_idx = [t.to(torch.int32) for t in self.hs_idx]
                    self.hs_kernel = hs_scores
                except ImportError:
                    pass
        elif loss == "ova":
            self.sig = [torch.from_numpy(_sigmoid_table()).to(d) for d in self.devices]

    def top(self, w, hid, kk):
        """Top-k label ids and probabilities (minus fastText's 1e-5, as for softmax) of hs and ova models,
        computed as fastText's predict does: hs from the leaves' log-probabilities (the sum of
        log(sigmoid + 1e-5) from the root down, in float), ova from the table sigmoid of each label."""
        torch = _torch()
        dev, out = self.devices[w], self.outs[w]
        f64 = torch.float32 if dev.type == "mps" else torch.float64  # mps has no float64
        ps, labs = [], []
        for a in range(0, hid.shape[0], HEAD_CHUNK):
            h = hid[a:a + HEAD_CHUNK]
            if self.loss == "hs" and getattr(self, "hs_kernel", None):
                score = self.hs_kernel(h @ out[:self.nlab - 1].T, self.hs_idx[w])
                top, lab = torch.topk(score, kk, dim=1)
                p = (torch.exp(top.to(f64)) - 1e-5).float()
            elif self.loss == "hs":
                x = h @ out[:self.nlab - 1].T  # the internal nodes
                f = (1.0 / (1 + torch.exp((-x).to(f64)).float()).to(f64)).float()
                right = torch.log(f.to(f64) + 1e-5).float()
                left = torch.log((1.0 - f.to(f64)).float().to(f64) + 1e-5).float()
                terms = torch.cat([torch.stack([left, right], 2).reshape(h.shape[0], -1),
                                   torch.zeros((h.shape[0], 1), dtype=torch.float32, device=dev)], 1)
                score = torch.zeros((h.shape[0], self.nlab), dtype=torch.float32, device=dev)
                for j in range(self.hs_idx[w].shape[1]):  # root first, as the CPU adds them
                    score += terms[:, self.hs_idx[w][:, j]]
                top, lab = torch.topk(score, kk, dim=1)
                p = (torch.exp(top.to(f64)) - 1e-5).float()
            else:
                x = h @ out.T
                i = ((x + 8.0) * 512.0 / 8.0 / 2.0).clamp(0, 512).long()
                p = torch.where(x < -8, 0.0, torch.where(x > 8, 1.0, self.sig[w][i]))
                if kk == 1:  # among equal probabilities the CPU keeps the last label
                    lab = (self.nlab - 1) - torch.argmax(torch.flip(p, [1]), dim=1, keepdim=True)
                    p = torch.gather(p, 1, lab)
                else:
                    p, lab = torch.topk(p, kk, dim=1)
            ps.append(p)
            labs.append(lab)
        return torch.cat(ps), torch.cat(labs)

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


HEAD_CHUNK = 4096  # lines per step of the hs and ova output layer (bounds its temporaries)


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


def _producers(threads, ndev):
    """Feature pipelines for `threads` CPU threads and `ndev` devices (see predict)."""
    return max(1, min(threads, PRODUCERS(threads, ndev)))


def PRODUCERS(threads, ndev):
    # Fitted on 1-4 L40S x 4-48 threads (within 7% of the best count everywhere): below 12 threads one
    # pipeline; else one more than the devices, at most 4, and at least 5 threads each.
    return 1 if threads < 12 else min(ndev + 1, 4, threads // 5)


def _device_workers(threads, ndev):
    return 3 if threads >= 32 else DEVICE_WORKERS


def _device_features(model, devices, features):
    """True if the devices build the features: all CUDA, Triton installed, a model gpu_kernels covers."""
    if features == "cpu":
        return False
    ok = all(d.type == "cuda" for d in devices)
    if ok:
        try:
            from . import gpu_kernels
            ok = gpu_kernels.supported(model)
        except ImportError:
            ok = False
    if features == "device" and not ok:
        raise ValueError("features='device' needs CUDA devices, Triton and a model without word n-grams")
    return ok


def _probe(torch, model, g, strict):
    """Builds the features of a few lines on each device and compares their counts with the CPU's. False (and
    a warning) if Triton cannot compile or run the kernels here, or the counts differ: then the CPU builds the
    features."""
    from . import gpu_kernels
    lines = ["a probe line, \u00fcn\u00efc\u00f6de \u65e5\u672c \U0001f642", "__label__x y </s> z", "", "x"]
    try:
        if getattr(g, "feats", None) is None:
            g.feats = [gpu_kernels.DeviceFeatures(model, d, bag.weight) for d, bag in zip(g.devices, g.bags)]
        buf, off = model.f.getBytesList(lines, 0, len(lines), 1)
        want = np.diff(model.f.getFeaturesList(lines, 0, len(lines), 1)[1])
        n = len(lines)
        for d, F, out in zip(g.devices, g.feats, g.outs):
            with torch.cuda.device(d):
                hid = torch.empty((n, g.dim), dtype=torch.float32, device=d)
                nf = torch.empty(n, dtype=torch.int32, device=d)
                F.hidden(torch.from_numpy(buf).to(d), torch.from_numpy(off).to(d), n, hid, nf)
                lab = torch.empty((n, 1), dtype=torch.int32, device=d)
                p = torch.empty((n, 1), dtype=torch.float32, device=d)
                gpu_kernels.top1(hid @ out.T, lab, p)
                if not np.array_equal(nf.cpu().numpy(), want):
                    raise RuntimeError("features per line differ from the CPU's")
        return True
    except Exception as e:
        if strict:
            raise
        import warnings
        warnings.warn("fasttext: features on the device failed (%s: %s); the CPU builds them instead"
                      % (type(e).__name__, str(e)[:200]), RuntimeWarning, stacklevel=3)
        g.feats = None
        return False


def predict(model, lines, k, threshold, threads, device, on_unicode_error="strict", batch_size=None,
            producers=None, stats=None, device_workers=None, features=None, as_arrays=False):
    """lines: a list of str, each one line of text (a line break inside counts as a space).

    features: "device" (built on the devices; the CPU only copies the text), "cpu" (built by the CPU
    threads), or None: "device" when the devices can (CUDA with Triton, a model without word n-grams).

    device_workers: driver threads per device (default: DEVICE_DRIVERS with features on the device, else
    2, or 3 with 32+ threads), each on a stream of its own, so that one batch's copies and result overlap
    with another batch's work on the device.

    producers (features on the CPU only): the CPU threads are split among that many feature pipelines
    (default from threads and the number of devices). Each pipeline takes the next batch, builds its
    features with its share of the threads and queues it; each device's thread takes the next queued batch.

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
    on_dev = _device_features(model, g.devices, features)
    if on_dev and getattr(g, "dev_ok", None) is None:
        g.dev_ok = _probe(torch, model, g, strict=features == "device")
    on_dev = on_dev and g.dev_ok
    names = model.get_labels(on_unicode_error=on_unicode_error)  # decoded as the CPU predict does
    kk = g.nlab if k <= 0 or k > g.nlab else k
    bs = int(batch_size) if batch_size else min(g.auto_batch)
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

    run = _predict_device if on_dev else _predict_cpu_features
    # The result is millions of new lists; Python's cyclic collector would walk them again and again while
    # the drivers wait for the GIL (up to 1.9x slower on four GPUs). Nothing here makes cycles.
    was_on = gc.isenabled()
    gc.disable()
    try:
        results, st = run(torch, model, g, lines, kk, bs, threads, rows, producers, device_workers)
    finally:
        if was_on:
            gc.enable()
    if stats is not None:
        stats.update(st, features_on="device" if on_dev else "cpu")
        if all(d.type == "cuda" for d in g.devices):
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


# Driver threads per device when the devices build the features (1-4 L40S, 4-48 CPU threads, GlotLID v4).
DEVICE_DRIVERS = 3


def _run_threads(target, count):
    ts = [threading.Thread(target=target, args=(j,)) for j in range(count)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def _predict_device(torch, model, g, lines, kk, bs, threads, rows, producers, device_workers):
    from . import gpu_kernels
    oom = _oom_types(torch)
    if getattr(g, "feats", None) is None:
        g.feats = [gpu_kernels.DeviceFeatures(model, d, bag.weight) for d, bag in zip(g.devices, g.bags)]
    n = len(lines)
    ndev = len(g.devices)
    nwork = ndev * max(1, int(device_workers or DEVICE_DRIVERS))
    # the CPU threads are shared among the drivers (for the copy of the text into pinned memory)
    share = [max(1, threads // nwork + (1 if j < threads % nwork else 0)) for j in range(nwork)]

    def alloc(dev, m):
        return dict(
            hoff=torch.empty(m + 1, dtype=torch.int64, pin_memory=True),
            doff=torch.empty(m + 1, dtype=torch.int64, device=dev),
            hid=torch.empty((m, g.dim), dtype=torch.float32, device=dev),
            nf=torch.empty(m, dtype=torch.int32, device=dev),
            logits=torch.empty((m if g.loss == "softmax" else 1, g.nlab), dtype=torch.float32, device=dev),
            dlab=torch.empty((m, kk), dtype=torch.int32, device=dev),
            dp=torch.empty((m, kk), dtype=torch.float32, device=dev),
            hlab=torch.empty((m, kk), dtype=torch.int32, pin_memory=True),
            hp=torch.empty((m, kk), dtype=torch.float32, pin_memory=True),
            hnf=torch.empty(m, dtype=torch.int32, pin_memory=True))

    # all buffers up front; a batch size that does not fit is halved (kept for later calls)
    key = (bs, kk, nwork)
    bufs = g.__dict__.get("bufs")
    if bufs is None or bufs[0] != key:
        g.bufs = None
        while True:
            try:
                bufs = (key, [alloc(g.devices[j % ndev], bs) for j in range(nwork)])
                break
            except oom:
                bufs = None
                torch.cuda.empty_cache()
                if bs <= MIN_BATCH:
                    raise
                bs = max(MIN_BATCH, bs // 2)
                key = (bs, kk, nwork)
        g.bufs = bufs
    starts = list(range(0, n, bs))
    results = [None] * len(starts)
    errors = []
    lock = threading.Lock()
    nxt = [0]
    clock = time.perf_counter
    st_copy, st_dev, st_rows = ([0.0] * nwork for _ in range(3))
    st_batches = [0] * nwork

    def drive(j):
        w = j % ndev
        dev, F, out, B = g.devices[w], g.feats[w], g.outs[w], g.bufs[1][j]
        stream = torch.cuda.Stream(dev)
        hbuf = B.get("hbuf")
        try:
            with torch.inference_mode(), torch.cuda.device(dev), torch.cuda.stream(stream):
                ev = torch.cuda.Event(blocking=True)
                while not errors:
                    with lock:
                        b = nxt[0]
                        nxt[0] += 1
                    if b >= len(starts):
                        return
                    s = starts[b]
                    m = min(bs, n - s)
                    t0 = clock()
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
                    dbuf, doff, hid, nf, logits = B["dbuf"], B["doff"], B["hid"][:m], B["nf"][:m], B["logits"][:m]
                    dbuf[:size].copy_(hbuf[:size], non_blocking=True)
                    doff[:m + 1].copy_(B["hoff"][:m + 1], non_blocking=True)
                    F.hidden(dbuf, doff, m, hid, nf)
                    if g.loss == "softmax":
                        torch.mm(hid, out.T, out=logits)
                    dlab, dp = B["dlab"][:m], B["dp"][:m]
                    if g.loss != "softmax":
                        p, lab = g.top(w, hid, kk)
                        dp.copy_(p)
                        dlab.copy_(lab)
                    elif kk == 1:
                        gpu_kernels.top1(logits, dlab, dp)
                    else:
                        top, lab = torch.topk(logits, kk, dim=1)
                        torch.exp(top - torch.logsumexp(logits, dim=1, keepdim=True), out=dp)
                        dlab.copy_(lab)
                    hlab, hp, hnf = B["hlab"][:m], B["hp"][:m], B["hnf"][:m]
                    hlab.copy_(dlab, non_blocking=True)
                    hp.copy_(dp, non_blocking=True)
                    hnf.copy_(nf, non_blocking=True)
                    ev.record(stream)
                    ev.synchronize()
                    t2 = clock()
                    results[b] = rows(hp.numpy(), hlab.numpy(), hnf.numpy())
                    st_copy[j] += t1 - t0
                    st_dev[j] += t2 - t1
                    st_rows[j] += clock() - t2
                    st_batches[j] += 1
        except BaseException as e:  # passed on to the caller
            errors.append(e)

    t_start = clock()
    _run_threads(drive, nwork)
    if errors:
        raise errors[0]
    return results, dict(wall=clock() - t_start, drivers=nwork, threads=share, batch_size=bs, batches=len(starts),
                         copy_text=st_copy, device=st_dev, device_rows=st_rows, device_batches=st_batches)


def _predict_cpu_features(torch, model, g, lines, kk, bs, threads, rows, producers, device_workers):
    oom = _oom_types(torch)
    n = len(lines)
    starts = list(range(0, n, bs))
    npro = _producers(threads, len(g.devices)) if producers is None else max(1, min(threads, int(producers)))
    share = [threads // npro + (1 if i < threads % npro else 0) for i in range(npro)]
    nwork = len(g.devices) * max(1, int(device_workers or _device_workers(threads, len(g.devices))))
    work = queue.Queue(maxsize=2 * nwork + npro)
    results = [None] * len(starts)
    errors = []
    lock = threading.Lock()
    nxt = [0]
    done = [0]
    clock = time.perf_counter
    st_feat, st_put = [0.0] * npro, [0.0] * npro
    st_wait, st_score, st_rows = ([0.0] * nwork for _ in range(3))
    st_batches = [0] * nwork

    def produce(p):
        try:
            while not errors:
                with lock:
                    b = nxt[0]
                    nxt[0] += 1
                if b >= len(starts):
                    break
                s = starts[b]
                t0 = clock()
                ids, off = model.f.getFeaturesList(lines, s, s + bs, share[p])
                t1 = clock()
                work.put((b, ids, off))
                st_feat[p] += t1 - t0
                st_put[p] += clock() - t1
        except BaseException as e:  # passed on to the caller
            errors.append(e)
        finally:
            with lock:
                done[0] += 1
                last = done[0] == npro
            if last:
                for _ in range(nwork):
                    work.put(_STOP)

    def score(w, ids, off):
        """Top-k probabilities and label ids of the lines in (ids, off); halves on out of memory."""
        dev, bag, out = g.devices[w], g.bags[w], g.outs[w]
        try:
            t_ids = torch.from_numpy(ids).to(dev)
            t_off = torch.from_numpy(off[:-1].astype(np.int32)).to(dev)
            if g.loss != "softmax":
                p, lab = g.top(w, bag(t_ids, t_off), kk)
                return p.cpu().numpy(), lab.cpu().numpy()
            logits = bag(t_ids, t_off) @ out.T
            top, lab = torch.topk(logits, kk, dim=1)
            p = torch.exp(top - torch.logsumexp(logits, dim=1, keepdim=True))
            del logits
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
                    results[b] = rows(p, lab, np.diff(off))
                    st_score[j] += t2 - t1
                    st_rows[j] += clock() - t2
                    st_batches[j] += 1
        except BaseException as e:
            errors.append(e)
            while work.get() is not _STOP:  # let the producer finish
                pass

    workers = [threading.Thread(target=consume, args=(j,)) for j in range(nwork)]
    for t in workers:
        t.start()
    t_start = clock()
    _run_threads(produce, npro)
    for t in workers:
        t.join()
    if errors:
        raise errors[0]
    return results, dict(wall=clock() - t_start, producers=npro, threads=share, batch_size=bs, batches=len(starts),
                         features=st_feat, blocked_put=st_put, device_wait=st_wait, device_score=st_score,
                         device_rows=st_rows, device_batches=st_batches)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
