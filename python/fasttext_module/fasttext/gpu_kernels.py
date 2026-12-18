"""Triton kernels for predict on CUDA devices (gpu.py): the features and their average from the lines'
UTF-8, and the top label with its softmax probability from the logits.

DeviceFeatures.hidden: one program per line, its lanes over the line's bytes (as cuDF's n-gram kernels give a
string to a group of threads). It builds what Dictionary::getLine gives predict: words split on
" \\n\\r\\t\\v\\f\\0"; each line ends with EOS; a literal EOS token ends the line; labels are skipped; a
vocabulary word gives its id, then every word the n-gram buckets of BOW + word + EOW. A lane at a word's
start hashes the word and looks it up; a lane at a character's start hashes the n-grams that start there;
the input rows are read as tiles. The features and their count are the CPU's; the sum runs in another
order, so the last float digits can differ. Word n-grams (wordNgrams > 1): the hashes of the line's words (labels
skipped, out-of-vocabulary words kept, EOS last) go to a scratch row in order; after a barrier, one lane per word
combines its hash with the next n - 1 (Dictionary::addWordNgrams: h = h * 116049371 + hash, in 64 bits, hashes
sign-extended) and adds the rows nwords + h mod bucket. Quantized models with a cutoff map each bucket through the
dictionary's prune map (Dictionary::pushHash; pruned buckets add nothing). The input is valid UTF-8 (the UTF-8 of
Python str), each line closed by a newline. Lines longer than SEGMENT bytes run as several programs (segments cut
after whitespace, so each word and its n-grams belong to one; a segment reads n - 1 words past its end for word
n-grams); the segments' sums are added in order by a second kernel, so one long document does not hold up a batch.

top1: one pass over (batch x labels) logits: the top label and its probability (online softmax)."""
import fasttext_pybind
import numpy as np
import torch
import triton
import triton.language as tl

FNV_BASIS, FNV_PRIME = 2166136261, 16777619
_BASIS, _PRIME = tl.constexpr(FNV_BASIS), tl.constexpr(FNV_PRIME)
WARPS = 4


def lanes(dp):
    """Bytes per step of a line's program, for padded dimension dp: the (lanes x dp) tile of rows must fit in
    registers. Best on L40S: 128 for dim 96 (GlotLID v4), 32 for dim 256 (OpenLID); 16-128 x 1-16 warps tried."""
    return 128 if dp <= 128 else max(16, 8192 // dp)


def supported(model):
    """Every model fastText can predict with: word n-grams need buckets (fastText divides by the bucket count)."""
    a = model.f.getArgs()
    return a.wordNgrams <= 1 or a.bucket > 0


def _fnv(b):
    h = FNV_BASIS
    for x in b:
        h = ((h ^ ((x - 256 if x > 127 else x) & 0xFFFFFFFF)) * FNV_PRIME) & 0xFFFFFFFF
    return h


@triton.jit
def _ws(c):
    return (c == 32) | (c == 10) | (c == 13) | (c == 9) | (c == 11) | (c == 12) | (c == 0)


@triton.jit
def _step(h, c):  # one FNV-1a step on fastText's signed byte
    return (h ^ c.to(tl.int8, bitcast=True).to(tl.int32).to(tl.uint32, bitcast=True)) * _PRIME


@triton.jit
def _carry(f1, a1, b1, f2, a2, b2):  # scan: each lane gets the flags of the last word start at or before it
    return f1 | f2, tl.where(f2 != 0, a2, a1), tl.where(f2 != 0, b2, b1)


@triton.jit
def _row(h, nwords, bucket, prune, ok, PRUNED: tl.constexpr):
    # input row of an n-gram hash (Dictionary::pushHash): nwords + h mod bucket, through the prune map of a
    # quantized model (-1: pruned away, no row)
    b = h % bucket
    if PRUNED:
        r = tl.load(prune + b.to(tl.int64), mask=ok, other=-1)
        return nwords + r, ok & (r >= 0)
    return nwords + b.to(tl.int32), ok


@triton.jit
def _ngrams(buf, q, hh, nch, act, acc, cnt, W, nwords, bucket, prune, dim, d, dm, MINN: tl.constexpr,
            MAXN: tl.constexpr, PRUNED: tl.constexpr):
    # n-grams of the lanes in act, each from byte q on with hash hh of nch characters so far; EOW after the word
    while tl.max(act.to(tl.int32), 0) > 0:
        cq = tl.load(buf + q, mask=act, other=32)
        w = _ws(cq)
        hh = tl.where(act, _step(hh, tl.where(w, 62, cq).to(tl.uint8)), hh)
        q += 1
        nx = tl.load(buf + q, mask=act & (w == 0), other=32)
        comp = act & (w | ((nx & 0xC0) != 0x80))  # a character is complete
        nch = tl.where(comp, nch + 1, nch)
        fid, emit = _row(hh, nwords, bucket.to(tl.uint32), prune, comp & (nch >= MINN) & (nch <= MAXN), PRUNED)
        acc += tl.load(W + fid.to(tl.int64)[:, None] * dim + d[None, :], mask=emit[:, None] & dm[None, :], other=0.0)
        cnt += tl.sum(emit.to(tl.int32), 0)
        act = act & ((comp & (w | (nch >= MAXN))) == 0)
    return acc, cnt


@triton.jit
def _lines_kernel(buf, loff, seg, skip, table, tmask, vbytes, voff, vtype, W, hidden, nfeat, part, pcnt, eos_wid,
                  label, label_len, nwords, bucket, prune, dim, wh, eos_hash, MINN: tl.constexpr, MAXN: tl.constexpr,
                  BB: tl.constexpr, DP: tl.constexpr, WN: tl.constexpr, PRUNED: tl.constexpr, SEGS: tl.constexpr):
    # one program per line (lines longer than skip bytes are left to the segment launch), or with SEGS one per row
    # of the long lines' table (line, start, end, partial slot or -1 for a whole line). A segment starts after
    # whitespace; it adds the features of the words that start in [start, end) and reads up to WN - 1 words ahead
    # for word n-grams. Segments write sums to part (in order), _combine_kernel averages.
    l = tl.program_id(0)
    if SEGS:
        line = tl.load(seg + 4 * l)
        s0 = tl.load(seg + 4 * l + 1)
        own_end = tl.load(seg + 4 * l + 2)
        ps = tl.load(seg + 4 * l + 3)
    else:
        line = l
        s0 = tl.load(loff + l)
        own_end = tl.load(loff + l + 1)
        ps = -1
    s = tl.load(loff + line)
    e = tl.load(loff + line + 1)
    if SEGS:
        run = 1
    else:
        run = ((e - s) <= skip).to(tl.int32)
    ar = tl.arange(0, BB)
    d = tl.arange(0, DP)
    dm = d < dim
    acc = tl.zeros([BB, DP], tl.float32)
    cnt = 0
    done = 0
    c_lab = 0  # flags of a word that started in an earlier step
    c_lit = 0
    cs = s0
    nw = 0  # words so far (word n-grams)
    nown = 0  # of them, words that start in [s0, own_end)
    ahead = 0  # words read past own_end
    # scratch row: at most (own_end - s0) words, EOS, and in a segment up to BB + WN - 2 words read ahead
    base = s0 + l.to(tl.int64) * ((BB + WN) if SEGS else 1)
    # SEGS is a compile-time flag: in the per-line kernel `own` is a constant and the segment counters are gone
    while (run != 0) & (cs < e) & (done == 0) & ((cs < own_end) | (SEGS & (WN > 1) & (ahead < WN - 1))):
        p = cs + ar
        pm = p < e
        if SEGS:
            own = p < own_end
        else:
            own = tl.full([BB], 1, tl.int1)
        c = tl.load(buf + p, mask=pm, other=10)
        ws = _ws(c)
        prevc = tl.load(buf + p - 1, mask=pm & (p > s), other=32)
        start = (ws == 0) & _ws(prevc) & pm
        cstart = (ws == 0) & ((c & 0xC0) != 0x80) & pm
        # word hash and length at word starts
        h = tl.full([BB], _BASIS, tl.uint32)
        L = tl.zeros([BB], tl.int32)
        act = start
        q = p
        while tl.max(act.to(tl.int32), 0) > 0:
            cq = tl.load(buf + q, mask=act, other=10)
            act = act & (_ws(cq) == 0)
            h = tl.where(act, _step(h, cq), h)
            L += act.to(tl.int32)
            q += 1
        # vocabulary: open addressing on the word hash, bytes compared
        slot = (h & tmask).to(tl.int32)
        wid = tl.full([BB], -1, tl.int32)
        cand = tl.load(table + slot, mask=start, other=-1)
        pr = start & (cand >= 0)
        while tl.max(pr.to(tl.int32), 0) > 0:
            vs = tl.load(voff + cand, mask=pr, other=0)
            ve = tl.load(voff + cand + 1, mask=pr, other=0)
            eq = pr & ((ve - vs) == L)
            j = 0
            while tl.max((eq & (j < L)).to(tl.int32), 0) > 0:
                m2 = eq & (j < L)
                b1 = tl.load(buf + p + j, mask=m2, other=0)
                b2 = tl.load(vbytes + vs + j, mask=m2, other=0)
                eq = eq & ((m2 == 0) | (b1 == b2))
                j += 1
            wid = tl.where(eq, cand, wid)
            pr = pr & (eq == 0)
            slot = tl.where(pr, (slot + 1) & tmask, slot)
            cand = tl.load(table + slot, mask=pr, other=-1)
            pr = pr & (cand >= 0)
        # a literal EOS ends the line; labels (in the vocabulary or by prefix) are skipped
        l4 = start & (L == 4)
        lit = l4 & (tl.load(buf + p, mask=l4, other=0) == 60) & (tl.load(buf + p + 1, mask=l4, other=0) == 47) \
            & (tl.load(buf + p + 2, mask=l4, other=0) == 115) & (tl.load(buf + p + 3, mask=l4, other=0) == 62)
        isl = start & (wid >= 0) & (tl.load(vtype + wid, mask=start & (wid >= 0), other=0) == 1)
        oov = start & (wid < 0) & (L >= label_len) & (label_len > 0)
        j = 0
        while j < label_len:
            oov = oov & (tl.load(buf + p + j, mask=oov, other=0) == tl.load(label + j))
            j += 1
        isl = isl | oov
        f, slab, slit = tl.associative_scan((start.to(tl.int32), isl.to(tl.int32), lit.to(tl.int32)), 0, _carry)
        lab = tl.where(f != 0, slab, c_lab)
        litw = tl.where(f != 0, slit, c_lit)
        litstart = (start & lit).to(tl.int32)
        valid = (tl.cumsum(litstart, 0) - litstart) == 0  # not after a literal EOS
        wm = start & own & valid & (isl == 0) & (wid >= 0)
        acc += tl.load(W + wid.to(tl.int64)[:, None] * dim + d[None, :], mask=wm[:, None] & dm[None, :], other=0.0)
        cnt += tl.sum(wm.to(tl.int32), 0)
        em = own & pm & (c == 10) & valid & (eos_wid >= 0)  # EOS at the line's end
        acc += tl.load(W + (eos_wid + 0 * p).to(tl.int64)[:, None] * dim + d[None, :],
                       mask=em[:, None] & dm[None, :], other=0.0)
        cnt += tl.sum(em.to(tl.int32), 0)
        if WN > 1:
            wsel = start & valid & (isl == 0)  # Dictionary::getLine's word_hashes
            wi = wsel.to(tl.int32)
            tl.store(wh + base + nw + (tl.cumsum(wi, 0) - wi), h.to(tl.int32, bitcast=True), mask=wsel)
            nw += tl.sum(wi, 0)
            if SEGS:
                nown += tl.sum((wsel & own).to(tl.int32), 0)
                ahead += tl.sum((wsel & (own == 0)).to(tl.int32), 0)
        if MAXN > 0:
            ng = own & valid & (lab == 0) & (litw == 0)
            acc, cnt = _ngrams(buf, p, tl.full([BB], 0, tl.uint32) + _step(tl.full([], _BASIS, tl.uint32), tl.full([], 60, tl.uint8)),
                               tl.full([BB], 1, tl.int32), ng & start, acc, cnt, W, nwords, bucket, prune, dim, d, dm, MINN, MAXN, PRUNED)
            acc, cnt = _ngrams(buf, p, tl.full([BB], _BASIS, tl.uint32), tl.zeros([BB], tl.int32), ng & cstart,
                               acc, cnt, W, nwords, bucket, prune, dim, d, dm, MINN, MAXN, PRUNED)
        done = tl.sum(litstart, 0)
        c_lab = tl.sum(tl.where(ar == BB - 1, lab, 0), 0)
        c_lit = tl.sum(tl.where(ar == BB - 1, litw, 0), 0)
        cs += BB
    if WN > 1:
        if (done == 0) & (cs >= e):  # the EOS at the newline (a literal EOS is already the last word)
            tl.store(wh + base + nw, eos_hash)
            nw += 1
        tl.debug_barrier()
        mul = tl.full([], 116049371, tl.uint64)
        if SEGS:
            nk = nown  # n-grams start only at the segment's own words
        else:
            nk = nw
        for k0 in range(0, nk, BB):
            k = k0 + ar
            km = k < nk
            hw = tl.load(wh + base + k, mask=km, other=0).to(tl.int64).to(tl.uint64, bitcast=True)
            for j in tl.static_range(1, WN):
                mj = km & (k + j < nw)
                hj = tl.load(wh + base + k + j, mask=mj, other=0).to(tl.int64).to(tl.uint64, bitcast=True)
                hw = hw * mul + hj
                fid, ok = _row(hw, nwords, bucket.to(tl.uint64), prune, mj, PRUNED)
                acc += tl.load(W + fid.to(tl.int64)[:, None] * dim + d[None, :], mask=ok[:, None] & dm[None, :],
                               other=0.0)
                cnt += tl.sum(ok.to(tl.int32), 0)
    out = tl.sum(acc, 0)
    if ps < 0:
        if cnt > 0:
            out = out * (1.0 / cnt.to(tl.float64)).to(tl.float32)
        tl.store(hidden + line.to(tl.int64) * dim + d, out, mask=dm & (run != 0))
        tl.store(nfeat + line, cnt, mask=run != 0)
    else:
        tl.store(part + ps.to(tl.int64) * dim + d, out, mask=dm)
        tl.store(pcnt + ps, cnt)


@triton.jit
def _combine_kernel(comb, part, pcnt, hidden, nfeat, dim, DP: tl.constexpr):
    # one program per segmented line (comb rows: line, first partial slot, slots): sum in order, then average
    i = tl.program_id(0)
    line = tl.load(comb + 3 * i)
    first = tl.load(comb + 3 * i + 1)
    k = tl.load(comb + 3 * i + 2)
    d = tl.arange(0, DP)
    dm = d < dim
    out = tl.zeros([DP], tl.float32)
    cnt = 0
    for j in range(0, k):
        out += tl.load(part + (first + j) * dim + d, mask=dm, other=0.0)
        cnt += tl.load(pcnt + first + j)
    if cnt > 0:
        out = out * (1.0 / cnt.to(tl.float64)).to(tl.float32)
    tl.store(hidden + line * dim + d, out, mask=dm)
    tl.store(nfeat + line, cnt)


@triton.jit
def _top1_kernel(L, top_lab, top_p, n, nl, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rm = rows < n
    m = tl.full((BM,), float("-inf"), tl.float32)
    s = tl.zeros((BM,), tl.float32)
    best = tl.zeros((BM,), tl.int32)
    for j in range(0, nl, BN):
        cols = j + tl.arange(0, BN)
        lg = tl.load(L + rows[:, None].to(tl.int64) * nl + cols[None, :], mask=rm[:, None] & (cols < nl)[None, :],
                     other=float("-inf"))
        tmax = tl.max(lg, 1)
        best = tl.where(tmax > m, tl.argmax(lg, 1).to(tl.int32) + j, best)
        mn = tl.maximum(m, tmax)
        s = s * tl.exp(m - mn) + tl.sum(tl.exp(lg - mn[:, None]), 1)
        m = mn
    tl.store(top_lab + rows, best, mask=rm)
    tl.store(top_p + rows, 1.0 / s, mask=rm)


class DeviceFeatures:
    """The model's vocabulary (an open-addressing table keyed on the word hash) and input matrix on one device."""

    def __init__(self, model, device, W):
        a = model.f.getArgs()
        self.dev = torch.device(device)
        self.minn, self.maxn, self.bucket, self.wn = a.minn, a.maxn, a.bucket, max(1, a.wordNgrams)
        h = _fnv(b"</s>")
        self.eos_hash = h - (1 << 32) if h >= 1 << 31 else h
        words = model.get_words(on_unicode_error="surrogateescape")
        labels = model.get_labels(on_unicode_error="surrogateescape")
        self.nwords = len(words)
        vocab = [w.encode("utf-8", "surrogateescape") for w in list(words) + list(labels)]
        size = 1 << max(4, (4 * len(vocab) - 1).bit_length())
        table = np.full(size, -1, np.int32)
        for idx, b in enumerate(vocab):
            sl = _fnv(b) & (size - 1)
            while table[sl] >= 0:
                sl = (sl + 1) & (size - 1)
            table[sl] = idx
        off = np.zeros(len(vocab) + 1, np.int64)
        off[1:] = np.cumsum([len(b) for b in vocab])
        T = lambda x: torch.from_numpy(x).to(self.dev)
        self.table, self.tmask = T(table), size - 1
        self.vbytes = T(np.frombuffer(b"".join(vocab) or b"\0", np.uint8).copy())
        self.voff = T(off)
        self.vtype = T(np.array([0] * len(words) + [1] * len(labels), np.int8))
        self.eos_wid = next((i for i, b in enumerate(vocab) if b == b"</s>"), -1)
        self.label = torch.tensor(list(a.label.encode()) or [0], dtype=torch.uint8, device=self.dev)
        self.label_len = len(a.label.encode())
        pm = model.f.getPruneMap()  # quantized models with a cutoff: n-gram buckets to rows (-1: pruned away)
        self.pruned = len(pm) > 0
        self.prune = T(np.ascontiguousarray(pm, np.int32)) if self.pruned else self.voff
        self.W = W
        self.dim = W.shape[1]
        self.dp = triton.next_power_of_2(self.dim)

    def hidden(self, buf, off, n, hid, nf, segs=None):
        """Averaged input rows of the n lines in buf (offsets off, n + 1 values) into hid [n, dim]; nf: features per
        line. segs: segments(...) of the batch's bytes, or None (one program per line)."""
        if not n:
            return
        bb = lanes(self.dp)
        nrows = 0 if segs is None else len(segs[0]) // (4 if segs[0].ndim == 1 else 1)
        # word hashes per program (word n-grams only); per call, as two driver threads share a device
        wh = torch.empty(buf.numel() + max(n, nrows * (bb + self.wn)) + 1 if self.wn > 1 else 1, dtype=torch.int32,
                         device=self.dev)
        args = (self.table, self.tmask, self.vbytes, self.voff, self.vtype, self.W, hid, nf)
        rest = (self.eos_wid, self.label, self.label_len, self.nwords, max(self.bucket, 1), self.prune, self.dim, wh,
                self.eos_hash)
        meta = dict(MINN=max(self.minn, 1), MAXN=max(self.maxn, 0), BB=bb, DP=self.dp, WN=self.wn, PRUNED=self.pruned,
                    num_warps=WARPS)
        v = self.voff  # stands for arguments a launch does not read
        _lines_kernel[(n,)](buf, off, v, segs[3] if segs is not None else 1 << 62, *args, v, v, *rest, SEGS=False, **meta)
        if segs is not None:  # the long lines: their table's rows, then the segments' sums in order
            rows, comb, slots = segs[0], segs[1], int(segs[2])
            if isinstance(rows, np.ndarray):  # tables already on the device come from stage() (no host wait)
                rows, comb = torch.from_numpy(rows).to(self.dev), torch.from_numpy(comb).to(self.dev)
            part = torch.empty((max(slots, 1), self.dim), dtype=torch.float32, device=self.dev)
            pcnt = torch.empty(max(slots, 1), dtype=torch.int32, device=self.dev)
            _lines_kernel[(nrows,)](buf, off, rows, 0, *args, part, pcnt, *rest, SEGS=True, **meta)
            ncomb = len(segs[1]) // (3 if segs[1].ndim == 1 else 1)
            if ncomb:
                _combine_kernel[(ncomb,)](comb, part, pcnt, hid, nf, self.dim, DP=self.dp, num_warps=1)


SEGMENT = 4096  # bytes per segment of a long line (one program each)
LONG_DIV = 512  # a line is long if it has more than max(SEGMENT, batch bytes / LONG_DIV) bytes


def segments(hb, off, seg_bytes=None, long_bytes=None):
    """Table of the long lines of a batch (hb: its bytes as numpy uint8, off: n + 1 line offsets): (rows, combine
    rows, partial slots, long_bytes), or None if there is none (fasttext_pybind.segmentLines: cuts about every
    seg_bytes, after a whitespace byte; a line with a literal </s> is one whole row). A line holds up its batch only
    if it is long next to the batch's text: one program reads a line, and the device runs about a thousand at once."""
    seg_bytes = seg_bytes or SEGMENT
    long_bytes = long_bytes or max(seg_bytes, int(off[-1] - off[0]) // LONG_DIV)
    t = fasttext_pybind.segmentLines(hb, off, seg_bytes, long_bytes)
    return None if t is None else (*t, long_bytes)


def stage(segs, B, dev):
    """A segments() table copied to the device through pinned memory in B (one driver's buffers, reused after the
    batch is done): a copy from pageable memory would make the host wait for the device."""
    if segs is None:
        return None
    rows, comb = segs[0].reshape(-1), segs[1].reshape(-1)
    need = len(rows) + len(comb)
    if B.get("hseg") is None or B["hseg"].numel() < need:
        B["hseg"] = torch.empty(max(need, 4096) * 2, dtype=torch.int64, pin_memory=True)
        B["dseg"] = torch.empty(max(need, 4096) * 2, dtype=torch.int64, device=dev)
    h = B["hseg"].numpy()
    h[:len(rows)] = rows
    h[len(rows):need] = comb
    d = B["dseg"][:need]
    d.copy_(B["hseg"][:need], non_blocking=True)
    return d[:len(rows)], d[len(rows):], segs[2], segs[3]


def top1(logits, lab, p):
    n, nl = logits.shape
    if n:
        _top1_kernel[(triton.cdiv(n, 8),)](logits, lab, p, n, nl, BM=8, BN=512, num_warps=4)


try:
    from triton.language.extra import libdevice as _ld

    _exp, _log = _ld.exp, _ld.log  # full float accuracy (tl.exp and tl.log are approximations)
except Exception:  # older Triton
    _exp, _log = tl.exp, tl.log


@triton.jit
def _hs_terms_kernel(X, T, n, m, BLOCK: tl.constexpr):
    # for each internal node's logit x: log(1 - f + 1e-5) and log(f + 1e-5), f = sigmoid(x); row stride 2m + 1,
    # its last value 0 (the padding of shorter paths)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n * m
    r = i // m
    c = i % m
    x = tl.load(X + i, mask=ok, other=0.0)
    f = 1.0 / (1.0 + _exp(-x))
    base = r.to(tl.int64) * (2 * m + 1) + 2 * c
    tl.store(T + base, _log((1.0 - f) + 1e-5), mask=ok)
    tl.store(T + base + 1, _log(f + 1e-5), mask=ok)
    tl.store(T + r.to(tl.int64) * (2 * m + 1) + 2 * m, 0.0, mask=ok & (c == 0))


@triton.jit
def _hs_leaves_kernel(T, IDX, S, n, osz, m, D, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    leaves = tl.program_id(1) * BN + tl.arange(0, BN)
    rm = rows < n
    lm = leaves < osz
    s = tl.zeros((BM, BN), tl.float32)
    for j in range(0, D):  # root first, as the CPU adds them
        ix = tl.load(IDX + leaves * D + j, mask=lm, other=2 * m)
        s += tl.load(T + rows[:, None].to(tl.int64) * (2 * m + 1) + ix[None, :], mask=rm[:, None] & lm[None, :], other=0.0)
    tl.store(S + rows[:, None].to(tl.int64) * osz + leaves[None, :], s, mask=rm[:, None] & lm[None, :])


@triton.jit
def _hs_top1_kernel(T, IDX, LAB, P, n, osz, m, D, BM: tl.constexpr, BN: tl.constexpr):
    # the best leaf of each row without writing the leaves' scores: the same sums as _hs_leaves_kernel (root
    # first), a running maximum over tiles of leaves; P = exp(best) - 1e-5 in double, as the CPU predict
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rm = rows < n
    best = tl.full((BM,), float("-inf"), tl.float32)
    bl = tl.zeros((BM,), tl.int32)
    for l0 in range(0, osz, BN):
        leaves = l0 + tl.arange(0, BN)
        lm = leaves < osz
        s = tl.zeros((BM, BN), tl.float32)
        for j in range(0, D):
            ix = tl.load(IDX + leaves * D + j, mask=lm, other=2 * m)
            s += tl.load(T + rows[:, None].to(tl.int64) * (2 * m + 1) + ix[None, :], mask=rm[:, None] & lm[None, :],
                         other=0.0)
        s = tl.where(lm[None, :], s, float("-inf"))
        tmax = tl.max(s, 1)
        upd = tmax > best
        bl = tl.where(upd, tl.argmax(s, 1).to(tl.int32) + l0, bl)
        best = tl.where(upd, tmax, best)
    tl.store(LAB + rows, bl, mask=rm)
    tl.store(P + rows, (_exp(best.to(tl.float64)) - 1e-5).to(tl.float32), mask=rm)


def hs_top1(x, idx, lab, p):
    """Top leaf (lab [n, 1] int32) and its probability (p [n, 1]) from the internal nodes' logits x [n, osz - 1]:
    hs_scores and its top 1, without the [n, osz] scores."""
    n, m = x.shape
    osz, D = idx.shape
    if n:
        T = torch.empty((n, 2 * m + 1), dtype=torch.float32, device=x.device)
        _hs_terms_kernel[(triton.cdiv(n * m, 1024),)](x, T, n, m, BLOCK=1024, num_warps=4)
        _hs_top1_kernel[(triton.cdiv(n, 16),)](T, idx, lab, p, n, osz, m, D, BM=16, BN=64, num_warps=4)


def hs_scores(x, idx):
    """Leaf log-probabilities [n, osz] from the internal nodes' logits x [n, osz - 1] and the paths idx
    [osz, depth] (node * 2 + code, root first, padded with 2 * (osz - 1))."""
    n, m = x.shape
    osz, D = idx.shape
    T = torch.empty((n, 2 * m + 1), dtype=torch.float32, device=x.device)
    S = torch.empty((n, osz), dtype=torch.float32, device=x.device)
    if n:
        _hs_terms_kernel[(triton.cdiv(n * m, 1024),)](x, T, n, m, BLOCK=1024, num_warps=4)
        _hs_leaves_kernel[(triton.cdiv(n, 16), triton.cdiv(osz, 64))](T, idx, S, n, osz, m, D, BM=16, BN=64, num_warps=4)
    return S
