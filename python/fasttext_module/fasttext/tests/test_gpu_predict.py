# Tests of GPU prediction (gpu.py, gpu_kernels.py; skipped without CUDA and Triton), for every kind of model
# (softmax, hs, ova, ns; word n-grams 1-3 with and without character n-grams; quantized with and without a
# cutoff and a quantized output layer):
# - the number of features of every line built on the device is the CPU's (getFeaturesList), including empty
#   lines, labels, a literal EOS, tabs and non-ASCII text,
# - with the features on the device and on the CPU, the top label is the CPU predict's on every line, the
#   probabilities differ only in the last digits, and k = 3 with a threshold gives the CPU's labels,
# - long lines built in segments give the CPU's feature counts and the same averages as whole lines,
# - features=None: small word n-gram models without character n-grams use the CPU for short lines on one
#   device with 32+ threads, the device otherwise.

import os
import random
import tempfile
import unittest

import numpy as np

import fasttext

try:
    import torch
    import triton  # noqa: F401

    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_CUDA = False

EDGE = ["", "x", "__label__a y </s> z", "a  b\tc\vd", "</s>", "word </s> after", "ünïcöde 日本 \U0001f642 ok",
        "  leading and trailing  ", "__label__b", "unknownword anotherunknown"]


def _write(path, labels=6, seed=3):
    rng = random.Random(seed)
    pool = ["w%d" % i for i in range(300)] + ["ä%d" % i for i in range(50)]
    with open(path, "w") as f:
        for _ in range(20000):
            l = rng.randrange(labels)
            a = (l % 6) * 50
            f.write("__label__%d %s\n" % (l, " ".join(rng.choice(pool[a:a + 70]) for _ in range(rng.randint(2, 15)))))


@unittest.skipUnless(HAS_CUDA, "CUDA with Triton is not available")
class TestGpuPredict(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.train = os.path.join(cls.dir.name, "train.txt")
        _write(cls.train)
        cls.train300 = os.path.join(cls.dir.name, "train300.txt")  # a quantized output layer needs 256+ rows
        _write(cls.train300, labels=300)
        rng = random.Random(5)
        words = ["w%d" % i for i in range(300)] + ["zz%d" % i for i in range(30)]
        cls.lines = EDGE + [" ".join(rng.choice(words) for _ in range(rng.randint(0, 60))) for _ in range(2000)]

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def _check(self, quantize=None, train=None, **kw):
        from fasttext import gpu, gpu_kernels
        train = train or self.train
        m = fasttext.train_supervised(input=train, dim=24, epoch=1 if train == self.train else 5, minCount=1, bucket=50000, thread=2,
                                      seed=0, verbose=0, **kw)
        if quantize is not None:
            m.quantize(input=train, retrain=False, thread=2, verbose=0, **quantize)
            self.assertTrue(m.is_quantized())
        self.assertTrue(gpu_kernels.supported(m))
        want = np.diff(m.f.getFeaturesList(self.lines, 0, len(self.lines), 1)[1])
        W = torch.from_numpy(m.f.getDenseRows(False)).cuda()
        F = gpu_kernels.DeviceFeatures(m, "cuda", W)
        buf, off = m.f.getBytesList(self.lines, 0, len(self.lines), 1)
        n = len(self.lines)
        hid = torch.empty((n, F.dim), dtype=torch.float32, device="cuda")
        nf = torch.empty(n, dtype=torch.int32, device="cuda")
        F.hidden(torch.from_numpy(buf).cuda(), torch.from_numpy(off).cuda(), n, hid, nf)
        np.testing.assert_array_equal(nf.cpu().numpy(), want)
        # fastText's sigmoid (ova, ns) is a 512-step table without interpolation: a score that differs in the last
        # bit can fall into the next step, 16 / 512 * 0.25 in probability at most
        tol = 16 / 512 * 0.25 if kw.get("loss") in ("ova", "ns") else 1e-4
        lc, pc = m.predict(self.lines, k=1, as_arrays=True)
        l2, p2 = m.predict(self.lines, k=2, as_arrays=True)
        l3, p3 = m.predict(self.lines, k=3, threshold=0.05, as_arrays=True)
        for feats in ("device", "cpu"):
            lg, pg = gpu.predict(m, self.lines, 1, 0.0, 2, "cuda", features=feats, as_arrays=True)
            # the top label is the CPU's, except where the CPU's best two are tied: then it is the CPU's second
            ok = (lg[:, 0] == lc[:, 0]) | ((np.abs(p2[:, 0] - p2[:, 1]) <= max(tol, 1e-6)) & (lg[:, 0] == l2[:, 1]))
            self.assertTrue(ok.all(), "top labels differ on %d lines" % int((~ok).sum()))
            if feats == "device":
                top = lg[:, 0]
            self.assertLessEqual(float(np.abs(np.sort(pg, 1) - np.sort(pc, 1)).max()), tol)
            lg, pg = gpu.predict(m, self.lines, 3, 0.05, 2, "cuda", features=feats, as_arrays=True)
            # the CPU's heap orders labels with equal probabilities in no fixed way (sigmoids saturate, so ns and
            # ova rows often tie): every row that differs must have a tie on the CPU
            self.assertLessEqual(float(np.abs(np.sort(pg, 1) - np.sort(p3, 1)).max()), tol)
            for i in np.nonzero(~(lg == l3).all(axis=1))[0]:
                allp = np.array(m.predict(self.lines[i], k=-1)[1], np.float32)  # every label's probability
                shown = p3[i][p3[i] > 0]
                self.assertTrue(any((np.abs(allp - v) <= max(tol, 1e-7)).sum() > 1 for v in shown),
                                "line %d differs without a tie" % i)
        labels, probs = m.predict(self.lines, k=1, device="cuda")  # lists, in the CPU's format
        names = m.get_labels()
        self.assertEqual(labels, [(names[i],) if i >= 0 else () for i in top] if isinstance(labels[0], tuple)
                         else [[names[i]] if i >= 0 else [] for i in top])

    def test_tf32_off(self):  # a caller's TF32 setting must not change the scores, and is restored after the call
        from fasttext import gpu
        m = fasttext.train_supervised(input=self.train, dim=24, epoch=1, minCount=1, thread=2, seed=0, verbose=0)
        mm = torch.backends.cuda.matmul
        old = mm.allow_tf32
        try:
            mm.allow_tf32 = False
            l0, p0 = gpu.predict(m, self.lines, 3, 0.0, 2, "cuda", as_arrays=True)
            mm.allow_tf32 = True
            l1, p1 = gpu.predict(m, self.lines, 3, 0.0, 2, "cuda", as_arrays=True)
            self.assertTrue(mm.allow_tf32)
            np.testing.assert_array_equal(l0, l1)
            np.testing.assert_array_equal(p0, p1)
        finally:
            mm.allow_tf32 = old

    def test_words_only(self):
        self._check(wordNgrams=1)

    def test_char_ngrams(self):
        self._check(wordNgrams=1, minn=2, maxn=5)

    def test_word_bigrams(self):
        self._check(wordNgrams=2)

    def test_word_trigrams_and_char_ngrams(self):
        self._check(wordNgrams=3, minn=3, maxn=6)

    def test_word_bigrams_ova(self):
        self._check(wordNgrams=2, loss="ova")

    def test_ns(self):
        self._check(wordNgrams=2, loss="ns")

    def test_hs(self):
        self._check(wordNgrams=1, minn=2, maxn=4, loss="hs")

    def test_quantized(self):
        self._check(wordNgrams=1, minn=2, maxn=5, quantize={})

    def test_quantized_cutoff_qout(self):  # pruned dictionary (prune map) and a quantized output matrix
        self._check(wordNgrams=2, minn=2, maxn=5, quantize={"cutoff": 2000, "qout": True}, train=self.train300)

    def test_quantized_cutoff_hs(self):
        self._check(wordNgrams=1, minn=2, maxn=4, loss="hs", quantize={"cutoff": 500})

    def test_long_lines_in_segments(self):
        # long lines run as segments (cut after whitespace, word n-grams read ahead, partial sums combined): the
        # features match the CPU's and the averages match one program per line, also with tiny segments
        from fasttext import gpu, gpu_kernels
        rng = random.Random(7)
        words = ["w%d" % i for i in range(300)] + ["a", "b", "ä", "日本", "__label__1", "zz9", "\U0001f642"]
        seps = [" ", " ", " ", "  ", "\t", " \v "]
        long_ = ["".join(rng.choice(words) + rng.choice(seps) for _ in range(rng.randint(100, 3000)))
                 for _ in range(40)]
        long_ += ["x " * 2000, "a" * 5000 + " b", " " * 3000 + "w1", "w1 " * 500 + "</s> w2 " * 10,
                  "w1 w2 w3 " * 300 + "   "]
        lines = long_ + self.lines[:500]
        for kw in ({"wordNgrams": 1}, {"wordNgrams": 3, "minn": 2, "maxn": 5}, {"wordNgrams": 2, "loss": "ova"}):
            m = fasttext.train_supervised(input=self.train, dim=24, epoch=1, minCount=1, bucket=50000, thread=2,
                                          seed=0, verbose=0, **kw)
            want = np.diff(m.f.getFeaturesList(lines, 0, len(lines), 1)[1])
            F = gpu_kernels.DeviceFeatures(m, "cuda", torch.from_numpy(m.f.getDenseRows(False)).cuda())
            buf, off = m.f.getBytesList(lines, 0, len(lines), 1)
            n = len(lines)
            out = []
            for size in (None, 64, 257, 4096):
                segs = None if size is None else gpu_kernels.segments(buf, off, size, size)
                if size is not None:
                    self.assertIsNotNone(segs)
                hid = torch.empty((n, F.dim), dtype=torch.float32, device="cuda")
                nf = torch.empty(n, dtype=torch.int32, device="cuda")
                F.hidden(torch.from_numpy(buf).cuda(), torch.from_numpy(off).cuda(), n, hid, nf, segs)
                np.testing.assert_array_equal(nf.cpu().numpy(), want, "segment size %s" % size)
                out.append(hid.cpu().numpy())
            for h in out[1:]:
                np.testing.assert_allclose(h, out[0], rtol=1e-4, atol=1e-6)
            lc, pc = m.predict(lines, k=1, as_arrays=True)
            lg, pg = gpu.predict(m, lines, 1, 0.0, 2, "cuda", as_arrays=True)
            self.assertGreaterEqual(float((lg[:, 0] == lc[:, 0]).mean()), 0.999)
            tol = 16 / 512 * 0.25 if kw.get("loss") == "ova" else 1e-4
            self.assertLessEqual(float(np.abs(pg - pc).max()), tol)


    def test_cpu_features_rule(self):
        # features=None: a small word n-gram model without character n-grams on one device with 32+ threads gets
        # its features from the CPU, with 2 threads or on two devices from the device; same top labels either way
        from fasttext import gpu
        m = fasttext.train_supervised(input=self.train, dim=24, epoch=1, minCount=1, bucket=50000, thread=2,
                                      seed=0, verbose=0, wordNgrams=2)
        lc, _ = m.predict(self.lines, k=1, as_arrays=True)
        docs = [" ".join([l] * 40) for l in self.lines[:300]]  # mean over CPU_CHARS: the device
        ld, _ = m.predict(docs, k=1, as_arrays=True)
        for lines, ref, threads, dev, on in ((self.lines, lc, gpu.CPU_THREADS, "cuda", "cpu"),
                                             (self.lines, lc, 2, "cuda", "device"),
                                             (self.lines, lc, gpu.CPU_THREADS, ["cuda:0", "cuda:0"], "device"),
                                             (docs, ld, gpu.CPU_THREADS, "cuda", "device")):
            st = {}
            lg, _ = gpu.predict(m, lines, 1, 0.0, threads, dev, as_arrays=True, stats=st)
            self.assertEqual(st["features_on"], on)
            self.assertGreaterEqual(float((lg[:, 0] == ref[:, 0]).mean()), 0.999)


if __name__ == "__main__":
    unittest.main()
