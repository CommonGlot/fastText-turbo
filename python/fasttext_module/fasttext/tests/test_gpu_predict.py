# Tests of GPU prediction with the features built on the device (gpu_kernels.py; skipped without CUDA and Triton):
# - the number of features of every line is the CPU's (getFeaturesList), for word n-grams 1, 2 and 3 with and
#   without character n-grams, including empty lines, labels, a literal EOS, tabs and non-ASCII text,
# - the top label is the CPU predict's on every line, and the probabilities differ only in the last digits.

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


def _write(path, seed=3):
    rng = random.Random(seed)
    pool = ["w%d" % i for i in range(300)] + ["ä%d" % i for i in range(50)]
    with open(path, "w") as f:
        for _ in range(20000):
            l = rng.randrange(6)
            f.write("__label__%d %s\n" % (l, " ".join(rng.choice(pool[l * 50:(l + 1) * 50 + 20])
                                                      for _ in range(rng.randint(2, 15)))))


@unittest.skipUnless(HAS_CUDA, "CUDA with Triton is not available")
class TestGpuPredict(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.train = os.path.join(cls.dir.name, "train.txt")
        _write(cls.train)
        rng = random.Random(5)
        words = ["w%d" % i for i in range(300)] + ["zz%d" % i for i in range(30)]
        cls.lines = EDGE + [" ".join(rng.choice(words) for _ in range(rng.randint(0, 60))) for _ in range(2000)]

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def _check(self, **kw):
        from fasttext import gpu, gpu_kernels
        m = fasttext.train_supervised(input=self.train, dim=24, epoch=1, minCount=1, bucket=50000, thread=2,
                                      seed=0, verbose=0, **kw)
        self.assertTrue(gpu_kernels.supported(m))
        want = np.diff(m.f.getFeaturesList(self.lines, 0, len(self.lines), 1)[1])
        W = torch.from_numpy(np.array(m.get_input_matrix())).cuda()
        F = gpu_kernels.DeviceFeatures(m, "cuda", W)
        buf, off = m.f.getBytesList(self.lines, 0, len(self.lines), 1)
        n = len(self.lines)
        hid = torch.empty((n, F.dim), dtype=torch.float32, device="cuda")
        nf = torch.empty(n, dtype=torch.int32, device="cuda")
        F.hidden(torch.from_numpy(buf).cuda(), torch.from_numpy(off).cuda(), n, hid, nf)
        np.testing.assert_array_equal(nf.cpu().numpy(), want)
        lc, pc = m.predict(self.lines, k=1, as_arrays=True)
        lg, pg = gpu.predict(m, self.lines, 1, 0.0, 2, "cuda", features="device", as_arrays=True)
        np.testing.assert_array_equal(lg, lc)
        self.assertLess(float(np.abs(pg - pc).max()), 1e-4)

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


if __name__ == "__main__":
    unittest.main()
