# Tests of fasttext.train_supervised_torch (skipped without PyTorch):
# - TrainFeed gives exactly the ids the library itself uses (getFeaturesBytes) and the line's label,
# - a PyTorch-trained model is about as accurate as one trained by the C++ trainer,
# - it is an ordinary fastText model: save_model / load_model give identical predictions.

import os
import random
import tempfile
import unittest

import numpy as np

import fasttext
from fasttext import FastText as F

try:
    import torch  # noqa: F401

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _write_data(path_train, path_test, seed=7):
    """10 labels whose vocabularies overlap; short test lines, so the task is not trivial."""
    rng = random.Random(seed)
    pool = ["w%d" % i for i in range(400)]
    langs = {"l%d" % i: rng.sample(pool, 80) for i in range(10)}

    def line(l, a, b):
        return " ".join(rng.choice(langs[l]) + (rng.choice("aeiou") if rng.random() < 0.3 else "")
                        for _ in range(rng.randint(a, b)))

    with open(path_train, "w") as f:
        for _ in range(60000):
            l = rng.choice(sorted(langs))
            f.write("__label__%s %s\n" % (l, line(l, 3, 20)))
    with open(path_test, "w") as f:
        for _ in range(3000):
            l = rng.choice(sorted(langs))
            f.write("__label__%s %s\n" % (l, line(l, 1, 4)))


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class TestTorchTrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.train = os.path.join(cls.dir.name, "train.txt")
        cls.test = os.path.join(cls.dir.name, "test.txt")
        _write_data(cls.train, cls.test)
        cls.kw = dict(input=cls.train, dim=32, epoch=5, lr=0.5, minCount=1, bucket=200000, minn=2, maxn=4,
                      wordNgrams=2, thread=4, seed=0, verbose=0)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_feed_matches_library_features(self):
        args, manual = F.read_args([], dict(self.kw, thread=1), F.supervised_arg_names, F.supervised_default)
        a = F._build_args(args, manual)
        ft = F._FastText(args=a)
        ft.f.prepareTraining(a)
        ids, offs, targets, _, tokens = F.fasttext.TrainFeed(ft.f, 0, 1).next(300)
        with open(self.train, encoding="utf-8") as f:
            lines = f.read().splitlines()[:300]
        fb_ids, fb_off = ft.f.getFeaturesBytes(("\n".join(lines) + "\n").encode(), 2)
        fb_ids, fb_off = np.asarray(fb_ids), np.asarray(fb_off)
        ends = np.append(offs[1:], len(ids))
        for i in range(300):
            np.testing.assert_array_equal(ids[offs[i]:ends[i]], fb_ids[fb_off[i]:fb_off[i + 1]])
        labels = ft.f.getLabels("strict")[0]
        self.assertEqual([labels[t] for t in targets], [l.split()[0] for l in lines])
        self.assertGreater(tokens, 0)

    def test_accuracy_close_to_cpp(self):
        cpp = fasttext.train_supervised(**self.kw).test(self.test)[1]
        torch_model = fasttext.train_supervised_torch(**self.kw, batch_size=64, device="cpu")
        acc = torch_model.test(self.test)[1]
        self.assertGreater(acc, cpp - 0.02, "PyTorch %.4f vs C++ %.4f" % (acc, cpp))

    def test_save_load_and_crops(self):
        m = fasttext.train_supervised_torch(**self.kw, batch_size=64, device="cpu",
                                            crop=["char:0.30:10:40", "word:0.10:2:5"], norm_prob=0.15)
        path = os.path.join(self.dir.name, "m.bin")
        m.save_model(path)
        r = fasttext.load_model(path)
        with open(self.test, encoding="utf-8") as f:
            lines = [l.split(" ", 1)[1] for l in f.read().splitlines()[:500]]
        a, b = m.predict(lines, k=2), r.predict(lines, k=2)
        self.assertEqual(a[0], b[0])
        np.testing.assert_allclose(np.array(a[1]), np.array(b[1]))

    def test_hs_and_ova_close_to_cpp(self):
        for loss in ("hs", "ova"):
            kw = dict(self.kw, loss=loss)
            cpp = fasttext.train_supervised(**kw).test(self.test)[1]
            m = fasttext.train_supervised_torch(**kw, batch_size=64, device="cpu")
            acc = m.test(self.test)[1]
            self.assertGreater(acc, cpp - 0.02, "%s: PyTorch %.4f vs C++ %.4f" % (loss, acc, cpp))
            path = os.path.join(self.dir.name, "%s.bin" % loss)
            m.save_model(path)
            self.assertEqual(fasttext.load_model(path).test(self.test), m.test(self.test))

    def test_several_devices(self):
        m = fasttext.train_supervised_torch(**self.kw, batch_size=64, device=["cpu", "cpu"], sync_every=20)
        cpp = fasttext.train_supervised(**self.kw).test(self.test)[1]
        self.assertGreater(m.test(self.test)[1], cpp - 0.03)

    def test_merge_modes(self):
        cpp = fasttext.train_supervised(**self.kw).test(self.test)[1]
        for merge in ("touched", "mean"):
            m = fasttext.train_supervised_torch(**self.kw, batch_size=64, device=["cpu", "cpu"], sync_every=20,
                                                merge=merge)
            self.assertGreater(m.test(self.test)[1], cpp - 0.03, merge)

    def test_rejects_unsupported(self):
        with self.assertRaises(ValueError):
            fasttext.train_supervised_torch(**self.kw, device="cpu", merge="nope")
        with self.assertRaises(NotImplementedError):
            fasttext.train_supervised_torch(**dict(self.kw, loss="ns"), device="cpu")
        with self.assertRaises(ValueError):
            fasttext.train_supervised_torch(**self.kw, device="cpu", row_update="nope")
        with self.assertRaises(ValueError):
            fasttext.train_supervised_torch(**self.kw, device="cpu", sync_every=0)


if __name__ == "__main__":
    unittest.main()
