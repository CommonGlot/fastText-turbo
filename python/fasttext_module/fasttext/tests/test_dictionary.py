# The dictionary counted with several threads (-dictThreads, default -thread) equals the one-reader dictionary
# (dictThreads=1): the same tokens, words, labels and counts, in the same order up to entries with equal counts.

import os
import random
import tempfile
import unittest

from fasttext import FastText as F


def _dictionary(path, dict_threads, min_count):
    kw = dict(input=path, dim=8, epoch=1, minCount=min_count, minCountLabel=0, minn=2, maxn=4, bucket=10000,
              thread=4, dictThreads=dict_threads, verbose=0)
    args, manual = F.read_args([], kw, F.supervised_arg_names, F.supervised_default)
    a = F._build_args(args, manual)
    ft = F._FastText(args=a)
    ft.f.prepareTraining(a, "")
    words = list(zip(*ft.get_words(include_freq=True)))
    labels = list(zip(*ft.get_labels(include_freq=True)))
    return ft.f.trainingTokens(), words, labels


class TestDictionary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.dir.name, "train.txt")
        rng = random.Random(3)
        pool = ["w%d" % i for i in range(3000)] + ["ü%d" % i for i in range(50)]
        with open(cls.path, "w", encoding="utf-8") as f:
            for i in range(20000):
                words = " ".join(rng.choice(pool[: rng.randint(10, len(pool))]) for _ in range(rng.randint(0, 12)))
                sep = rng.choice([" ", "  ", "\t", " \r "])
                f.write("__label__l%d%s%s\n" % (rng.randint(0, 30), sep, words))
            f.write("__label__l1 last line without newline")

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_parallel_equals_one_reader(self):
        for min_count in (1, 5, 50):
            for threads in (2, 7):
                one = _dictionary(self.path, 1, min_count)
                par = _dictionary(self.path, threads, min_count)
                self.assertEqual(one[0], par[0])  # tokens
                for a, b in ((one[1], par[1]), (one[2], par[2])):
                    self.assertEqual(dict(a), dict(b))
                    self.assertEqual([c for _, c in a], [c for _, c in b])  # same order up to equal counts


if __name__ == "__main__":
    unittest.main()
