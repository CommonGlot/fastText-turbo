"""Smoke test of an installed fasttext-turbo wheel (run by cibuildwheel)."""
import os
import tempfile

import numpy as np

import fasttext

EXAMPLES = {
    "eng": ["This is a simple English sentence about the weather.",
            "The city is beautiful in the summer."],
    "fra": ["Ceci est une phrase simple sur le temps.",
            "La ville est belle en été."],
    "deu": ["Das ist ein einfacher Satz über das Wetter.",
            "Die Stadt ist im Sommer schön."],
}

with tempfile.TemporaryDirectory() as root:
    train = os.path.join(root, "train.txt")
    with open(train, "w", encoding="utf-8") as f:
        for label, texts in EXAMPLES.items():
            for i in range(60):
                f.write("__label__%s %s %d\n" % (label, texts[i % 2], i))
    for options in ({}, {"crop_prob": 0.5, "crop_min": 3, "crop_max": 20,
                         "norm_prob": 0.5}):
        model = fasttext.train_supervised(input=train, minn=2, maxn=4, dim=16,
                                          epoch=10, lr=0.5, thread=1,
                                          verbose=0, **options)
        labels, probs = model.predict("Die Stadt ist schön", k=2)
        assert len(labels) == 2 and isinstance(probs, np.ndarray), (labels, probs)
        path = os.path.join(root, "model.bin")
        model.save_model(path)
        again = fasttext.load_model(path)
        assert again.predict("Die Stadt ist schön", k=2)[0] == labels
        many = again.predict(["hello world", "bonjour le monde"], k=1)
        assert len(many[0]) == 2
        # A list is scored in batches (and threads): the same labels and
        # probabilities as one line at a time, empty lines included.
        lines = [t for texts in EXAMPLES.values() for t in texts] * 300 + ["", "x"]
        one = [again.predict(t, k=3) for t in lines]
        for threads in (1, 4):
            labels_b, probs_b = again.predict(lines, k=3, threads=threads)
            for (l1, p1), l2, p2 in zip(one, labels_b, probs_b):
                assert list(l1) == list(l2), (l1, l2)
                assert np.array_equal(p1, p2), (p1, p2)
        # getFeatures / getFeaturesBytes: the input rows predict averages, so their mean is the
        # sentence vector; device= (when PyTorch and a GPU are there) gives the CPU's labels.
        texts = [t for texts in EXAMPLES.values() for t in texts] + ["", "x"]
        ids, off = again.f.getFeatures([t + "\n" for t in texts], 2)
        ids_b, off_b = again.f.getFeaturesBytes("".join(t + "\n" for t in texts).encode("utf-8"), 3)
        assert np.array_equal(ids, ids_b) and np.array_equal(off, off_b)
        # getFeaturesList reads the str objects in place, as predict(list) reads its lines (a line
        # break inside a line counts as a space).
        odd = texts + ["a\nb", "\n", " ", "x\r\ny\n"]
        ids_l, off_l = again.f.getFeaturesList(odd, 0, len(odd), 3)
        ids_o, off_o = again.f.getFeaturesBytes("".join(t.replace("\n", " ") + "\n" for t in odd).encode("utf-8"), 2)
        assert np.array_equal(ids_l, ids_o) and np.array_equal(off_l, off_o)
        ids_s, off_s = again.f.getFeaturesList(odd, 2, 5, 2)
        assert np.array_equal(ids_s, ids_l[off_l[2]:off_l[5]]) and np.array_equal(off_s, off_l[2:6] - off_l[2])
        # getBytesList: the lines' UTF-8 for features built on a device, into a new or a given buffer
        buf, off_t = again.f.getBytesList(odd, 0, len(odd), 2)
        assert bytes(buf) == "".join(t.replace("\n", " ") + "\n" for t in odd).encode("utf-8")
        out = np.zeros(len(buf) + 5, np.uint8)
        size, off_u = again.f.getBytesList(odd, 0, len(odd), 2, out)
        assert size == len(buf) and bytes(out[:size]) == bytes(buf) and np.array_equal(off_t, off_u)
        assert again.f.getBytesList(odd, 0, len(odd), 2, np.zeros(3, np.uint8))[0] is None
        # as_arrays: label ids and probabilities as arrays, -1 and 0 where a line has no label
        ids_a, probs_a = again.predict(lines, k=3, threshold=0.2, threads=2, as_arrays=True)
        labels_l, probs_l = again.predict(lines, k=3, threshold=0.2, threads=2)
        names = again.get_labels()
        assert ids_a.shape == (len(lines), 3) and ids_a.dtype == np.int32 and (ids_a == -1).any()
        for r, (labs, ps) in enumerate(zip(labels_l, probs_l)):
            assert [names[i] for i in ids_a[r] if i >= 0] == list(labs) and np.allclose(probs_a[r, :len(ps)], ps)
        inp = again.get_input_matrix()
        for i, t in enumerate(texts):
            mean = inp[ids[off[i]:off[i + 1]]].mean(axis=0)
            assert np.allclose(mean, again.get_sentence_vector(t), atol=1e-6), t
        try:
            import torch
            gpu = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)
        except ImportError:
            gpu = None
        if gpu:
            from fasttext import gpu as gpu_mod
            many = (lines + odd) * 50
            labels_c, probs_c = again.predict(many, k=3, threads=2)
            for k in (1, 3):
                for features in (None, "cpu"):
                    labels_g, probs_g = gpu_mod.predict(again, many, k, 0.0, 2, gpu, features=features)
                    assert [list(x) for x in labels_g] == [list(x)[:k] for x in labels_c], (k, features)
                    assert max((np.abs(a - b[:k]).max() if len(a) else 0.0)
                               for a, b in zip(probs_g, probs_c)) < 1e-4, (k, features)
    # Hierarchical softmax: the pruned top-k search gives the labels of the full ranking (k=-1).
    hs_train = os.path.join(root, "hs.txt")
    rng = np.random.default_rng(3)
    words = ["w%d" % i for i in range(300)]
    with open(hs_train, "w", encoding="utf-8") as f:
        for i in range(3000):
            label = int(rng.integers(40))
            ws = rng.choice(words[label * 5:label * 5 + 60], 6)
            f.write("__label__l%d %s\n" % (label, " ".join(ws)))
    hs = fasttext.train_supervised(input=hs_train, loss="hs", dim=8, epoch=3, thread=1, verbose=0)
    for i in range(300):
        t = " ".join(rng.choice(words, 4))
        full_l, full_p = hs.predict(t, k=-1)
        for k in (1, 3):
            l, p = hs.predict(t, k=k)
            assert list(l) == list(full_l[:k]), (t, l, full_l[:k])
            assert np.allclose(p, full_p[:k]), (p, full_p[:k])
    if gpu:  # hs and ova on the device: the CPU's top label
        ova = fasttext.train_supervised(input=hs_train, loss="ova", dim=8, epoch=3, thread=1, verbose=0)
        texts = [" ".join(rng.choice(words, 4)) for i in range(2000)]
        for mdl in (hs, ova):
            labels_c, probs_c = mdl.predict(texts, k=1, threads=2)
            labels_g, probs_g = mdl.predict(texts, k=1, threads=2, device=gpu)
            same = np.mean([list(a) == list(b) for a, b in zip(labels_g, labels_c)])
            assert same > 0.995, (mdl.f.getArgs().loss.name, same)  # ova: equal table probabilities may swap
            assert max(np.abs(a - b).max() for a, b in zip(probs_g, probs_c) if len(a) and len(b)) < 1e-2
    try:
        fasttext.train_supervised(input=train, crop_prob=1.5, verbose=0)
    except ValueError:
        pass
    else:
        raise AssertionError("crop_prob=1.5 was accepted")

print("fasttext-turbo smoke test passed with numpy", np.__version__)
