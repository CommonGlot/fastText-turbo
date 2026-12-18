import json, os, sys, numpy as np, fasttext
B = os.environ.get("BENCH", os.getcwd())
for name in sys.argv[1:]:
    m = fasttext.load_model(f"{B}/models/{name}.bin"); a = m.f.getArgs()
    for data in ("commonlid20k", "docs20k"):
        lines = open(f"{B}/data/{data}.txt").read().split("\n")[:-1]
        ids, off = m.f.getFeaturesList(lines, 0, len(lines), 16)
        nf = np.diff(off)
        print(json.dumps({"model": name, "input": data, "lines": len(lines), "feat_mean": float(nf.mean()),
              "bytes_mean": float(np.mean([len(l.encode()) for l in lines])),
              "words_mean": float(np.mean([len(l.split()) for l in lines])),
              "dim": a.dim, "labels": len(m.get_labels()), "loss": str(a.loss), "wordNgrams": a.wordNgrams,
              "minn": a.minn, "maxn": a.maxn}), flush=True)
