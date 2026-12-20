"""Merge ablation on a GlotLID subset (20 large + 180 small labels): C++ trainer vs the torch trainer on 1 and 4
GPUs, merge "touched" vs "mean", SGD (learning rate scaled by the Proposition) and Adagrad. Macro F1 over the
large labels and over the small labels."""
import json, os, sys, time, numpy as np, fasttext
B = os.environ.get("BENCH", os.getcwd()); D = f"{B}/data/glot"
st = json.load(open(f"{D}/stats.json"))
big = {k if k.startswith("__label__") else "__label__" + k for k, v in st.items() if v["big"]}
test = [l.split(" ", 1) for l in open(f"{D}/test.txt").read().split("\n") if l]
gold = [g for g, _ in test]; text = [t for _, t in test]
TRAIN = os.environ.get("TRAIN", "train.txt")
SEED = int(os.environ.get("SEED", "0"))
P = dict(input=f"{D}/{TRAIN}", dim=64, minn=2, maxn=5, minCount=1, bucket=1000000, epoch=5, seed=SEED, verbose=0,
         wordNgrams=1, loss="softmax")
LR = 0.8

def f1s(m):
    pred = [p[0] for p in m.predict(text, k=1)[0]]
    labs = sorted(set(gold)); out = {}
    for L in labs:
        tp = sum(1 for g, p in zip(gold, pred) if g == L and p == L)
        fp = sum(1 for g, p in zip(gold, pred) if g != L and p == L)
        fn = sum(1 for g, p in zip(gold, pred) if g == L and p != L)
        out[L] = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    bigf = [v for k, v in out.items() if k in big]; smf = [v for k, v in out.items() if k not in big]
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    return {"acc": round(acc, 4), "f1_big": round(float(np.mean(bigf)), 4), "f1_small": round(float(np.mean(smf)), 4),
            "small_f1_zero": sum(v == 0 for v in smf)}

def run(name, fn):
    t = time.perf_counter()
    try:
        m = fn(); r = {"run": name, "seed": SEED, "s": round(time.perf_counter() - t, 1), **f1s(m)}
    except Exception as e:
        r = {"run": name, "error": str(e)[:120]}
    print(json.dumps(r), flush=True)

dev4 = [f"cuda:{i}" for i in range(4)]
run("cpp_48t", lambda: fasttext.train_supervised(lr=LR, thread=48, **P))
run("gpu1_sgd_4g", lambda: fasttext.train_supervised_torch(lr=4 * LR, device="cuda:0", **P))
for merge in ("touched", "mean"):
    run(f"gpu4_sgd_16g_{merge}", lambda: fasttext.train_supervised_torch(lr=16 * LR, device=dev4, merge=merge, **P))
    run(f"gpu4_sgd_4g_{merge}", lambda: fasttext.train_supervised_torch(lr=4 * LR, device=dev4, merge=merge, **P))
    run(f"gpu4_adagrad_{merge}", lambda: fasttext.train_supervised_torch(lr=0.5, device=dev4, merge=merge,
                                                                       optimizer="adagrad", **P))
