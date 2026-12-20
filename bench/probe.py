"""(1) ova ties: are all top-1 differences exact ties on the CPU? (2) worst documents: CPU and GPU against a float64
reference computed from the model's rows."""
import json, os, sys, numpy as np, fasttext
B = os.environ.get("BENCH", os.getcwd())
seen, lines = set(), []
for l in open(f"{B}/data/glot/train.txt"):
    t = l.rstrip("\n").split(" ", 1)[-1]
    if t and t not in seen: seen.add(t); lines.append(t)
docs = open(f"{B}/data/docs.txt").read().split("\n")[:-1]
for m, data, name in (("register", lines, "lines"), ("dolma3_topic", lines, "lines"), ("openlid_v2", lines, "lines"),
                      ("register", docs, "docs"), ("dolma3_topic", docs, "docs")):
    f = fasttext.load_model(f"{B}/models/{m}.bin")
    lc, pc = f.predict(data, k=2, threads=16); f.predict(data[:2000], k=2, device="cuda:0")
    lg, pg = f.predict(data, k=2, device="cuda:0", threads=16)
    miss = [(i, float(pc[i][0] - pc[i][1])) for i in range(len(data)) if lc[i][0] != lg[i][0]]
    tie = sum(g == 0.0 for _, g in miss)
    print(json.dumps({"model": m, "input": name, "top1_diff": len(miss), "exact_tie": tie,
                      "max_gap_nontie": max([g for _, g in miss if g > 0], default=None),
                      "gpu_label_in_cpu_tie": sum(lg[i][0] in lc[i] for i, _ in miss)}), flush=True)
# float64 reference for the documents with the largest per-label change (OpenLID-v2, word n-grams 1)
f = fasttext.load_model(f"{B}/models/openlid_v2.bin")
K = 4
lc, pc = f.predict(docs, k=K, threads=16); f.predict(docs[:2000], k=K, device="cuda:0")
lg, pg = f.predict(docs, k=K, device="cuda:0", threads=16)
def dmax(a, p, b, q):
    d = dict(zip(b, q)); return max([abs(float(x) - float(d[l])) for l, x in zip(a, p) if l in d] + [0])
worst = sorted(range(len(docs)), key=lambda i: -dmax(lc[i], pc[i], lg[i], pg[i]))[:5]
A = f.get_input_matrix().astype(np.float64); U = f.get_output_matrix().astype(np.float64); labs = f.get_labels()
for i in worst:
    ids = []
    for w in docs[i].split() + ["</s>"]:
        ids += list(f.get_subwords(w)[1])
    h = A[ids].mean(0); z = U @ h; p = np.exp(z - z.max()); p /= p.sum()
    ref = {labs[j]: p[j] for j in np.argsort(-p)[:K]}
    err = lambda a, q: max(abs(float(x) - ref[l]) for l, x in zip(a, q) if l in ref)
    print(json.dumps({"doc": i, "bytes": len(docs[i].encode()), "features": len(ids), "cpu_vs_gpu": dmax(lc[i], pc[i], lg[i], pg[i]),
                      "cpu_vs_ref": err(lc[i], pc[i]), "gpu_vs_ref": err(lg[i], pg[i]), "top_cpu": [lc[i][0], float(pc[i][0])],
                      "top_gpu": [lg[i][0], float(pg[i][0])], "top_ref": max(ref, key=ref.get)}), flush=True)
