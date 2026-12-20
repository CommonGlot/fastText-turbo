import json, os, fasttext
B = os.environ.get("BENCH", os.getcwd())
seen, lines = set(), []
for l in open(f"{B}/data/glot/train.txt"):
    t = l.rstrip("\n").split(" ", 1)[-1]
    if t and t not in seen: seen.add(t); lines.append(t)
for m in ("register", "dolma3_topic"):
    f = fasttext.load_model(f"{B}/models/{m}.bin")
    c2, p2 = f.predict(lines, k=2, threads=16); c4, p4 = f.predict(lines, k=4, threads=16)
    f.predict(lines[:2000], k=4, device="cuda:0"); g4, q4 = f.predict(lines, k=4, device="cuda:0", threads=16)
    cpu_k = sum(a[0] != b[0] for a, b in zip(c2, c4))
    miss = [i for i in range(len(lines)) if c4[i][0] != g4[i][0]]
    print(json.dumps({"model": m, "cpu_top1_k2_vs_k4": cpu_k, "gpu_vs_cpu_k4": len(miss),
                      "nontie": sum(float(p4[i][0]) != float(p4[i][1]) for i in miss),
                      "cpu_p1_of_ties": sorted({round(float(p4[i][0]), 6) for i in miss})[:5]}), flush=True)
