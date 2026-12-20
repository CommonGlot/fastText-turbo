"""CPU vs GPU on many distinct inputs: top-1, per-label probability change, top-1 margin, top-3 and thresholds.
usage: agree.py lines|docs -> one JSON line per model"""
import json, os, sys, fasttext
B = os.environ.get("BENCH", os.getcwd()); kind = sys.argv[1]; T = os.cpu_count()
if kind == "lines":
    seen, lines = set(), []
    for l in open(f"{B}/data/glot/train.txt"):
        t = l.rstrip("\n").split(" ", 1)[-1]
        if t and t not in seen: seen.add(t); lines.append(t)
    del seen
else:
    lines = open(f"{B}/data/docs.txt").read().split("\n")[:-1]
n = len(lines)
for m in ["lid176", "nllb218", "openlid_v2", "glotlid_v3", "glotlid_v4", "glotlid_v4_small", "dclm_oh_eli5", "dolma3_quality",
          "preselect", "atlantic_cc", "textbook_v2", "code_vs_nl", "dolma3_topic", "register", "dolma_nsfw", "dolma_hate"]:
    f = fasttext.load_model(f"{B}/models/{m}.bin")
    K = min(4, len(f.get_labels()))
    lc, pc = f.predict(lines, k=K, threads=T)
    f.predict(lines[:2000], k=K, device="cuda:0")
    lg, pg = f.predict(lines, k=K, device="cuda:0", threads=T)
    top1 = dp = 0; marg = []; t3o = t3s = 0; gaps = []; flips = {0.5: 0, 0.7: 0, 0.9: 0}; tie_eq = 0
    for a, p, b, q in zip(lc, pc, lg, pg):
        a, b = list(a), list(b); p, q = [float(x) for x in p], [float(x) for x in q]
        top1 += bool(a) and bool(b) and a[0] == b[0]
        dq = dict(zip(b, q)); dp = max([dp] + [abs(x - dq[l]) for l, x in zip(a, p) if l in dq])
        if len(p) > 1: marg.append(p[0] - p[1])
        A3, B3 = a[:3], b[:3]
        t3o += A3 == B3; t3s += set(A3) == set(B3)
        if A3 != B3:
            i = next(j for j in range(min(len(A3), len(B3))) if A3[j] != B3[j]) if any(x != y for x, y in zip(A3, B3)) else 0
            g = p[i] - p[i + 1] if i + 1 < len(p) else 1.0
            gaps.append(g); tie_eq += g == 0.0
        for t in flips:
            flips[t] += {l for l, x in zip(a[:3], p) if x >= t} != {l for l, x in zip(b[:3], q) if x >= t}
    marg.sort(); gaps.sort()
    r = {"model": m, "input": kind, "n": n, "top1_agree": top1, "max_dp_label": dp,
         "margin_le_2dp": sum(x <= 2 * dp for x in marg), "margin_lt_1e-4": sum(x < 1e-4 for x in marg),
         "margin_lt_1e-3": sum(x < 1e-3 for x in marg), "min_margin": marg[0] if marg else None,
         "top3_order": t3o, "top3_set": t3s, "top3_diff": len(gaps), "top3_diff_exact_tie": tie_eq,
         "top3_diff_gap_max": gaps[-1] if gaps else None, "top3_diff_gap_le_2dp": sum(x <= 2 * dp for x in gaps),
         "flips": {str(k): v for k, v in flips.items()}}
    print(json.dumps(r), flush=True)
