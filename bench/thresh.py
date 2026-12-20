"""CPU vs GPU agreement beyond top-1: top-3 labels (set and order) and the label set above p >= 0.5/0.7/0.9.
usage: thresh.py INPUT  -> one JSON line per model"""
import json, os, sys, fasttext
B = os.environ.get("BENCH", os.getcwd()); inp = sys.argv[1]
lines = open(inp).read().split("\n")[:-1]; T = os.cpu_count()
for m in ["lid176", "nllb218", "openlid_v2", "glotlid_v3", "glotlid_v4", "glotlid_v4_small", "dclm_oh_eli5", "dolma3_quality",
          "preselect", "atlantic_cc", "textbook_v2", "code_vs_nl", "dolma3_topic", "register", "dolma_nsfw", "dolma_hate"]:
    f = fasttext.load_model(f"{B}/models/{m}.bin")
    lc, pc = f.predict(lines, k=3)
    f.predict(lines[:2000], k=3, device="cuda:0")
    lg, pg = f.predict(lines, k=3, device="cuda:0", threads=T)
    r = {"model": m, "input": os.path.basename(inp)[:-4], "n": len(lines),
         "top3_order": sum(list(a) == list(b) for a, b in zip(lc, lg)),
         "top3_set": sum(set(a) == set(b) for a, b in zip(lc, lg)),
         "max_dp3": float(max(max((abs(x - y) for x, y in zip(p, q)), default=0) for p, q in zip(pc, pg)))}
    for t in (0.5, 0.7, 0.9):
        sc = [{l for l, p in zip(a, pp) if p >= t} for a, pp in zip(lc, pc)]
        sg = [{l for l, p in zip(a, pp) if p >= t} for a, pp in zip(lg, pg)]
        r[f"same_at_{t}"] = sum(x == y for x, y in zip(sc, sg))
        # lines whose top CPU probability is within 1e-3 of the threshold: where a flip could happen
        r[f"near_{t}"] = sum(1 for pp in pc if len(pp) and abs(pp[0] - t) < 1e-3)
    print(json.dumps(r), flush=True)
