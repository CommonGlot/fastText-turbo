"""Merge ablation data from the GlotLID corpus (HF cis-lmu/glotlid-corpus, token in HF_TOKEN, never written):
20 large labels (up to 150k lines each) and 180 small labels (up to 2,000 lines), 10% of every label held out."""
import json, os, random, sys, urllib.request
TOK = os.environ["HF_TOKEN"]; out = sys.argv[1]; os.makedirs(out, exist_ok=True)
API = "https://huggingface.co/api/datasets/cis-lmu/glotlid-corpus/tree/main/"
RES = "https://huggingface.co/datasets/cis-lmu/glotlid-corpus/resolve/main/"
def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": "Bearer " + TOK}), timeout=120).read()
BIG = ["deu_Latn", "fra_Latn", "spa_Latn", "rus_Cyrl", "arb_Arab", "hin_Deva", "por_Latn", "ita_Latn", "nld_Latn",
       "pol_Latn", "tur_Latn", "vie_Latn", "ind_Latn", "ukr_Cyrl", "swe_Latn", "ces_Latn", "ell_Grek", "fin_Latn",
       "hun_Latn", "ron_Latn"]
dirs = [x["path"].split("/")[1] for x in json.loads(get(API + "data")) if x["type"] == "directory"]
rng = random.Random(0)
small = rng.sample(sorted(set(dirs) - set(BIG)), 180)
train, test, stats = [], [], {}
for lab in BIG + small:
    files = sorted((x for x in json.loads(get(API + "data/" + lab)) if x["path"].endswith(".txt")), key=lambda x: x["path"])
    cap = 150000 if lab in BIG else 2000
    if lab in BIG:
        files = sorted((f for f in files if 5e6 < f["size"] < 1.2e8), key=lambda f: -f["size"])[:1]
    lines, seen = [], set()
    for f in files:
        if f["size"] > 3e7 and lab not in BIG: continue
        for l in get(RES + f["path"]).decode("utf-8", "replace").split("\n"):
            l = " ".join(l.split())
            if len(l) > 20 and l not in seen:
                seen.add(l); lines.append(l)
        if len(lines) >= cap: break
    rng.shuffle(lines); lines = lines[:cap]
    if len(lines) < 200: continue
    k = max(20, len(lines) // 10)
    test += [f"__label__{lab} {l}" for l in lines[:k]]; train += [f"__label__{lab} {l}" for l in lines[k:]]
    stats[lab] = {"big": lab in BIG, "train": len(lines) - k, "test": k}
    print(lab, len(lines), flush=True)
rng.shuffle(train)
open(f"{out}/train.txt", "w").write("\n".join(train) + "\n"); open(f"{out}/test.txt", "w").write("\n".join(test) + "\n")
json.dump(stats, open(f"{out}/stats.json", "w"), indent=0)
print("labels", len(stats), "train", len(train), "test", len(test))
