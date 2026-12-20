#!/bin/bash
# CPU ablation: build turbo with each change switched off, time predict-prob on one thread, rounds interleaved.
B=${BENCH:-$PWD}; T=/tmp/ft_abl; rm -rf $T; mkdir -p $T/bin
declare -A V=([full]="" [exact]="-DFT_EXACT" [divmod]="-DFT_DIV_MOD" [hsleft]="-DFT_HS_LEFT_FIRST" [noprefetch]="-DFT_PREFETCH=0" [alloff]="-DFT_EXACT -DFT_DIV_MOD -DFT_HS_LEFT_FIRST -DFT_PREFETCH=0")
for v in "${!V[@]}"; do cp -r "${SRC:-$(cd "$(dirname "$0")/.." && pwd)}" $T/$v; (cd $T/$v && make -j8 opt CXXFLAGS="-pthread -std=c++17 -march=native -O3 -funroll-loops -DNDEBUG ${V[$v]}" >/dev/null 2>&1) && cp $T/$v/fasttext $T/bin/$v || echo BUILD_FAIL $v; done
cp ${FASTTEXT_BIN:-$B/bin/$MACHINE/fasttext} $T/bin/fasttext
echo "built $(ls $T/bin | tr '\n' ' ')"
python3 - "$T" <<'PY'
import json, subprocess, sys, time, os
T = sys.argv[1]; B = os.environ.get("BENCH", os.getcwd()); inp = f"{B}/data/commonlid20k.txt"
one = f"{T}/one.txt"; open(one, "w").write("hello world\n"); N = sum(1 for _ in open(inp))
bins = ["fasttext", "full", "exact", "divmod", "hsleft", "noprefetch", "alloff"]
def run(b, m, p, out=os.devnull):
    t = time.perf_counter()
    with open(out, "w") as f: subprocess.run([f"{T}/bin/{b}", "predict-prob", f"{B}/models/{m}.bin", p, "1"], stdout=f, check=True)
    return time.perf_counter() - t
for m in ["glotlid_v3", "glotlid_v4", "openlid_v2", "nllb218", "glotlid_v4_small", "lid176", "dclm_oh_eli5", "dolma3_topic"]:
    res = {b: [] for b in bins}
    for rnd in range(3):
        for b in bins:
            load = min(run(b, m, one) for _ in range(2))
            res[b].append(N / max(run(b, m, inp, f"{T}/{b}.out") - load, 1e-9))
    outs = {b: open(f"{T}/{b}.out").read().split("\n") for b in bins}
    r = {"model": m, "lines": N, "lps": {b: sorted(v)[1] for b, v in res.items()}, "runs": {b: [round(x) for x in v] for b, v in res.items()},
         "same_as_ft": {b: sum(x == y for x, y in zip(outs[b], outs["fasttext"])) for b in bins}}
    print(json.dumps(r), flush=True)
PY
