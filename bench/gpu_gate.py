"""Speed and identity gate for GPU prediction: run before and after a change, compare the JSON lines.
usage: gpu_gate.py NGPU THREADS [model...]   (models from models/, inputs from data/; env INPUTS)
Per model and input: lines per second (best of 3) on 1 and NGPU devices, arrays and lists, and against the
CPU predict: lines with the same top-1 label and the largest probability difference."""
import json, os, sys, time, numpy as np, torch, fasttext

B = os.environ.get("BENCH", os.getcwd())
ng, th = int(sys.argv[1]), int(sys.argv[2])
models = sys.argv[3:] or ["glotlid_v4", "glotlid_v3", "lid176", "glotlid_v4_small", "dclm_oh_eli5",
                          "dolma3_topic", "dolma_nsfw"]


def best(f, n=3):
    t = []
    for _ in range(n):
        torch.cuda.synchronize(); s = time.perf_counter(); r = f(); t.append(time.perf_counter() - s)
    return min(t), r


for name in models:
    m = fasttext.load_model(f"{B}/models/{name}.bin")
    for data in os.environ.get("INPUTS", "commonlid200k docs20k").split():
        lines = open(f"{B}/data/{data}.txt").read().split("\n")[:-1]
        ref, refp = m.predict(lines, k=1, threads=th, as_arrays=True)
        r = {"model": name, "input": data, "lines": len(lines), "gpu": torch.cuda.get_device_name(0), "threads": th}
        for g in sorted({1, ng}):
            dev = "cuda:0" if g == 1 else [f"cuda:{i}" for i in range(g)]
            m.predict(lines, k=1, threads=th, device=dev, as_arrays=True)  # warm-up at full size
            dt, (lab, p) = best(lambda: m.predict(lines, k=1, threads=th, device=dev, as_arrays=True))
            lab = np.asarray(lab).reshape(-1); p = np.asarray(p).reshape(-1)
            r[f"gpu{g}_arrays"] = {"lines_per_s": round(len(lines) / dt), "top1_agree": int((lab == ref.reshape(-1)).sum()),
                                   "max_dp": float(np.abs(p - refp.reshape(-1)).max())}
            dt, _ = best(lambda: m.predict(lines, k=1, threads=th, device=dev), n=2)
            r[f"gpu{g}_lists"] = {"lines_per_s": round(len(lines) / dt)}
        print(json.dumps(r), flush=True)
    del m
    torch.cuda.empty_cache()
