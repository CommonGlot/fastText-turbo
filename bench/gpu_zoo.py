"""GPU zoo: every model on 1 and N GPUs, features on the device (if the kernel covers the model) and on the CPU.
usage: [INPUTS="a b"] gpu_zoo.py NGPU THREADS model... -> JSON lines"""
import json, os, sys, time, numpy as np, torch, fasttext
from fasttext import gpu, gpu_kernels
B = os.environ.get("BENCH", os.getcwd())
ng, th = int(sys.argv[1]), int(sys.argv[2])
for name in sys.argv[3:]:
    m = fasttext.load_model(f"{B}/models/{name}.bin")
    for data in os.environ.get("INPUTS", "commonlid200k docs20k").split():
        lines = open(f"{B}/data/{data}.txt").read().split("\n")[:-1]
        ref, refp = m.predict(lines, k=1, threads=th, as_arrays=True)
        r = {"model": name, "input": data, "gpu": torch.cuda.get_device_name(0), "threads": th, "lines": len(lines),
             "device_ok": bool(gpu_kernels.supported(m))}
        for g in sorted({1, ng}):
            dev = "cuda:0" if g == 1 else [f"cuda:{i}" for i in range(g)]
            for feat in (("device", "cpu") if r["device_ok"] else ("cpu",)):
                gpu.predict(m, lines, 1, 0.0, th, dev, features=feat, as_arrays=True)  # warm-up at full size
                torch.cuda.synchronize(); t = time.perf_counter()
                l, p = gpu.predict(m, lines, 1, 0.0, th, dev, features=feat, as_arrays=True)
                dt = time.perf_counter() - t
                r[f"gpu{g}_{feat}"] = {"lines_per_s": round(len(lines) / dt), "top1_agree": int((l == ref).sum()),
                                       "max_dp": float(np.abs(p - refp).max())}
        print(json.dumps(r), flush=True)
    del m; m = None; gpu = __import__("fasttext.gpu", fromlist=["x"]); torch.cuda.empty_cache()
