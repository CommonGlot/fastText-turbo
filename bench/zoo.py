"""Model zoo benchmark: fastText CLI vs fastText-turbo CLI (1 and T threads) vs turbo on GPUs.
usage: zoo.py MODEL INPUT OUTDIR [gpus]   -> one JSON line on stdout"""
import json, os, socket, subprocess, sys, time
B = os.environ.get("BENCH", os.getcwd()); H = os.environ.get("MACHINE", "local")
model, inp, od = sys.argv[1:4]; ngpu = int(sys.argv[4]) if len(sys.argv) > 4 else 0
name = os.path.basename(model)[:-4] + "." + os.path.basename(inp)[:-4]; os.makedirs(od, exist_ok=True)
T = os.cpu_count()
def run(binary, path, threads=1, out=os.devnull):
    cmd = [f"{B}/bin/{H}/{binary}", "predict-prob", model, path, "1"] + (["0", str(threads)] if threads > 1 else [])
    t = time.perf_counter()
    with open(out, "w") as f:
        subprocess.run(cmd, stdout=f, check=True)
    return time.perf_counter() - t
one = f"{od}/one.txt"; open(one, "w").write("hello world\n")
N = sum(1 for _ in open(inp))
r = {"model": os.path.basename(model)[:-4], "input": os.path.basename(inp)[:-4], "host": H, "lines": N}
for b, th in (("fasttext", 1), ("turbo", 1), ("turbo", T)):
    load = min(run(b, one) for _ in range(2))
    out = f"{od}/{name}.{b}{th}.out"
    tot = run(b, inp, th, out)
    r[f"{b}{th}"] = {"load_s": round(load, 2), "total_s": round(tot, 2), "lines_per_s": round(N / max(tot - load, 1e-9), 1)}
def parse(p):
    return [(l.split(" ", 2) + ["", ""])[:2] for l in open(p).read().split("\n")[:-1]]
a, b = parse(f"{od}/{name}.fasttext1.out"), parse(f"{od}/{name}.turbo1.out")
c = parse(f"{od}/{name}.turbo{T}.out")
same = sum(x == y for x, y in zip(a, b))
r["identity"] = {"identical_lines": same, "top1_agree": sum(x[0] == y[0] for x, y in zip(a, b)),
                 "max_prob_diff": max((abs(float(x[1]) - float(y[1])) for x, y in zip(a, b) if x[1] and y[1]), default=0),
                 "threads_identical_to_1": sum(x == y for x, y in zip(b, c))}
if ngpu:
    import fasttext, torch
    m = fasttext.load_model(model)
    lines = open(inp).read().split("\n")[:-1]
    for g in sorted({1, ngpu}):
        dev = [f"cuda:{i}" for i in range(g)] if g > 1 else "cuda:0"
        m.predict(lines[:2000], k=1, device=dev)  # warm-up (kernel compile, buffers)
        torch.cuda.synchronize()
        t = time.perf_counter(); lab, pr = m.predict(lines, k=1, device=dev, threads=T); dt = time.perf_counter() - t
        top = [x[0] if len(x) else "" for x in lab]
        r[f"gpu{g}"] = {"s": round(dt, 2), "lines_per_s": round(N / dt, 1), "device": torch.cuda.get_device_name(0),
                        "top1_agree_ft": sum(x == y[0] for x, y in zip(top, a)),
                        "max_prob_diff_ft": float(max(abs(float(p[0]) - float(y[1])) for p, y in zip(pr, a) if len(p) and y[1]))}
print(json.dumps(r), flush=True)
