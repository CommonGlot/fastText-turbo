"""Bag of Tricks Table 1 setting (h=10, bigrams, 5 epochs, bucket 10M, minCount 1) trained by fastText,
fastText-turbo (C++) and fastText-turbo's PyTorch trainer on 1 and 4 GPUs. One JSON line per run."""
import json, os, re, socket, subprocess, sys, time
B = os.environ.get("BENCH", os.getcwd()); H = os.environ.get("MACHINE", "local")
LR = {"ag_news": .25, "sogou_news": .5, "dbpedia": .5, "yelp_review_polarity": .1, "yelp_review_full": .1,
      "yahoo_answers": .1, "amazon_review_full": .05, "amazon_review_polarity": .05}
T = int(os.environ.get("THREADS", os.cpu_count())); od = f"/tmp/pbt_{H}"; os.makedirs(od, exist_ok=True)
seed = int(os.environ.get("SEED", 0))
def cli(binary, name):
    tr, te, out = f"{B}/data/tricks/{name}.train", f"{B}/data/tricks/{name}.test", f"{od}/{binary}.{name}"
    t = time.perf_counter()
    subprocess.run([f"{B}/bin/{H}/{binary}", "supervised", "-input", tr, "-output", out, "-dim", "10", "-lr",
                    str(LR[name]), "-wordNgrams", "2", "-minCount", "1", "-bucket", "10000000", "-epoch", "5",
                    "-thread", str(T), "-seed", str(seed), "-verbose", "0"], check=True, stdout=subprocess.DEVNULL)
    dt = time.perf_counter() - t
    res = subprocess.run([f"{B}/bin/{H}/{binary}", "test", out + ".bin", te], capture_output=True, text=True).stdout
    return dt, float(re.search(r"P@1\s+([\d.]+)", res).group(1))
def torch_run(name, ngpu, bs, opt, lr):
    import fasttext
    tr, te = f"{B}/data/tricks/{name}.train", f"{B}/data/tricks/{name}.test"
    dev = "cuda:0" if ngpu == 1 else [f"cuda:{i}" for i in range(ngpu)]
    t = time.perf_counter()
    m = fasttext.train_supervised_torch(input=tr, dim=10, lr=lr, wordNgrams=2, minCount=1, bucket=10000000,
                                        epoch=5, thread=T, seed=seed, verbose=0, device=dev, batch_size=bs,
                                        optimizer=opt)
    dt = time.perf_counter() - t
    return dt, m.test(te)[1]
for name in (sys.argv[1:] or LR):
    r = {"dataset": name, "host": H, "threads": T, "seed": seed}
    for b in ("fasttext", "turbo"):
        dt, p = cli(b, name); r[b] = {"s": round(dt, 2), "acc": p}
    for g, opt, lr in ((1, "sgd", LR[name]), (1, "sgd", 4 * LR[name]), (4, "sgd", LR[name]), (4, "sgd", 4 * LR[name]),
                       (1, "adagrad", .5), (4, "adagrad", .5)):
        dt, p = torch_run(name, g, 1024, opt, lr)
        r[f"torch_gpu{g}_{opt}_lr{lr:g}"] = {"s": round(dt, 2), "acc": round(p, 4)}
    print(json.dumps(r), flush=True)
