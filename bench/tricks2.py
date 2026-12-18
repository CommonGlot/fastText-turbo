"""Extra Bag of Tricks runs: plain SGD on 4 GPUs with 16x the paper's learning rate (4x for batching, 4x for
the devices, Proposition lr)."""
import json, os, socket, time, fasttext
B = os.environ.get("BENCH", os.getcwd())
LR = {"ag_news": .25, "sogou_news": .5, "dbpedia": .5, "yelp_review_polarity": .1, "yelp_review_full": .1,
      "yahoo_answers": .1, "amazon_review_full": .05, "amazon_review_polarity": .05}
for name, lr in LR.items():
    tr, te = f"{B}/data/tricks/{name}.train", f"{B}/data/tricks/{name}.test"
    r = {"dataset": name}
    for g, mult in ((4, 16),):
        t = time.perf_counter()
        try:
          m = fasttext.train_supervised_torch(input=tr, dim=10, lr=mult * lr, wordNgrams=2, minCount=1, bucket=10000000,
                                            epoch=5, thread=20, seed=0, verbose=0, device=[f"cuda:{i}" for i in range(g)],
                                            batch_size=1024)
          dt = time.perf_counter() - t
          r[f"torch_gpu{g}_sgd_lr{mult * lr:g}"] = {"s": round(dt, 2), "acc": round(m.test(te)[1], 4)}
        except RuntimeError as e:
          r[f"torch_gpu{g}_sgd_lr{mult * lr:g}"] = {"error": str(e)[:100]}
    print(json.dumps(r), flush=True)
