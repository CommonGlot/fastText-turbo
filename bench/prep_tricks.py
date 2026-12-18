"""Bag of Tricks datasets (Joulin et al. 2017, Table 1) from HF parquet, normalized like fastText's
classification-results.sh: lowercase, __label__ (1-based), split punctuation, shuffle."""
import io, random, re, sys, urllib.request
import pyarrow.parquet as pq
API = "https://huggingface.co/api/datasets/{}/parquet/{}/{}/{}.parquet"
SETS = {  # name: (repo, config, n_train_files, label col, text cols)
 "ag_news": ("fancyzhx/ag_news", "default", 1, "label", ["text"]),
 "sogou_news": ("community-datasets/sogou_news", "default", 3, "label", ["title", "content"]),
 "dbpedia": ("fancyzhx/dbpedia_14", "dbpedia_14", 1, "label", ["title", "content"]),
 "yelp_review_polarity": ("fancyzhx/yelp_polarity", "plain_text", 1, "label", ["text"]),
 "yelp_review_full": ("Yelp/yelp_review_full", "yelp_review_full", 1, "label", ["text"]),
 "yahoo_answers": ("community-datasets/yahoo_answers_topics", "yahoo_answers_topics", 2, "topic",
                   ["question_title", "question_content", "best_answer"]),
 "amazon_review_full": ("vgaraujov/amazon_review_full", "default", 3, "label", ["title", "content"]),
 "amazon_review_polarity": ("fancyzhx/amazon_polarity", "amazon_polarity", 4, "label", ["title", "content"]),
}
LOW = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
SUBS = [("'", " ' "), ('"', ""), (".", " . "), ("<br />", " "), (",", " , "), ("(", " ( "), (")", " ) "),
        ("!", " ! "), ("?", " ? "), (";", " "), (":", " ")]
def norm(lab, fields):
    s = (f"{lab + 1}," + ",".join(f or "" for f in fields)).replace("\n", " ").replace("\r", " ")
    s = "__label__" + s.translate(LOW)
    for a, b in SUBS:
        s = s.replace(a, b)
    return re.sub(" +", " ", s).strip()
def rows(repo, cfg, split, n, lc, tc):
    for i in range(n):
        with urllib.request.urlopen(API.format(repo, cfg, split, i)) as r:
            t = pq.read_table(io.BytesIO(r.read()), columns=[lc] + tc).to_pydict()
        yield from (norm(t[lc][j], [t[c][j] for c in tc]) for j in range(len(t[lc])))
out = sys.argv[1]
for name in sys.argv[2:] or SETS:
    repo, cfg, n, lc, tc = SETS[name]
    for split, k in (("train", n), ("test", 1)):
        L = list(rows(repo, cfg, split, k, lc, tc))
        random.Random(0).shuffle(L)
        open(f"{out}/{name}.{split}", "w").write("\n".join(L) + "\n")
        print(name, split, len(L), flush=True)
