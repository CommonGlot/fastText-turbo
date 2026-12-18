# Benchmarks of the fastText-turbo paper

Scripts that produce the paper's tables and figures. Run them from one folder (or set `BENCH`).
Set `MACHINE` to a short name; binaries go to `bin/$MACHINE/`.

- `setup.sh`: clones fastText and fastText-turbo at fixed commits, downloads the 16 models, makes two venvs.
- `build_host.sh`: builds both command lines on this machine.
- `prep_tricks.py`: the eight datasets of Bag of Tricks, normalized as in `classification-results.sh`.
- `docs.py WARC_DIR OUT`: main text of the HTML pages in Common Crawl WARC files, one document per line.
- `zoo.py MODEL INPUT OUTDIR [GPUS]`: fastText vs fastText-turbo, one and all threads, GPUs, identity.
- `featstats.py`: features, bytes and words per line (cost model).
- `gpu_zoo.py GPUS THREADS MODEL...`: GPU prediction, features on the device and on the CPU.
- `avgbench.sh`: prefetch distance of the row average.
- `tricks.py`, `tricks2.py`: Bag of Tricks training, C++ and PyTorch trainers.
- `glot_prep.py OUT`, `ablation.py`: merge ablation on a GlotLID corpus subset (needs `HF_TOKEN`).

Results are JSON lines in `results/`; the paper's `figures/make_tables.py` reads them.
