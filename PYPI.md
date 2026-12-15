# fastText-turbo

A fork of [fastText](https://github.com/facebookresearch/fastText). It keeps fastText's Python module
(`import fasttext`), command line and model files, and adds faster prediction and a few training options.

```bash
pip uninstall fasttext   # both packages install the `fasttext` module
pip install fasttext-turbo
pip install "fasttext-turbo[gpu]"   # also installs PyTorch, for GPU prediction and PyTorch training
```

- **Same models:** with the new options off, training gives byte-identical models to fastText. Models
  load in either library.
- **Same labels, faster:** fastText's labels, with probabilities within about 1e-5 on x86 and
  byte-identical on ARM. On one CPU core, GlotLID v3 predicts about 4x faster on x86 and 1.7x on Apple
  silicon.
- **Faster hierarchical softmax and `.ftz`.**
- **Multi-threaded prediction:** on the command line and for Python lists, output in input order.
- **GPU prediction:** CUDA or Apple silicon, through PyTorch, on one or more GPUs.
- **Short-text training:** `crop=["char:0.30:10:40"]` trains on random spans of each line; `norm_prob`
  on normalized lines.
- **Training with PyTorch:** one or more GPUs, writing ordinary fastText models.

```python
import fasttext

model = fasttext.load_model("model.bin")
labels, probs = model.predict(["Das ist ein kleiner Test", "Ceci est un test"], k=3, threads=8)
labels, probs = model.predict(list_of_lines, k=1, threads=16, device="cuda")
```

Documentation: <https://github.com/CommonGlot/fastText-turbo>. How it works and the benchmarks:
[Fast Inference for fastText](https://commonglot.github.io/blog/fasttext-turbo.html). MIT license, like
fastText.
