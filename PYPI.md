# fastText-turbo

A fork of [fastText](https://github.com/facebookresearch/fastText). It keeps fastText's Python module
(`import fasttext`), command line and model files, and adds faster prediction and a few training options.

```bash
pip uninstall fasttext   # both packages install the `fasttext` module
pip install fasttext-turbo
pip install "fasttext-turbo[gpu]"   # also installs PyTorch, for GPU prediction and PyTorch training
```

- **Same models** as fastText, loadable in either library.
- **Same labels, faster:** about 4x on one x86 core, 1.7x on Apple silicon.
- **Faster hierarchical softmax and `.ftz`.**
- **Multi-threaded prediction**, output in input order.
- **GPU prediction** on one or more GPUs: with 48 threads, one L40S is 7.8x the CPU alone.
- **Short-text training:** `-crop`, `-normProb`.
- **Training with PyTorch** on GPUs.
- **Wheels** for Linux, macOS, Windows; Python 3.9-3.15.

```python
import fasttext

model = fasttext.load_model("model.bin")
labels, probs = model.predict(["Das ist ein kleiner Test", "Ceci est un test"], k=3, threads=8)
labels, probs = model.predict(list_of_lines, k=1, threads=16, device="cuda")
```

Documentation: <https://github.com/CommonGlot/fastText-turbo>. How it works and the benchmarks:
[Fast Inference for fastText](https://commonglot.github.io/blog/fasttext-turbo.html). MIT license, like
fastText.
