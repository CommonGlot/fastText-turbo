# fastText-turbo

A fork of [fastText](https://github.com/facebookresearch/fastText), a library for word representations
and text classification. It keeps fastText's Python module (`import fasttext`), command line and model
files, and adds faster prediction and a few training options.

- **Same models:** with the new options off, training gives byte-identical models to fastText. Models
  load in either library.
- **Same labels, faster:** predictions give fastText's labels, with probabilities within about 1e-5 on
  x86 and byte-identical on ARM. On one CPU core, GlotLID v3 (dimension 256) predicts about 4x faster on
  x86 and 1.7x faster on Apple silicon; a dimension-64 model 2.6x on x86.
- **Faster hierarchical softmax and `.ftz`:** the `-loss hs` search stays exact and visits the more
  probable child first. A GlotLID v4 small model (dimension 16, 2,448 labels) predicts 18% faster on
  full lines and 56% faster on 20-character lines. Quantized models: GlotLID `.ftz` 8.1k -> 9.8k lines/s.
- **Multi-threaded prediction:** on the command line and for Python lists, output in input order.
- **GPU prediction:** CUDA or Apple silicon, through PyTorch.
- **Short-text training:** `-crop` trains on random spans of each line; `-normProb` on normalized lines.
- **Training with PyTorch:** one or more GPUs, writing ordinary fastText models.
- **Wheels** for Linux, macOS and Windows, Python 3.9-3.15, NumPy 1 and 2.

How it works and the full benchmarks:
[Fast Inference for fastText](https://commonglot.github.io/blog/fasttext-turbo.html).

## Table of contents

* [Installation](#installation)
* [Resources](#resources)
* [Requirements](#requirements)
* [Building fastText-turbo](#building-fasttext-turbo)
* [Example use cases](#example-use-cases)
   * [Text classification](#text-classification)
   * [Language identification](#language-identification)
   * [Multi-threaded prediction](#multi-threaded-prediction)
   * [GPU prediction](#gpu-prediction)
   * [Training on short text](#training-on-short-text)
   * [Training on normalized text](#training-on-normalized-text)
   * [Training with PyTorch](#training-with-pytorch)
   * [Quantization](#quantization)
   * [Word representation learning](#word-representation-learning)
* [Full documentation](#full-documentation)
* [References](#references)
* [Contributing](#contributing)
* [License](#license)

## Installation

```bash
pip uninstall fasttext          # both packages install the `fasttext` module
pip install fasttext-turbo
pip install "fasttext-turbo[gpu]"   # also installs PyTorch, for GPU prediction and PyTorch training
```

- Existing code works unchanged: the module is still `fasttext`, the command is still `fasttext`.
- The latest version from GitHub: `pip install git+https://github.com/CommonGlot/fastText-turbo.git`.

## Resources

- fastText's models work as they are: [English word vectors](https://fasttext.cc/docs/en/english-vectors.html),
  [word vectors for 157 languages](https://fasttext.cc/docs/en/crawl-vectors.html),
  [language identification](https://fasttext.cc/docs/en/language-identification.html) (`lid.176.bin`) and
  [supervised models](https://fasttext.cc/docs/en/supervised-models.html).
- [GlotLID](https://huggingface.co/cis-lmu/glotlid) is a language identifier trained with fastText-turbo.
- fastText's documentation applies: [tutorials](https://fasttext.cc/docs/en/supervised-tutorial.html),
  [options](https://fasttext.cc/docs/en/options.html), [Python module](https://fasttext.cc/docs/en/python-module.html),
  [FAQ](https://fasttext.cc/docs/en/faqs.html) and [cheatsheet](https://fasttext.cc/docs/en/cheatsheet.html)
  (also in `docs/`). This README covers what fastText-turbo adds.

## Requirements

- Wheels: Python 3.9-3.15 and NumPy 1 or 2. Nothing to compile.
- From source: a C++17 compiler (GCC or Clang; MSVC on Windows) and `make`, or CMake 3.8 or newer.
- Python from source: also pybind11 2.12 or newer (installed by `pip install .`).
- GPU prediction and PyTorch training: PyTorch, with CUDA or Apple silicon (`mps`).

## Building fastText-turbo

### Getting the source code

```bash
git clone https://github.com/CommonGlot/fastText-turbo.git
cd fastText-turbo
```

### Building with make (preferred)

```bash
make opt
```

- Builds the command-line tool `./fasttext` with `-O3 -march=native`.
- `-march=native` makes the binary fast on this CPU; it may not run on older CPUs.
- On x86 such a build is faster than the generic wheels. GlotLID v4 on one core: 4.2x faster than
  official fastText with `make opt`, 2.7x with generic SSE flags.
- Plain `make` builds without `-O3`; `make debug` builds for a debugger.

### Building with cmake

```bash
mkdir build && cd build && cmake ..
make && make install
```

- Builds the `fasttext` binary and the libraries (shared, static, PIC), also with `-O3 -march=native`.

### Building for Python

```bash
pip install .
```

- Builds the Python module with your Python's default flags, like the wheels.

## Example use cases

### Text classification

Train a classifier:

```bash
./fasttext supervised -input train.txt -output model
```

- `train.txt` has one example per line: its labels, then its text. Labels are words that start with
  `__label__`, e.g. `__label__fra_Latn Bonjour tout le monde`.
- Writes `model.bin` (the model) and `model.vec` (the word vectors).

Evaluate it:

```bash
./fasttext test model.bin test.txt k
./fasttext test-label model.bin test.txt k
```

- `test` prints the number of lines `N`, precision at k `P@k` and recall at k `R@k`; `k` is optional (1).
- `test-label` prints F1, precision and recall for every label.

Predict:

```bash
./fasttext predict model.bin input.txt k
./fasttext predict-prob model.bin input.txt k
```

- One line of text per line of `input.txt` (`-` reads from standard input).
- Prints the k most probable labels of each line; `predict-prob` adds their probabilities.

Sentence vectors (the mean of the line's word and n-gram vectors):

```bash
./fasttext print-sentence-vectors model.bin < text.txt
```

### Language identification

```python
import fasttext
from huggingface_hub import hf_hub_download

model = fasttext.load_model(hf_hub_download("cis-lmu/glotlid", "model.bin"))
labels, probs = model.predict("Bonjour tout le monde", k=3)
```

- A string gives one prediction; its line breaks count as spaces.
- `k` is the number of labels returned; `threshold=` drops labels below that probability.
- Any fastText model works the same way, e.g. `lid.176.bin`.

### Multi-threaded prediction

Python:

```python
labels, probs = model.predict(list_of_lines, k=1, threads=8)
```

- A list gives one prediction per item, in the same order.
- The list is scored in batches shared among `threads` threads, without the GIL.
- The output is the same as one call per line. With GlotLID (dimension 96, 2,060 labels) and 100k
  lines: 1.4x faster than one call per line with one thread, 8.6x with eight.

Command line:

```bash
./fasttext predict-prob model.bin input.txt 1 0.0 8
```

- The arguments after the input file are `k`, the probability threshold and the number of threads.
- The output keeps the input order.

### GPU prediction

```python
labels, probs = model.predict(list_of_lines, k=1, threads=16, device="cuda")
```

- `device` is `"cuda"`, `"cuda:1"`, a list such as `["cuda:0", "cuda:1"]`, `"mps"` (Apple silicon) or any
  PyTorch device.
- The CPU builds each line's features with `threads` threads, in several pipelines; each device averages
  the input rows and applies the output layer, on 2-3 threads of its own. All devices share one queue.
- The batch size follows each device's free memory (or `batch_size=`). A batch that runs out of memory
  is split and retried.
- Labels are the CPU's; probabilities differ in the last float digits.
- Needs PyTorch, a list of lines, and an unquantized softmax model (`-loss softmax`, `.bin`).
- GlotLID v4 (2,580 labels), 1.48M CommonLID lines, lines/s (x86 server, 24 cores / 48 threads, NVIDIA L40S):

  | Threads | CPU | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs |
  |---|---|---|---|---|---|
  | 8 | 63k | 701k | 689k | 683k | 689k |
  | 16 | 110k | 1.06M | 1.19M | 1.21M | 1.23M |
  | 24 | 148k | 1.12M | 1.39M | 1.39M | 1.37M |
  | 48 | 162k | 1.26M | 1.49M | 1.59M | 1.60M |

- Apple M4 Pro: 113k on its 12 CPU threads, 289k on its GPU (`mps`).
- The CPU's feature building is the limit, so give each GPU about 12-16 physical cores. With fewer
  threads, more GPUs do not help.
- One process for all GPUs beat one process per GPU on 24 threads, and was within 1% on 48 (except four
  GPUs: copies 7% faster).
- The cheapest per line in the cloud: one L40S with 32 vCPUs. See the
  [blog post](https://commonglot.github.io/blog/fasttext-turbo.html#gpus).

### Training on short text

```bash
./fasttext supervised -input train.txt -output model -crop char:0.30:10:40 -crop word:0.10:2:5
```

- Each `-crop unit:prob:min:max` is one kind of span. `unit` is `char` or `word`.
- Every time a line is read in training, one random draw picks at most one kind. Here: with probability
  0.30 the model sees a random span of 10-40 characters of the line, with probability 0.10 a span of 2-5
  words, otherwise the whole line.
- The span length is drawn uniformly from `min` to `max`. A line shorter than that is kept whole.
- Characters are counted in the words joined by single spaces, so a character span can start or end
  inside a word.
- The probabilities must add up to 1 or less. Labels stay the same.
- One kind can also be given as `-cropProb 0.3 -cropMin 10 -cropMax 40 -cropUnit char` (needs
  `1 <= cropMin <= cropMax`).
- Python: `train_supervised(..., crop=["char:0.30:10:40", "word:0.10:2:5"])`, or `crop_prob`,
  `crop_min`, `crop_max`, `crop_unit`.
- For language identification, this mix beat a single kind of span on CommonLID and on short-text
  calibration.

### Training on normalized text

```bash
./fasttext supervised -input train.txt -output model -normProb 0.1
```

- With probability `normProb` a line is lowercased and its punctuation and digits are removed, as the
  CommonLID input cleaner does. This happens after any crop.
- The model then also works on input cleaned that way.
- Python: `norm_prob=0.1`.
- The training options above are off by default and are not stored in the model.

### Training with PyTorch

```python
import fasttext

model = fasttext.train_supervised_torch(input="train.txt", dim=96, minn=2, maxn=5, epoch=2,
                                        device="cuda:all", batch_size=1024)
model.save_model("model.bin")
```

- Takes the arguments of `train_supervised`; losses `softmax`, `hs` and `ova`; no autotune.
- Returns an ordinary fastText model. The dictionary, the examples (crops and normalization included) and
  the saved file come from the C++ library, so the model also loads in original fastText.
- `device`: `"cuda"`, `"mps"`, `"cpu"`, a list of devices, or `"cuda:all"` for every GPU.
- `batch_size`: examples per update and device. `workers`: C++ threads that read examples.
- `optimizer`: `"sgd"` (fastText's update, default), `"adagrad"` or `"adam"`; `warmup`: share of training
  with a rising learning rate.
- Several devices train copies of the model and merge them every `sync_every` updates. The default
  `merge="touched"` keeps the whole update of a rare label trained on one device; `merge="mean"` divides it
  by the number of devices.
- `dictionary="dict.bin"` caches the dictionary for the next run on the same input.
- Accuracy is close to the C++ trainer's: on a 10-label test with 600k lines, P@1 0.813 with softmax (C++
  0.812), 0.755 with hs (0.742), 0.813 with ova (0.804).
- The C++ trainer (`train_supervised`, `fasttext supervised`) is unchanged and stays the fastest on CPU.

### Quantization

```bash
./fasttext quantize -input train.txt -output model -qnorm -retrain -cutoff 100000
./fasttext test model.ftz test.txt
```

- Writes `model.ftz`, a smaller model that loses a little accuracy.
- `-cutoff` keeps that many words and n-grams; `-retrain` then fine-tunes the model on `-input`.
- `-qnorm` quantizes the norms separately; `-qout` also quantizes the output layer.
- `test`, `predict` and the Python API work the same on `.ftz` models. GPU prediction does not.

### Word representation learning

```bash
./fasttext skipgram -input data.txt -output model
./fasttext print-word-vectors model.bin < queries.txt
./fasttext nn model.bin
./fasttext analogies model.bin
```

- `skipgram` (or `cbow`) learns vectors from the UTF-8 text in `data.txt`, with character n-grams of 3
  to 6 characters. It writes `model.bin` and `model.vec` (one vector per line).
- `print-word-vectors` prints a vector for each word of `queries.txt`, also for words not seen in
  training (from their n-grams).
- `nn` asks for a word and prints its nearest neighbors; `analogies` asks for three words.
- `word-vector-example.sh` downloads data, trains vectors and evaluates them.

## Full documentation

Run a command without arguments to list its arguments and their defaults:

```
$ ./fasttext supervised
Empty input or output path.

The following arguments are mandatory:
  -input              training file path
  -output             output file path

The following arguments are optional:
  -verbose            verbosity level [2]

The following arguments for the dictionary are optional:
  -minCount           minimal number of word occurences [1]
  -minCountLabel      minimal number of label occurences [0]
  -wordNgrams         max length of word ngram [1]
  -bucket             number of buckets [2000000]
  -minn               min length of char ngram [0]
  -maxn               max length of char ngram [0]
  -t                  sampling threshold [0.0001]
  -label              labels prefix [__label__]

The following arguments for training are optional:
  -lr                 learning rate [0.1]
  -lrUpdateRate       change the rate of updates for the learning rate [100]
  -dim                size of word vectors [100]
  -ws                 size of the context window [5]
  -epoch              number of epochs [5]
  -neg                number of negatives sampled [5]
  -loss               loss function {ns, hs, softmax, one-vs-all} [softmax]
  -thread             number of threads (set to 1 to ensure reproducible results) [12]
  -pretrainedVectors  pretrained word vectors for supervised learning []
  -saveOutput         whether output params should be saved [false]
  -seed               random generator seed  [0]
  -cropProb           probability of training on a random span of a line [0]
  -cropMin            min span length [1]
  -cropMax            max span length [0]
  -cropUnit           span unit: char or word [char]
  -crop               unit:prob:min:max, one more kind of span, repeatable (e.g. -crop word:0.1:1:1 -crop char:0.15:5:40); each line is cut by at most one kind []
  -normProb           probability of training on the CommonLID-style
                      normalized line (lowercased, without punctuation
                      and digits) [0]

The following arguments are for autotune:
  -autotune-validation            validation file to be used for evaluation
  -autotune-metric                metric objective {f1, f1:labelname} [f1]
  -autotune-predictions           number of predictions used for evaluation  [1]
  -autotune-duration              maximum duration in seconds [300]
  -autotune-modelsize             constraint model file size [] (empty = do not quantize)

The following arguments for quantization are optional:
  -cutoff             number of words and ngrams to retain [0]
  -retrain            whether embeddings are finetuned if a cutoff is applied [false]
  -qnorm              whether the norm is quantized separately [false]
  -qout               whether the classifier is quantized [false]
  -dsub               size of each sub-vector [2]
```

- Defaults vary by mode: `skipgram` and `cbow` use `-minCount 5`, `-minn 3`, `-maxn 6`, `-lr 0.05`.
- `./fasttext` alone lists the commands; `./fasttext predict` shows the prediction arguments.

## References

- Cite fastText's papers: [1] for word representations, [2] for text classification, [3] for quantization.
- fastText-turbo: [Fast Inference for fastText](https://commonglot.github.io/blog/fasttext-turbo.html).

[1] P. Bojanowski\*, E. Grave\*, A. Joulin, T. Mikolov, [*Enriching Word Vectors with Subword Information*](https://arxiv.org/abs/1607.04606)

```
@article{bojanowski2017enriching,
  title={Enriching Word Vectors with Subword Information},
  author={Bojanowski, Piotr and Grave, Edouard and Joulin, Armand and Mikolov, Tomas},
  journal={Transactions of the Association for Computational Linguistics},
  volume={5},
  year={2017},
  issn={2307-387X},
  pages={135--146}
}
```

[2] A. Joulin, E. Grave, P. Bojanowski, T. Mikolov, [*Bag of Tricks for Efficient Text Classification*](https://arxiv.org/abs/1607.01759)

```
@InProceedings{joulin2017bag,
  title={Bag of Tricks for Efficient Text Classification},
  author={Joulin, Armand and Grave, Edouard and Bojanowski, Piotr and Mikolov, Tomas},
  booktitle={Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics: Volume 2, Short Papers},
  month={April},
  year={2017},
  publisher={Association for Computational Linguistics},
  pages={427--431},
}
```

[3] A. Joulin, E. Grave, P. Bojanowski, M. Douze, H. Jégou, T. Mikolov, [*FastText.zip: Compressing text classification models*](https://arxiv.org/abs/1612.03651)

```
@article{joulin2016fasttext,
  title={FastText.zip: Compressing text classification models},
  author={Joulin, Armand and Grave, Edouard and Bojanowski, Piotr and Douze, Matthijs and J{\'e}gou, H{\'e}rve and Mikolov, Tomas},
  journal={arXiv preprint arXiv:1612.03651},
  year={2016}
}
```

(\* These authors contributed equally.)

## Contributing

- Report problems and ideas in [issues](https://github.com/CommonGlot/fastText-turbo/issues).
- Pull requests are welcome.

## License

MIT, like fastText (see `LICENSE`).
