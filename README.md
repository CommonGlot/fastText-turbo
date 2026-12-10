# fastText-turbo

A fork of [fastText](https://github.com/facebookresearch/fastText) with the
same `import fasttext`, command line and model files, and:

- **Same models and labels:** trained models are byte-identical to
  fastText's and load in either; predictions give the same labels, with
  probabilities within about 1e-5 on x86 and byte-identical on ARM.
- **Faster prediction:** on one CPU core, GlotLID v3 (dimension 256) about
  4x on x86 and 1.7x on Apple silicon; a dimension-64 model 2.6x on x86.
  Quantized `.ftz` models decode their rows in an unrolled loop and sum a
  line's rows one subquantizer at a time (each sum in a register), about 1.4x
  and then 1.2x faster than in 0.1.0 (GlotLID .ftz: 8.1k -> 9.8k lines/s on
  one x86 core), and models of any width from two registers to 320
  (e.g. fastText's default 100) average their input rows in registers, as the
  widths 16-512 that fastText special-cases already did; same output.
- **Faster hierarchical softmax (`-loss hs`):** the top-k search visits the more
  probable child of each node first, so most of the tree is pruned early; the
  search stays exact (same top-1 on every line we tried). GlotLID v4 small
  (dimension 16, 2,448 labels) predicts 18% faster on full lines and 56% faster
  on 20-character lines; lid.176 gains too.
- **Multi-threaded prediction:** `fasttext predict model.bin input.txt k th threads`,
  output in input order. In Python, `model.predict(list_of_lines, k, threshold,
  threads=8)` scores the list in batches shared among the threads, without the
  GIL; the output is the same as one line at a time. On GlotLID (dimension 96,
  2,060 labels) and 100k lines, a list is 1.4x faster than one call per line
  with one thread and 8.6x with eight.
- **GPU prediction:** `model.predict(list_of_lines, k, threshold, threads=48, device="cuda")`
  (or `device=["cuda:0", "cuda:1"]`, `device="mps"` on Apple silicon, or any PyTorch device) scores a list on GPUs for softmax
  models: the CPU computes each line's features in C++ threads and each device averages the input
  rows and applies the output layer. The batch size follows each device's free memory (or
  `batch_size=`), and a batch that runs out of memory is split and retried. Labels are the CPU's;
  probabilities differ in the last float digits. GlotLID v4 on CommonLID: 143k lines/s on 48 CPU
  threads, 390k with two Tesla T4s; on an Apple M4 Pro, 149k on its 12 CPU threads and 258k on its
  GPU (`device="mps"`). Needs PyTorch: `pip install fasttext-turbo[gpu]`.
- **NumPy 1 and 2:** the `copy=False` calls that fail on NumPy 2 are fixed.
- **Short-text training:** `-cropProb`, `-cropMin`, `-cropMax`,
  `-cropUnit char|word` train on random spans of each line. `-crop unit:prob:min:max`
  (repeatable) adds more kinds of span, each line being cut by at most one, e.g.
  `-crop char:0.30:10:40 -crop word:0.10:2:5` (Python: `crop=["char:0.30:10:40", "word:0.10:2:5"]`).
  For language identification this mixture beat a single kind of span on CommonLID and on
  short-text calibration. With only the `-crop*` options above, models are byte-identical to before.
- **Normalized-text training:** `-normProb` trains on lines lowercased and
  stripped of punctuation and digits, like the CommonLID input cleaner.
- **Prebuilt wheels** for Linux, macOS and Windows, Python 3.9-3.15.

- **Training with PyTorch** (optional, `pip install fasttext-turbo[gpu]`):
  `fasttext.train_supervised_torch(...)` takes the arguments of `train_supervised` plus `device`
  (`"cuda"`, `"mps"`, `"cpu"`, a list of devices or `"cuda:all"`), `batch_size`, `workers`,
  `output_lr_scale`, `row_update` and `sync_every`, and returns an
  ordinary fastText model: the dictionary, the examples (tokens, n-gram ids, crops, normalization, target
  labels) and the saved file all come from the C++ library, so the model loads in fastText-turbo and in
  original fastText. On a 10-label test with 600k training lines it reached P@1 0.809 against 0.813 for the
  C++ trainer at batch sizes 256–4096; with batch 1024, softmax 0.813 (C++ 0.812), hierarchical softmax 0.755
  (0.742), one-vs-all 0.813 (0.804). Several devices train copies of the model on their share of the data and
  merge them every `sync_every` updates (local SGD). The default `merge="touched"` gives each input row the mean
  change of the copies that changed it and each label row the copies' changes weighted by how many lines of
  that label each saw, so a rare label trained on one device keeps its whole update; plain averaging
  (`merge="mean"`) divides it by the number of devices (on a test with 10 labels of 40 lines next to 10
  large ones, 4 devices: rare-label recall 0.53 with "touched", 0.16 with "mean", 0.61 on one device). The C++ trainer (`train_supervised`,
  `fasttext supervised`) is unchanged and stays the fastest on CPU. Losses: softmax, hs, ova.

These training options are off by default and are not stored in the model.
How it works and full benchmarks:
[Fast Inference for fastText](https://commonglot.github.io/blog/fasttext-turbo.html).

```bash
pip uninstall fasttext   # both packages install the `fasttext` module
pip install fasttext-turbo
```

Usage is the same as fastText: the Python module is still `fasttext` and the
command-line tool is still `fasttext`, so existing code works unchanged.

```python
import fasttext

model = fasttext.load_model("lid.176.bin")   # any fastText model
labels, probs = model.predict("Bonjour tout le monde", k=2)
```

The rest of this README is fastText's.

# fastText
[fastText](https://fasttext.cc/) is a library for efficient learning of word representations and sentence classification.

[![CircleCI](https://circleci.com/gh/facebookresearch/fastText/tree/master.svg?style=svg)](https://circleci.com/gh/facebookresearch/fastText/tree/master)

## Table of contents

* [Resources](#resources)
   * [Models](#models)
   * [Supplementary data](#supplementary-data)
   * [FAQ](#faq)
   * [Cheatsheet](#cheatsheet)
* [Requirements](#requirements)
* [Building fastText](#building-fasttext)
   * [Getting the source code](#getting-the-source-code)
   * [Building fastText using make (preferred)](#building-fasttext-using-make-preferred)
   * [Building fastText using cmake](#building-fasttext-using-cmake)
   * [Building fastText for Python](#building-fasttext-for-python)
* [Example use cases](#example-use-cases)
   * [Word representation learning](#word-representation-learning)
   * [Obtaining word vectors for out-of-vocabulary words](#obtaining-word-vectors-for-out-of-vocabulary-words)
   * [Text classification](#text-classification)
* [Full documentation](#full-documentation)
* [References](#references)
   * [Enriching Word Vectors with Subword Information](#enriching-word-vectors-with-subword-information)
   * [Bag of Tricks for Efficient Text Classification](#bag-of-tricks-for-efficient-text-classification)
   * [FastText.zip: Compressing text classification models](#fasttextzip-compressing-text-classification-models)
* [Join the fastText community](#join-the-fasttext-community)
* [License](#license)

## Resources

### Models
- Recent state-of-the-art [English word vectors](https://fasttext.cc/docs/en/english-vectors.html).
- Word vectors for [157 languages trained on Wikipedia and Crawl](https://github.com/facebookresearch/fastText/blob/master/docs/crawl-vectors.md).
- Models for [language identification](https://fasttext.cc/docs/en/language-identification.html#content) and [various supervised tasks](https://fasttext.cc/docs/en/supervised-models.html#content).

### Supplementary data
- The preprocessed [YFCC100M data](https://fasttext.cc/docs/en/dataset.html#content) used in [2].

### FAQ

You can find [answers to frequently asked questions](https://fasttext.cc/docs/en/faqs.html#content) on our [website](https://fasttext.cc/).

### Cheatsheet

We also provide a [cheatsheet](https://fasttext.cc/docs/en/cheatsheet.html#content) full of useful one-liners.

## Requirements

We are continuously building and testing our library, CLI and Python bindings under various docker images using [circleci](https://circleci.com/).

Generally, **fastText** builds on modern Mac OS and Linux distributions.
Since it uses some C++11 features, it requires a compiler with good C++11 support.
These include :

* (g++-4.7.2 or newer) or (clang-3.3 or newer)

Compilation is carried out using a Makefile, so you will need to have a working **make**.
If you want to use **cmake** you need at least version 2.8.9.

One of the oldest distributions we successfully built and tested the CLI under is [Debian jessie](https://www.debian.org/releases/jessie/).

For the word-similarity evaluation script you will need:

* Python 2.6 or newer
* NumPy & SciPy

For the python bindings (see the subdirectory python) you will need:

* Python version 2.7 or >=3.4
* NumPy & SciPy
* [pybind11](https://github.com/pybind/pybind11)

One of the oldest distributions we successfully built and tested the Python bindings under is [Debian jessie](https://www.debian.org/releases/jessie/).

If these requirements make it impossible for you to use fastText, please open an issue and we will try to accommodate you.

## Building fastText

We discuss building the latest stable version of fastText.

### Getting the source code

You can find our [latest stable release](https://github.com/facebookresearch/fastText/releases/latest) in the usual place.

There is also the master branch that contains all of our most recent work, but comes along with all the usual caveats of an unstable branch. You might want to use this if you are a developer or power-user.

### Building fastText using make (preferred)

```
$ wget https://github.com/facebookresearch/fastText/archive/v0.9.2.zip
$ unzip v0.9.2.zip
$ cd fastText-0.9.2
$ make
```

This will produce object files for all the classes as well as the main binary `fasttext`.
If you do not plan on using the default system-wide compiler, update the two macros defined at the beginning of the Makefile (CC and INCLUDES).

### Building fastText using cmake

For now this is not part of a release, so you will need to clone the master branch.

```
$ git clone https://github.com/facebookresearch/fastText.git
$ cd fastText
$ mkdir build && cd build && cmake ..
$ make && make install
```

This will create the fasttext binary and also all relevant libraries (shared, static, PIC).

### Building fastText for Python

For now this is not part of a release, so you will need to clone the master branch.

```
$ git clone https://github.com/facebookresearch/fastText.git
$ cd fastText
$ pip install .
```

For further information and introduction see python/README.md

## Example use cases

This library has two main use cases: word representation learning and text classification.
These were described in the two papers [1](#enriching-word-vectors-with-subword-information) and [2](#bag-of-tricks-for-efficient-text-classification).

### Word representation learning

In order to learn word vectors, as described in [1](#enriching-word-vectors-with-subword-information), do:

```
$ ./fasttext skipgram -input data.txt -output model
```

where `data.txt` is a training file containing `UTF-8` encoded text.
By default the word vectors will take into account character n-grams from 3 to 6 characters.
At the end of optimization the program will save two files: `model.bin` and `model.vec`.
`model.vec` is a text file containing the word vectors, one per line.
`model.bin` is a binary file containing the parameters of the model along with the dictionary and all hyper parameters.
The binary file can be used later to compute word vectors or to restart the optimization.

### Obtaining word vectors for out-of-vocabulary words

The previously trained model can be used to compute word vectors for out-of-vocabulary words.
Provided you have a text file `queries.txt` containing words for which you want to compute vectors, use the following command:

```
$ ./fasttext print-word-vectors model.bin < queries.txt
```

This will output word vectors to the standard output, one vector per line.
This can also be used with pipes:

```
$ cat queries.txt | ./fasttext print-word-vectors model.bin
```

See the provided scripts for an example. For instance, running:

```
$ ./word-vector-example.sh
```

will compile the code, download data, compute word vectors and evaluate them on the rare words similarity dataset RW [Thang et al. 2013].

### Text classification

This library can also be used to train supervised text classifiers, for instance for sentiment analysis.
In order to train a text classifier using the method described in [2](#bag-of-tricks-for-efficient-text-classification), use:

```
$ ./fasttext supervised -input train.txt -output model
```

where `train.txt` is a text file containing a training sentence per line along with the labels.
By default, we assume that labels are words that are prefixed by the string `__label__`.
This will output two files: `model.bin` and `model.vec`.
Once the model was trained, you can evaluate it by computing the precision and recall at k (P@k and R@k) on a test set using:

```
$ ./fasttext test model.bin test.txt k
```

The argument `k` is optional, and is equal to `1` by default.

In order to obtain the k most likely labels for a piece of text, use:

```
$ ./fasttext predict model.bin test.txt k
```

or use `predict-prob` to also get the probability for each label

```
$ ./fasttext predict-prob model.bin test.txt k
```

where `test.txt` contains a piece of text to classify per line.
Doing so will print to the standard output the k most likely labels for each line.
The argument `k` is optional, and equal to `1` by default.
See `classification-example.sh` for an example use case.
In order to reproduce results from the paper [2](#bag-of-tricks-for-efficient-text-classification), run `classification-results.sh`, this will download all the datasets and reproduce the results from Table 1.

If you want to compute vector representations of sentences or paragraphs, please use:

```
$ ./fasttext print-sentence-vectors model.bin < text.txt
```

This assumes that the `text.txt` file contains the paragraphs that you want to get vectors for.
The program will output one vector representation per line in the file.

You can also quantize a supervised model to reduce its memory usage with the following command:

```
$ ./fasttext quantize -output model
```
This will create a `.ftz` file with a smaller memory footprint. All the standard functionality, like `test` or `predict` work the same way on the quantized models:
```
$ ./fasttext test model.ftz test.txt
```
The quantization procedure follows the steps described in [3](#fasttextzip-compressing-text-classification-models). You can
run the script `quantization-example.sh` for an example.


## Full documentation

Invoke a command without arguments to list available arguments and their default values:

```
$ ./fasttext supervised
Empty input or output path.

The following arguments are mandatory:
  -input              training file path
  -output             output file path

The following arguments are optional:
  -verbose            verbosity level [2]

The following arguments for the dictionary are optional:
  -minCount           minimal number of word occurrences [1]
  -minCountLabel      minimal number of label occurrences [0]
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
  -loss               loss function {ns, hs, softmax} [softmax]
  -thread             number of threads [12]
  -pretrainedVectors  pretrained word vectors for supervised learning []
  -saveOutput         whether output params should be saved [0]

The following arguments for quantization are optional:
  -cutoff             number of words and ngrams to retain [0]
  -retrain            finetune embeddings if a cutoff is applied [0]
  -qnorm              quantizing the norm separately [0]
  -qout               quantizing the classifier [0]
  -dsub               size of each sub-vector [2]
```

Defaults may vary by mode. (Word-representation modes `skipgram` and `cbow` use a default `-minCount` of 5.)

## References

Please cite [1](#enriching-word-vectors-with-subword-information) if using this code for learning word representations or [2](#bag-of-tricks-for-efficient-text-classification) if using for text classification.

### Enriching Word Vectors with Subword Information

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

### Bag of Tricks for Efficient Text Classification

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

### FastText.zip: Compressing text classification models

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


## Join the fastText community

* Facebook page: https://www.facebook.com/groups/1174547215919768
* Google group: https://groups.google.com/forum/#!forum/fasttext-library
* Contact: [egrave@fb.com](mailto:egrave@fb.com), [bojanowski@fb.com](mailto:bojanowski@fb.com), [ajoulin@fb.com](mailto:ajoulin@fb.com), [tmikolov@fb.com](mailto:tmikolov@fb.com)

See the CONTRIBUTING file for information about how to help out.

## License

fastText is MIT-licensed.
