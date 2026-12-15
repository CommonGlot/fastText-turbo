# fastText-turbo in WebAssembly

[fastText](https://fasttext.cc/) is a library for efficient learning of word representations and sentence classification.

In this document we present how to use fastText in a browser with WebAssembly.


# Requirements

[fastText](https://fasttext.cc/) builds on modern Mac OS and Linux distributions.
Since it uses C\++11 features, it requires a compiler with good C++11 support.
You will need [emscripten](https://emscripten.org/) and a [browser that supports WebAssembly](https://caniuse.com/#feat=wasm).


# Building WebAssembly binaries

First, download and install emscripten sdk as [described here](https://emscripten.org/docs/getting_started/downloads.html#installation-instructions)


Make sure you activated the PATH for emscripten:
```bash
$ source /path/to/emsdk/emsdk_env.sh
```

Clone the [repository](https://github.com/CommonGlot/fastText-turbo).

```bash
$ git clone https://github.com/CommonGlot/fastText-turbo.git
```

Build WebAssembly binaries:
```bash
$ cd fastText-turbo
$ make wasm
$ node webassembly/test.mjs   # trains, saves, reloads and predicts a tiny model
```

Tested with Emscripten 7.0.5 and Node 26: GlotLID v4 and v4 small gave the native build's top-3 labels
on 2,000 CommonLID lines (probabilities within 1.2e-7).


