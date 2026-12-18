#!/bin/bash
# paperbench setup: sources, per-host builds, venvs, models, inputs. Run from the bench folder; set BENCH to use another one.
set -e
B=${BENCH:-$PWD}; mkdir -p $B/{src,models,data,logs}; cd $B
:
[ -d src/turbo ] || git clone -q https://github.com/CommonGlot/fastText-turbo src/turbo
git -C src/turbo checkout -q 6c65c92
[ -d src/fasttext ] || git clone -q https://github.com/facebookresearch/fastText src/fasttext
git -C src/fasttext checkout -q 1142dc4
# models
dl() { [ -s models/$1 ] || curl -sfL -o models/$1 "https://huggingface.co/$2/resolve/main/$3"; }
dl glotlid_v3.bin cis-lmu/glotlid model_v3.bin
dl glotlid_v4.bin cis-lmu/glotlid model_v4.bin
dl glotlid_v4_small.bin cis-lmu/glotlid model_v4_small.bin
dl openlid_v2.bin laurievb/OpenLID-v2 model.bin
dl nllb218.bin facebook/fasttext-language-identification model.bin
[ -s models/lid176.bin ] || curl -sfL -o models/lid176.bin https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
dl dclm_oh_eli5.bin mlfoundations/fasttext-oh-eli5 openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train.bin
dl preselect.bin hkust-nlp/preselect-fasttext-classifier PreSelect-classifier.bin
dl code_vs_nl.bin kenhktsui/code-natural-language-fasttext-classifier model.bin
dl textbook_v2.bin kenhktsui/llm-data-textbook-quality-fasttext-classifier-v2 model.bin
dl dolma_nsfw.bin allenai/dolma-jigsaw-fasttext-bigrams-nsfw model.bin
dl dolma_hate.bin allenai/dolma-jigsaw-fasttext-bigrams-hatespeech model.bin
dl dolma3_quality.bin allenai/dolma3-fasttext-quality-classifier model.bin
dl dolma3_topic.bin allenai/dolma3-fasttext-weborganizer-topic-classifier model.bin
dl atlantic_cc.bin marin-community/atlantic-cc-fasttext model.bin
dl register.bin oneryalcin/text-register-fasttext-classifier register_fasttext.bin
ls -la models
# venvs: turbo (torch + triton from the existing cache) and official fastText
[ -x venv-turbo/bin/python ] || uv venv -q -p 3.11 venv-turbo
uv pip install -q --python venv-turbo/bin/python torch==2.15.0 numpy resiliparse fastwarc 2>&1 | grep -v -i warn | tail -2 || true
uv pip install -q --python venv-turbo/bin/python --reinstall --no-build-isolation pybind11 setuptools wheel 2>&1 | tail -1 || true
uv pip install -q --python venv-turbo/bin/python --reinstall ./src/turbo 2>&1 | tail -2
[ -x venv-ft/bin/python ] || uv venv -q -p 3.11 venv-ft
uv pip install -q --python venv-ft/bin/python "numpy<2" pybind11 setuptools wheel 2>&1 | tail -1
uv pip install -q --python venv-ft/bin/python --reinstall ./src/fasttext 2>&1 | tail -2
venv-turbo/bin/python -c "import fasttext,torch,triton;print('turbo ok', fasttext.__file__, torch.__version__, triton.__version__)"
venv-ft/bin/python -c "import fasttext;print('ft ok', fasttext.__file__)"
echo SETUP_DONE
