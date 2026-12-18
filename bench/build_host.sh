#!/bin/bash
# per-host native CLI builds of fastText (1142dc4) and fastText-turbo (6c65c92): $B/bin/<host>/{fasttext,turbo}
set -e
B=${BENCH:-$PWD}; H=${MACHINE:-local}; T=/tmp/pb_build_$H; rm -rf $T; mkdir -p $T $B/bin/$H
for r in fasttext turbo; do (cd $B/src/$r && git archive HEAD) | tar x -C $T --one-top-level=$r; (cd $T/$r && make -j$(nproc) opt >/dev/null 2>&1); cp $T/$r/fasttext $B/bin/$H/$r; done
$B/bin/$H/turbo 2>&1 | head -1; echo BUILT $H $(lscpu | grep "Model name" | sed "s/Model name: *//")
