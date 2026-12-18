#!/bin/bash
# build fastText-turbo (src/turbo) with prefetch distance 0/8/16 (FT_PREFETCH) and time prediction minus load
B=${BENCH:-$PWD}; T=/tmp/pbv; cd $B
for p in 0 8 16; do rm -rf $T$p; mkdir -p $T$p; (cd $B/src/turbo && git archive HEAD) | tar x -C $T$p
 (cd $T$p && make -j16 fasttext CXXFLAGS="-pthread -std=c++17 -march=native -O3 -funroll-loops -DNDEBUG -DFT_PREFETCH=$p" >/dev/null 2>&1) || echo BUILD_FAIL $p; done
echo "hello world" > /tmp/pbv_one.txt
t() { local s=$(date +%s.%N); "$@" > /tmp/pbv_out.txt; echo "$(date +%s.%N) - $s" | bc; }
for md in "nllb218 docs20k" "dclm_oh_eli5 docs" "glotlid_v4 commonlid200k" "glotlid_v3 commonlid20k" "lid176 commonlid200k" "openlid_v2 docs20k" "glotlid_v4 docs20k"; do set -- $md
 for b in $B/bin/${MACHINE:-local}/fasttext $B/bin/${MACHINE:-local}/turbo ${T}0/fasttext ${T}8/fasttext ${T}16/fasttext; do
  l1=$(t $b predict-prob models/$1.bin /tmp/pbv_one.txt 1); l2=$(t $b predict-prob models/$1.bin /tmp/pbv_one.txt 1)
  a1=$(t $b predict-prob models/$1.bin data/$2.txt 1); cp /tmp/pbv_out.txt /tmp/pbv_$(echo $b | md5sum | cut -c1-6).out; a2=$(t $b predict-prob models/$1.bin data/$2.txt 1)
  python3 -c "l=min($l1,$l2); a=min($a1,$a2); print('$1 $2', '$b'.split('/')[-2] + '/' + '$b'.split('/')[-1], round(a-l,3))"
 done; done
