#!/bin/bash
# Builds Fairy-Stockfish and downloads its Janggi network, in engines/. Run once on the login node (~2 min).
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=c8eedac83fd125ee0627b12cca616a06996da91b
NET=janggi-9991472750de.nnue  # its name is the start of its sha256; from https://fairy-stockfish.github.io/nnue/
mkdir -p engines && cd engines
if [ ! -x fairy-stockfish ]; then
    [ -d src ] || git clone -q --filter=blob:none https://github.com/fairy-stockfish/Fairy-Stockfish src
    git -C src checkout -q "$COMMIT"
    make -C src/src -j4 build ARCH=x86-64-bmi2 COMP=gcc largeboards=yes all=yes > build.log 2>&1 || { tail -20 build.log; exit 1; }
    cp src/src/stockfish fairy-stockfish
fi
if [ ! -f "$NET" ]; then
    curl -sfL -o "$NET.tmp" "https://drive.google.com/uc?export=download&id=1dAEzbK1rOm8UGm_-CLdDEgeopFDcAtQP"
    [[ "$(sha256sum "$NET.tmp")" == 9991472750de* ]] || { echo "bad download of $NET"; exit 1; }
    mv "$NET.tmp" "$NET"
fi
(printf 'uci\nsetoption name UCI_Variant value janggi\nsetoption name EvalFile value %s\nposition startpos\ngo nodes 1000\n' "$PWD/$NET"
 sleep 2; echo quit) | ./fairy-stockfish | grep "NNUE evaluation using\|bestmove"
