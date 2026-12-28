#!/bin/bash
# Run once on the login node, and again after each `git pull` when no job is running.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v g++ > /dev/null || { echo "g++ is needed to build the engine"; exit 1; }
uv sync --extra gpu
mkdir -p outputs/slurm runs
uv run --no-sync python -c "
import torch
from azero import _engine as E
assert E.Position().perft(4) == 1106159, 'wrong move generator'
print('engine ok, torch', torch.__version__, 'cuda build', torch.version.cuda)"
