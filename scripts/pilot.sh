#!/bin/bash
# Pilot run: measure 24 configs on one GPU, then print a summary.
#
# Run this INSIDE a GPU session (after `srun ... --pty bash`), from anywhere:
#     bash ~/oomnet-proj/scripts/pilot.sh
#
# Takes roughly 3-8 minutes. Everything it prints is what we need to decide
# whether the big run is set up correctly.

set -u
cd "$(dirname "$0")/.." || exit 1

echo "================ 1/3 environment ================"
source scripts/env.sh || exit 1

python - <<'PY'
import torch
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda)
print("GPU visible:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    print(f"GPU: {p.name} | {total / 2**30:.1f} GiB total | {(total - free) / 2**30:.2f} GiB already in use")
PY

if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo
    echo "!!! No GPU visible. You are probably on the LOGIN node, not inside srun."
    echo "!!! Run the srun command first, wait for the prompt to change, then run this again."
    exit 1
fi

echo
echo "================ 2/3 measuring 24 configs ================"
mkdir -p data
python -m oomnet.sweep --n 24 --seed 999 --out data/pilot.jsonl --device cuda:0 --timeout 240

echo
echo "================ 3/3 summary ================"
python scripts/summarize.py data/pilot.jsonl \
    || echo "(summary script failed -- that is OK, data/pilot.jsonl is what matters)"

echo
echo "PILOT DONE"
