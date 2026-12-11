#!/bin/bash
# Measure the hand-designed test set (configs/test_set.jsonl) on one GPU.
#
# Submit from ~/oomnet-proj on Delta:
#   sbatch --account=YOUR-ALLOCATION-delta-gpu --partition=gpuA100x4-interactive --nodes=1 --ntasks=1 \
#          --gpus-per-node=1 --cpus-per-task=8 --mem=32g --time=01:00:00 \
#          --job-name=oom-test --output=logs/test-%j.out --wrap="bash scripts/run_test_set.sh"
#
# Resumable: rerunning skips configs already in data/test_raw.jsonl.

# No `set -u` here: Lmod's `module` function, which env.sh may call to load
# PyTorch, can reference unset variables and would abort the job.
cd "$(dirname "$0")/.." || exit 1
mkdir -p data logs
source scripts/env.sh || exit 1
python -c "import torch; p = torch.cuda.get_device_properties(0); print('GPU:', p.name, round(p.total_memory / 2**30, 1), 'GiB')"
python -m oomnet.sweep --configs configs/test_set.jsonl --out data/test_raw.jsonl \
    --device cuda:0 --steps 5 --timeout 300 --max-seconds 3300
echo "TEST SET DONE"
wc -l data/test_raw.jsonl
