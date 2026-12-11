#!/bin/bash
#SBATCH --job-name=oomnet-sweep
#SBATCH --account=YOUR-ALLOCATION-delta-gpu          # allocation, from `accounts` on a login node
#SBATCH --partition=gpuA100x4             # 4x A100 40GB per node, 48h max
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128g
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00             # ~500 configs per GPU per hour (pilot: 6.75 s/config)
#SBATCH --output=logs/sweep-%j.out
#SBATCH --error=logs/sweep-%j.err

# Runs four independent sweeps, one per GPU, each with its own seed and its own
# output file. They never share a process or a device, so there is no cross-talk
# in the memory measurements. cat the four files together afterwards.
#
#   sbatch scripts/delta_sweep.sbatch                 # defaults below
#   N_PER_GPU=400 sbatch scripts/delta_sweep.sbatch
#
# Resumable: rerunning with the same output files skips configs already measured.

set -euo pipefail

N_PER_GPU="${N_PER_GPU:-500}"
OUT_PREFIX="${OUT_PREFIX:-data/train_raw}"
STEPS="${STEPS:-5}"
TIMEOUT="${TIMEOUT:-300}"
# Stop ~5 min before the wall limit so every worker finishes cleanly.
MAX_SECONDS="${MAX_SECONDS:-3300}"

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data

# --- environment ------------------------------------------------------------
source scripts/env.sh

echo "host      : $(hostname)"
echo "python    : $(which python)"
python -c "import torch; print('torch     :', torch.__version__, '| cuda', torch.version.cuda)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

# --- fail fast if the GPUs are not actually free ----------------------------
python - <<'PY'
import torch
assert torch.cuda.is_available(), "no CUDA device visible"
for i in range(torch.cuda.device_count()):
    torch.cuda.set_device(i)
    torch.zeros(1, device=f"cuda:{i}")
    free, total = torch.cuda.mem_get_info(i)
    used_gib = (total - free) / 1024**3
    print(f"cuda:{i} {torch.cuda.get_device_properties(i).name}  "
          f"{total/1024**3:.1f} GiB total, {used_gib:.2f} GiB already used")
    assert used_gib < 2.0, f"cuda:{i} is not idle ({used_gib:.1f} GiB in use) - labels would be contaminated"
PY

# --- four sweeps, one per GPU ------------------------------------------------
pids=()
for g in 0 1 2 3; do
  python -m oomnet.sweep \
      --n "$N_PER_GPU" \
      --seed "$((100 + g))" \
      --out "${OUT_PREFIX}_gpu${g}.jsonl" \
      --device "cuda:${g}" \
      --steps "$STEPS" \
      --timeout "$TIMEOUT" \
      --max-seconds "$MAX_SECONDS" \
      > "logs/sweep-${SLURM_JOB_ID}-gpu${g}.log" 2>&1 &
  pids+=($!)
done

fail=0
for p in "${pids[@]}"; do
  wait "$p" || fail=1
done

echo "--- line counts ---"
wc -l ${OUT_PREFIX}_gpu*.jsonl || true
exit "$fail"
