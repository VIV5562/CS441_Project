# Source this on Delta to get a Python that has CUDA-enabled PyTorch:
#     source scripts/env.sh
#
# Delta's module names have changed between OS images, so instead of hard-coding
# one, try the likely candidates in order and keep the first that can import
# torch. If none can, print what is available and fail loudly.

_oomnet_has_torch() {
    python -c "import torch" >/dev/null 2>&1
}

if _oomnet_has_torch; then
    :
else
    for _m in anaconda3_gpu pytorch-conda pytorch; do
        if module load "$_m" >/dev/null 2>&1 && _oomnet_has_torch; then
            echo "[env] loaded module: $_m"
            break
        fi
    done
fi

if ! _oomnet_has_torch; then
    echo "[env] ERROR: could not find a Python with PyTorch."
    echo "[env] Modules that mention torch / anaconda on this system:"
    module avail 2>&1 | grep -i -E "torch|anaconda|conda" | head -20
    return 1 2>/dev/null || exit 1
fi

echo "[env] python: $(command -v python)"
