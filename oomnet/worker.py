"""Measure one training configuration, in its own process.

Reads one JSON config on stdin, runs a few real training steps on random
tensors, and prints a single result line to stdout:

    @@RESULT@@{"status": "ok", "peak_allocated_bytes": ..., ...}

It must stay a separate process: the CUDA context, the caching allocator and
any fragmentation it accumulates are exactly what we are trying to measure, so
they cannot be shared between configurations.

Usage (normally called by sweep.py, not by hand):
    echo '{"arch":"mlp",...}' | python -m oomnet.worker
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from typing import Any, Dict

RESULT_MARKER = "@@RESULT@@"


def emit(result: Dict[str, Any]) -> None:
    sys.stdout.write(RESULT_MARKER + json.dumps(result) + "\n")
    sys.stdout.flush()


def is_oom(exc: BaseException) -> bool:
    oom_cls = getattr(__import__("torch"), "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def run(cfg: Dict[str, Any], device_str: str, n_steps: int) -> Dict[str, Any]:
    import torch

    from . import models
    from .config_space import config_hash, validate

    result: Dict[str, Any] = {
        "config": cfg,
        "config_hash": config_hash(cfg),
        "n_steps": n_steps,
        "torch_version": torch.__version__,
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
    }

    try:
        validate(cfg)
    except ValueError as e:
        result.update(status="invalid", error=str(e))
        return result

    cuda = device_str.startswith("cuda")
    device = torch.device(device_str)

    if cuda:
        torch.cuda.init()
        torch.cuda.set_device(device)
        # Force the context to exist before we read anything.
        torch.zeros(1, device=device)
        free_before, total = torch.cuda.mem_get_info(device)
        props = torch.cuda.get_device_properties(device)
        result.update(
            gpu_name=props.name,
            gpu_total_bytes=int(total),
            # Everything already resident: our CUDA context plus any other
            # process on a shared card. Runs where this is large are suspect.
            baseline_used_bytes=int(total - free_before),
            cuda_version=torch.version.cuda,
        )
        torch.cuda.reset_peak_memory_stats(device)

    precision = cfg["precision"]
    use_amp = precision in ("amp_fp16", "amp_bf16")
    amp_dtype = torch.float16 if precision == "amp_fp16" else torch.bfloat16
    pure_bf16 = precision == "bf16"

    t0 = time.time()
    try:
        model, make_batch, loss_fn = models.build_model(cfg, device)
        if pure_bf16:
            model = model.to(torch.bfloat16)
        model.train()
        opt = models.build_optimizer(cfg["optimizer"], model.parameters())
        scaler = torch.amp.GradScaler("cuda", enabled=(cuda and precision == "amp_fp16"))

        result["n_params"] = models.count_params(model)

        for step in range(n_steps):
            result["last_step"] = step
            x, y = make_batch()
            if pure_bf16 and x.is_floating_point():
                x = x.to(torch.bfloat16)
            opt.zero_grad(set_to_none=True)
            if use_amp and cuda:
                with torch.autocast("cuda", dtype=amp_dtype):
                    loss = loss_fn(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()
            if cuda:
                torch.cuda.synchronize(device)

        result["status"] = "ok"

    except Exception as exc:  # noqa: BLE001 - we want to classify, not propagate
        result["status"] = "oom" if is_oom(exc) else "error"
        result["error"] = f"{type(exc).__name__}: {exc}"[:500]
        if result["status"] == "error":
            result["traceback"] = traceback.format_exc()[-2000:]

    result["wall_seconds"] = round(time.time() - t0, 3)

    if cuda:
        import torch  # noqa: F811  (local re-import keeps this block self-contained)

        # Peak stats are valid even when the run OOMed: for an OOM they are a
        # lower bound on what the config would have needed.
        result["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
        result["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device))
        free_after, total = torch.cuda.mem_get_info(device)
        result["peak_total_bytes"] = int(
            result["baseline_used_bytes"] + result["peak_reserved_bytes"]
        )
        result["free_after_bytes"] = int(free_after)

    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()

    raw = sys.stdin.read()
    cfg = json.loads(raw)
    emit(run(cfg, args.device, args.steps))


if __name__ == "__main__":
    main()
