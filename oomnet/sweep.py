"""Drive the measurement sweep: sample configs, run each in a fresh process,
append one JSON line per config to the output file.

The output file is the dataset. The sweep is resumable -- configs whose hash is
already in the file are skipped -- so it is safe to Ctrl-C it, hit a job time
limit, or run it again later to add more data.

    # 500 random configs from the training distribution
    python -m oomnet.sweep --n 500 --out data/train_raw.jsonl

    # a hand-written test slice
    python -m oomnet.sweep --configs configs/test_real.jsonl --out data/test_raw.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set

from .config_space import ARCHS, bin_report, config_hash, sample_many
from .worker import RESULT_MARKER

DEFAULT_CAPACITY_GIB = 40.0  # Delta's gpuA100x4 nodes


def detect_capacity_gib(device: str) -> float:
    """Ask the GPU how big it is, so the sampler stratifies against the real card."""
    try:
        import torch

        if torch.cuda.is_available():
            idx = int(device.split(":")[1]) if ":" in device else 0
            return torch.cuda.get_device_properties(idx).total_memory / 1024 ** 3
    except Exception:
        pass
    print(f"could not read a GPU capacity, assuming {DEFAULT_CAPACITY_GIB:.0f} GiB")
    return DEFAULT_CAPACITY_GIB


def load_done(path: Path) -> Set[str]:
    done: Set[str] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["config_hash"])
            except Exception:
                continue
    return done


def read_configs(path: Path) -> List[Dict[str, Any]]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                out.append(json.loads(line))
    return out


def run_one(cfg: Dict[str, Any], device: str, steps: int, timeout: int) -> Dict[str, Any]:
    """Run one config in a subprocess. Never raises."""
    cmd = [sys.executable, "-m", "oomnet.worker", "--device", device, "--steps", str(steps)]
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            input=json.dumps(cfg),
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
    except subprocess.TimeoutExpired:
        return {
            "config": cfg,
            "config_hash": config_hash(cfg),
            "status": "timeout",
            "wall_seconds": round(time.time() - t0, 3),
        }

    for line in proc.stdout.splitlines():
        if line.startswith(RESULT_MARKER):
            return json.loads(line[len(RESULT_MARKER):])

    # No result line: the process died hard. A CUDA OOM that the allocator
    # cannot recover from, an OS OOM-kill, or a segfault all land here, so we
    # keep the tail of stderr and classify it later rather than guessing now.
    tail = (proc.stderr or "")[-1500:]
    status = "oom_hard" if "out of memory" in tail.lower() else "crash"
    return {
        "config": cfg,
        "config_hash": config_hash(cfg),
        "status": status,
        "returncode": proc.returncode,
        "stderr_tail": tail,
        "wall_seconds": round(time.time() - t0, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="JSONL file to append to")
    ap.add_argument("--n", type=int, default=0, help="number of random configs to sample")
    ap.add_argument("--configs", help="JSONL file of configs to run instead of sampling")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--archs", nargs="*", default=None, choices=ARCHS)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--max-seconds", type=int, default=0, help="stop after this much wall time")
    ap.add_argument(
        "--capacity-gib",
        type=float,
        default=None,
        help="card capacity the sampler stratifies against (default: ask the GPU)",
    )
    args = ap.parse_args()

    if not args.n and not args.configs:
        ap.error("pass --n for a random sweep or --configs for a fixed list")

    capacity = args.capacity_gib
    if capacity is None and args.n:
        capacity = detect_capacity_gib(args.device)
        print(f"sampling against a {capacity:.1f} GiB card")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    configs = (
        read_configs(Path(args.configs))
        if args.configs
        else sample_many(args.n, seed=args.seed, archs=args.archs, capacity_gib=capacity)
    )
    if args.n:
        print("sampled size distribution:")
        print(bin_report(configs, capacity))

    done = load_done(out_path)
    todo = [c for c in configs if config_hash(c) not in done]
    print(f"{len(configs)} configs, {len(configs) - len(todo)} already measured, {len(todo)} to go")

    counts: Dict[str, int] = {}
    t_start = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for i, cfg in enumerate(todo, 1):
            res = run_one(cfg, args.device, args.steps, args.timeout)
            f.write(json.dumps(res) + "\n")
            f.flush()
            st = res.get("status", "?")
            counts[st] = counts.get(st, 0) + 1
            peak = res.get("peak_reserved_bytes")
            peak_s = f"{peak / 1024 ** 3:6.2f} GiB" if peak else "     -    "
            print(
                f"[{i}/{len(todo)}] {cfg['arch']:<11} bs={cfg['batch_size']:<5} "
                f"{cfg['precision']:<9} {st:<8} {peak_s}  ({res.get('wall_seconds', 0):.1f}s)",
                flush=True,
            )
            if args.max_seconds and time.time() - t_start > args.max_seconds:
                print("hit --max-seconds, stopping early (rerun to continue)")
                break

    elapsed = time.time() - t_start
    print(f"\ndone in {elapsed / 60:.1f} min: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
