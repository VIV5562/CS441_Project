"""Summarise a sweep's output: did it work, and is the config space the right size?

Run this on the JSONL the sweep produced (locally is fine, it needs no GPU):

    python scripts/summarize.py data/train_raw_gpu*.jsonl

What we are looking for before committing to a big run:
  * how many configs OOM -- we want a healthy fraction, because the whole
    point of the application is the fit/no-fit call, and a sweep where
    everything fits teaches the model nothing about the boundary;
  * how far the analytic formula is from the measurement -- that gap is the
    thing the ML model is supposed to learn, so if it is tiny there is no
    project, and if it is wild the features are missing something.
"""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from oomnet import formula  # noqa: E402

GIB = 1024 ** 3


def load(patterns) -> pd.DataFrame:
    rows = []
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    # A job killed mid-write (scancel, time limit) can leave a
                    # truncated last line; skip it rather than lose the file.
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        print(f"skipping a malformed line in {path}")
    if not rows:
        sys.exit(f"no records found in {patterns}")

    recs = []
    for r in rows:
        cfg = r["config"]
        rec = {
            "arch": cfg["arch"],
            "precision": cfg["precision"],
            "optimizer": cfg["optimizer"],
            "batch_size": cfg["batch_size"],
            "grad_checkpoint": cfg.get("grad_checkpoint", False),
            "status": r.get("status", "?"),
            "gpu_name": r.get("gpu_name"),
            "wall_seconds": r.get("wall_seconds", float("nan")),
        }
        for k in ("peak_reserved_bytes", "peak_allocated_bytes", "peak_total_bytes",
                  "gpu_total_bytes", "baseline_used_bytes"):
            rec[k] = r.get(k, np.nan)
        rec["formula_bytes"] = formula.estimate(cfg)["formula_bytes"]
        recs.append(rec)
    return pd.DataFrame(recs)


def main() -> None:
    patterns = sys.argv[1:] or ["data/train_raw*.jsonl"]
    df = load(patterns)

    print(f"=== {len(df)} measurements ===")
    gpus = df["gpu_name"].dropna().unique()
    if len(gpus):
        cap = df["gpu_total_bytes"].dropna()
        print("GPU(s):", ", ".join(map(str, gpus)),
              f"| capacity {cap.min() / GIB:.1f}-{cap.max() / GIB:.1f} GiB")
    base = df["baseline_used_bytes"].dropna() / GIB
    if len(base):
        print(f"baseline already on card: median {base.median():.2f} GiB, max {base.max():.2f} GiB"
              + ("   <-- CONTAMINATED, card was not idle" if base.max() > 2 else ""))

    print("\n--- status ---")
    for st, n in df["status"].value_counts().items():
        print(f"  {st:<10} {n:5d}  ({n / len(df):5.1%})")

    oomish = df["status"].isin(["oom", "oom_hard"])
    print(f"\n  OOM fraction: {oomish.mean():.1%}", end="  ")
    if oomish.mean() < 0.10:
        print("<-- too low, widen the config space (bigger batch/seq/d_model)")
    elif oomish.mean() > 0.55:
        print("<-- too high, most runs are wasted; shrink the upper ranges")
    else:
        print("(healthy -- plenty of both classes near the boundary)")

    print("\n--- per architecture ---")
    g = df.groupby("arch")
    tbl = pd.DataFrame({
        "n": g.size(),
        "oom%": g.apply(lambda d: d["status"].isin(["oom", "oom_hard"]).mean() * 100,
                        include_groups=False).round(1),
        "err%": g.apply(lambda d: d["status"].isin(["error", "crash"]).mean() * 100,
                        include_groups=False).round(1),
        "sec/cfg": g["wall_seconds"].median().round(1),
    })
    print(tbl.to_string())

    ok = df[(df["status"] == "ok") & df["peak_reserved_bytes"].notna()].copy()
    if ok.empty:
        print("\nno successful CUDA measurements yet (CPU smoke run?), stopping here")
        return

    ok["peak_gib"] = ok["peak_reserved_bytes"] / GIB
    ok["util"] = ok["peak_total_bytes"] / ok["gpu_total_bytes"]
    ok["ratio"] = ok["peak_reserved_bytes"] / ok["formula_bytes"]

    print("\n--- peak reserved memory, successful runs ---")
    q = ok["peak_gib"].quantile([0, .25, .5, .75, .9, 1]).round(2)
    print("  GiB  min %.2f | p25 %.2f | median %.2f | p75 %.2f | p90 %.2f | max %.2f"
          % tuple(q.values))
    near = ((ok["util"] > 0.7) & (ok["util"] <= 1.0)).mean()
    print(f"  using >70%% of the card: {near:.1%}", end="  ")
    print("(these are the hard cases the boundary slice needs)"
          if near > 0.10 else "<-- few boundary cases, push the ranges up")

    print("\n--- measured / formula  (1.0 = the formula nailed it) ---")
    gg = ok.groupby("arch")["ratio"]
    rt = pd.DataFrame({
        "n": gg.size(),
        "median": gg.median().round(2),
        "p10": gg.quantile(.10).round(2),
        "p90": gg.quantile(.90).round(2),
    })
    print(rt.to_string())
    spread = ok["ratio"].quantile(.90) / max(ok["ratio"].quantile(.10), 1e-9)
    print(f"\n  overall median {ok['ratio'].median():.2f}, p90/p10 spread {spread:.1f}x")
    print("  A median far from 1.0 means the formula is biased -- the ML model can fix that.")
    print("  A large spread means it is also inconsistent -- that is the part worth learning.")

    worst = ok.reindex(ok["ratio"].sub(1).abs().sort_values(ascending=False).index).head(5)
    print("\n--- 5 configs the formula gets most wrong ---")
    print(worst[["arch", "precision", "optimizer", "batch_size",
                 "peak_gib", "ratio"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
