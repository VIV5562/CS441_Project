"""Load sweep output (JSONL) into a flat DataFrame for analysis and modelling.

One row per measured config. Config fields are flattened into columns, the
analytic formula's components are attached as columns too (they double as
features), and the two labels are made explicit:

    is_oom            -- bool, the classification label (all rows)
    peak_reserved_gib -- float, the regression label (only rows with is_oom == False)
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd

from . import formula

GIB = 1024 ** 3
CONFIG_COLS = [
    "arch", "precision", "optimizer", "batch_size", "grad_checkpoint",
    "n_layers", "hidden", "input_dim", "n_blocks", "base_channels", "image_size",
    "d_model", "n_heads", "ffn_mult", "seq_len", "vocab_size",
]


def _expand(patterns: Iterable[str]) -> List[Path]:
    paths: List[Path] = []
    for pat in patterns:
        hits = sorted(glob.glob(str(pat)))
        paths.extend(Path(h) for h in hits)
    return paths


def load_records(patterns: Iterable[str] | str) -> List[dict]:
    if isinstance(patterns, str):
        patterns = [patterns]
    out = []
    for path in _expand(patterns):
        m = re.search(r"_s(\d+)\.jsonl$", path.name)
        seed = int(m.group(1)) if m else -1
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # truncated last line from a killed job
                rec["_file"] = path.name
                rec["_seed"] = seed
                out.append(rec)
    return out


def to_frame(records: List[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        cfg = r["config"]
        row = {c: cfg.get(c) for c in CONFIG_COLS}
        row["grad_checkpoint"] = bool(cfg.get("grad_checkpoint", False))
        row["slice"] = cfg.get("slice", "train")
        row["model_name"] = cfg.get("model_name")
        row["config"] = cfg
        row["status"] = r.get("status")
        row["file"] = r["_file"]
        row["seed"] = r["_seed"]
        row["config_hash"] = r.get("config_hash")
        row["gpu_name"] = r.get("gpu_name")
        row["gpu_total_gib"] = r.get("gpu_total_bytes", np.nan) / GIB
        row["baseline_gib"] = r.get("baseline_used_bytes", np.nan) / GIB
        row["peak_reserved_gib"] = r.get("peak_reserved_bytes", np.nan) / GIB
        row["peak_allocated_gib"] = r.get("peak_allocated_bytes", np.nan) / GIB
        row["wall_seconds"] = r.get("wall_seconds", np.nan)

        est = formula.estimate(cfg)
        row["n_params"] = est["n_params"]
        row["param_gib"] = est["param_bytes"] / GIB
        row["grad_gib"] = est["grad_bytes"] / GIB
        row["optimizer_gib"] = est["optimizer_bytes"] / GIB
        row["activation_gib"] = est["activation_bytes"] / GIB
        row["formula_gib"] = est["formula_gib"]
        rows.append(row)

    df = pd.DataFrame(rows)
    df["is_oom"] = df["status"].isin(["oom", "oom_hard"])
    # Only these two statuses carry a usable label; drop anything else
    # (timeouts, crashes) rather than guess what they mean.
    df = df[df["status"].isin(["ok", "oom", "oom_hard"])].copy()
    # A successful run's peak is exact; an OOM run's is only a lower bound.
    df.loc[df["is_oom"], "peak_reserved_gib"] = np.nan
    df = df.drop_duplicates("config_hash", keep="first").reset_index(drop=True)
    return df


def load(patterns: Iterable[str] | str) -> pd.DataFrame:
    return to_frame(load_records(patterns))
