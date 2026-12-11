"""Compare several hand-written memory formulas on the measured data.

    python scripts/formula_baselines.py

  ours        -- oomnet.formula.estimate (our crude activation term)
  static      -- params + grads + optimizer state, no activations
  korthikanti -- Korthikanti et al. 2022 Transformer activation formula (Transformers only)

Writes results/formula_baselines.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from oomnet import formula  # noqa: E402
from oomnet.data import load_records, to_frame  # noqa: E402


def scores(df: pd.DataFrame, col: str) -> dict:
    d = df[df[col].notna()]
    ok = d[~d["is_oom"]]
    big = ok[ok["peak_reserved_gib"] >= 4]
    ratio = ok["peak_reserved_gib"] / ok[col]
    k = float(ratio.median())
    y = d["is_oom"].values

    def call(mult):
        return (d[col] * mult + d["baseline_gib"] > d["gpu_total_gib"]).values

    def point(mult):
        p = call(mult)
        return float((p & y).sum() / max(y.sum(), 1)), float((p & ~y).sum() / max((~y).sum(), 1))

    rec1, fa1 = point(1.0)
    out = {
        "n": int(len(d)), "n_oom": int(y.sum()),
        "median_ratio": round(k, 3),
        "share_under_pct": round(100 * float((ratio > 1).mean()), 1),
        "mae_gib_over_4": round(float((big["peak_reserved_gib"] - big[col]).abs().mean()), 3),
        "mae_gib_over_4_after_best_factor": round(float((big["peak_reserved_gib"] - big[col] * k).abs().mean()), 3),
        "raw_catch_pct": round(100 * rec1, 1),
        "raw_false_alarm_pct": round(100 * fa1, 1),
    }
    for t in (0.95, 0.99):
        for m in np.arange(0.3, 6.0, 0.01):
            r, fa = point(m)
            if r >= t:
                out[f"factor_for_{int(t*100)}"] = round(float(m), 2)
                out[f"false_alarm_at_{int(t*100)}_pct"] = round(100 * fa, 1)
                break
    return out


def main() -> None:
    recs = load_records(str(ROOT / "data" / "train_s*.jsonl"))
    df = to_frame(recs)
    cfg_by_hash = {r["config_hash"]: r["config"] for r in recs}
    df["ours"] = df["formula_gib"]
    df["static"] = [formula.static_gib(cfg_by_hash[h]) for h in df["config_hash"]]
    df["korthikanti"] = [formula.korthikanti_gib(cfg_by_hash[h]) for h in df["config_hash"]]
    df["korthikanti"] = df["korthikanti"].astype(float)

    res = {"all_configs": {}, "transformers_only": {}}
    for col in ["ours", "static"]:
        res["all_configs"][col] = scores(df, col)
    tf = df[df["arch"] == "transformer"]
    for col in ["ours", "static", "korthikanti"]:
        res["transformers_only"][col] = scores(tf, col)

    # where does Korthikanti go wrong? split long vs short sequences
    ok = tf[~tf["is_oom"]].copy()
    ok["kr"] = ok["peak_reserved_gib"] / ok["korthikanti"]
    res["korthikanti_ratio_by_seq_len"] = {
        int(s): round(float(g["kr"].median()), 3) for s, g in ok.groupby("seq_len")
    }

    out = ROOT / "results" / "formula_baselines.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
