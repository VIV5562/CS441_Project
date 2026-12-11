"""PRELIMINARY: does a quick GBT on the formula residual beat the formula?

Not the final evaluation -- that uses hand-designed test slices and grouped
splits. This is 5-fold random CV on the training sweep, only to check that
there is headroom worth building a project around.

    python scripts/quick_preview.py "data/train_s*.jsonl"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from oomnet.data import load  # noqa: E402

NUM = ["batch_size", "n_layers", "hidden", "input_dim", "n_blocks", "base_channels",
       "image_size", "d_model", "n_heads", "ffn_mult", "seq_len", "vocab_size",
       "n_params", "param_gib", "grad_gib", "optimizer_gib", "activation_gib", "formula_gib"]
CAT = ["arch", "precision", "optimizer"]


def features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUM].astype(float).fillna(0.0)
    X = np.log1p(X)
    X["grad_checkpoint"] = df["grad_checkpoint"].astype(float)
    X = pd.concat([X, pd.get_dummies(df[CAT].astype(str), dtype=float)], axis=1)
    return X


def oom_call(pred_gib, df, mult):
    return pred_gib * mult + df["baseline_gib"].values > df["gpu_total_gib"].values


def operating_point(pred_gib, df, target):
    y = df["is_oom"].values
    for m in np.arange(0.5, 3.0, 0.005):
        p = oom_call(pred_gib, df, m)
        rec = (p & y).sum() / max(y.sum(), 1)
        if rec >= target:
            fa = (p & ~y).sum() / max((~y).sum(), 1)
            return round(float(m), 3), round(float(rec), 4), round(float(fa), 4)
    return None


def main() -> None:
    df = load(sys.argv[1:] or [str(ROOT / "data" / "train_s*.jsonl")]).reset_index(drop=True)
    X = features(df)
    ok_mask = ~df["is_oom"].values
    y_log = np.log(df["peak_reserved_gib"] / df["formula_gib"])  # residual target

    oof = {"formula": df["formula_gib"].values.copy(),
           "linear": np.zeros(len(df)), "gbt": np.zeros(len(df))}
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in kf.split(X):
        tr_ok = tr[ok_mask[tr]]
        # baseline: linear regression in log space on the log features
        lin = LinearRegression().fit(X.iloc[tr_ok], np.log(df["peak_reserved_gib"].iloc[tr_ok]))
        oof["linear"][te] = np.exp(lin.predict(X.iloc[te]))
        # proposed: GBT on log(measured / formula)
        gbt = XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.03,
                           subsample=0.8, colsample_bytree=0.8, random_state=0)
        gbt.fit(X.iloc[tr_ok], y_log.iloc[tr_ok])
        oof["gbt"][te] = df["formula_gib"].values[te] * np.exp(gbt.predict(X.iloc[te]))

    big = ok_mask & (df["peak_reserved_gib"].values >= 4)
    meas = df["peak_reserved_gib"].values
    res = {"note": "PRELIMINARY 5-fold random CV on the training sweep", "n": int(len(df))}
    for name, pred in oof.items():
        mae = float(np.abs(pred[big] - meas[big]).mean())
        mape = float((np.abs(pred[big] - meas[big]) / meas[big]).mean())
        res[name] = {
            "mae_gib_over_4gib": round(mae, 3),
            "mape_over_4gib": round(mape, 4),
            "op_recall_95": operating_point(pred, df, 0.95),
            "op_recall_99": operating_point(pred, df, 0.99),
        }
        per_arch = {}
        for a in ["cnn", "mlp", "transformer"]:
            m = big & (df["arch"].values == a)
            per_arch[a] = round(float(np.abs(pred[m] - meas[m]).mean()), 3)
        res[name]["mae_by_arch"] = per_arch

    out = ROOT / "results" / "quick_preview.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
