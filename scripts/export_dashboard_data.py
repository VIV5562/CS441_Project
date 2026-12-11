"""Write the two data files behind the findings page.

    python scripts/export_dashboard_data.py

results/dashboard/measurements.json  -- every measured config (training sweep + pilot)
results/dashboard/cv_preview.json    -- the preliminary model comparison from quick_preview.py

Both are {rows, meta}; meta carries the code that produced them so a reader can
check how each number was made.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from oomnet.data import load  # noqa: E402

OUT = ROOT / "results" / "dashboard"


def code(label: str, path: Path) -> dict:
    return {"label": label, "value": path.read_text(encoding="utf-8"), "type": "code", "lang": "python"}


def export_measurements() -> int:
    train = load(str(ROOT / "data" / "train_s*.jsonl")).assign(split="train")
    pilot = load(str(ROOT / "data" / "pilot.jsonl")).assign(split="pilot")
    df = pd.concat([train, pilot], ignore_index=True)
    rows = []
    for r in df.itertuples():
        rows.append({
            "config_hash": r.config_hash,
            "split": r.split,
            "seed": int(r.seed),
            "arch": r.arch,
            "precision": r.precision,
            "optimizer": r.optimizer,
            "batch_size": int(r.batch_size),
            "grad_checkpoint": bool(r.grad_checkpoint),
            "n_params": int(r.n_params),
            "formula_gib": round(float(r.formula_gib), 4),
            "measured_gib": None if r.is_oom else round(float(r.peak_reserved_gib), 4),
            "is_oom": bool(r.is_oom),
            "capacity_gib": round(float(r.gpu_total_gib), 3),
            "baseline_gib": round(float(r.baseline_gib), 3),
        })
    meta = [
        code("export_dashboard_data.py", Path(__file__)),
        code("oomnet/data.py", ROOT / "oomnet" / "data.py"),
        code("oomnet/formula.py", ROOT / "oomnet" / "formula.py"),
        {"label": "Input", "value": (
            "data/train_s100.jsonl ... train_s104.jsonl (training sweep, seeds 100-104) and "
            "data/pilot.jsonl (seed 999). Measured 2026-11-21/22 on NCSA Delta, "
            "NVIDIA A100-SXM4-40GB. Configs drawn by more than one seed are kept once.")},
    ]
    (OUT / "measurements.json").write_text(json.dumps({"rows": rows, "meta": meta}), encoding="utf-8")
    return len(rows)


def export_cv_preview() -> int:
    q = json.loads((ROOT / "results" / "quick_preview.json").read_text(encoding="utf-8"))
    labels = {"formula": "解析公式", "linear": "线性回归（对数空间）", "gbt": "GBT 预测公式残差"}
    rows = []
    for name in ["formula", "linear", "gbt"]:
        r = q[name]
        m95, rec95, fa95 = r["op_recall_95"]
        m99, rec99, fa99 = r["op_recall_99"]
        rows.append({
            "model": name,
            "label": labels[name],
            "mae_gib": r["mae_gib_over_4gib"],
            "mape_pct": round(100 * r["mape_over_4gib"], 2),
            "mult_95": m95,
            "rec_95_pct": round(100 * rec95, 2),
            "fa_95_pct": round(100 * fa95, 2),
            "mult_99": m99,
            "rec_99_pct": round(100 * rec99, 2),
            "fa_99_pct": round(100 * fa99, 2),
            "mae_cnn_gib": r["mae_by_arch"]["cnn"],
            "mae_mlp_gib": r["mae_by_arch"]["mlp"],
            "mae_transformer_gib": r["mae_by_arch"]["transformer"],
        })
    meta = [
        code("quick_preview.py", ROOT / "scripts" / "quick_preview.py"),
        code("export_dashboard_data.py", Path(__file__)),
        {"label": "Note", "value": (
            "Preliminary: 5-fold random cross-validation on the 1822 training configs. "
            "MAE and MAPE are over successful runs that used at least 4 GiB. fa_95 / fa_99 are "
            "the share of runnable configs wrongly flagged as OOM once each model's safety "
            "multiplier is set to catch 95% / 99% of real OOMs. Not the final evaluation, "
            "which uses hand-designed test slices.")},
        {"label": "Input", "value": "data/train_s100.jsonl ... train_s104.jsonl"},
    ]
    (OUT / "cv_preview.json").write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False), encoding="utf-8")
    return len(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("measurements rows:", export_measurements())
    print("cv_preview rows:", export_cv_preview())
