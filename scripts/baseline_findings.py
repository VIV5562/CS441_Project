"""How wrong is the analytic formula on real measurements?

This is the motivation section of the project in numbers: if the formula
people already use were accurate, there would be nothing for ML to do.

    python scripts/baseline_findings.py "data/train_s*.jsonl"

Prints a summary and writes results/baseline_findings.json (consumed by the
findings page and, later, the report).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from oomnet.data import load  # noqa: E402


def q(s: pd.Series, p: float) -> float:
    return float(s.quantile(p)) if len(s) else float("nan")


def ratio_table(ok: pd.DataFrame, by) -> list:
    out = []
    for key, g in ok.groupby(by, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        out.append({
            **{b: (bool(k) if isinstance(k, (bool, np.bool_)) else k) for b, k in zip(by, key)},
            "n": int(len(g)),
            "median": round(float(g["ratio"].median()), 3),
            "p10": round(q(g["ratio"], .10), 3),
            "p90": round(q(g["ratio"], .90), 3),
        })
    return out


def decide(df: pd.DataFrame, mult: float) -> pd.Series:
    """Formula-based OOM call: predicted footprint (scaled) + resident baseline > card."""
    return df["formula_gib"] * mult + df["baseline_gib"] > df["gpu_total_gib"]


def confusion(df: pd.DataFrame, pred: pd.Series) -> dict:
    y = df["is_oom"]
    tp = int((pred & y).sum()); fn = int((~pred & y).sum())
    fp = int((pred & ~y).sum()); tn = int((~pred & ~y).sum())
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "oom_recall": tp / max(tp + fn, 1),
        "false_alarm_rate": fp / max(fp + tn, 1),
        "accuracy": (tp + tn) / max(len(df), 1),
    }


def main() -> None:
    patterns = sys.argv[1:] or [str(ROOT / "data" / "train_s*.jsonl")]
    df = load(patterns)
    ok = df[~df["is_oom"]].copy()
    ok["ratio"] = ok["peak_reserved_gib"] / ok["formula_gib"]
    ok["abs_err_gib"] = (ok["peak_reserved_gib"] - ok["formula_gib"]).abs()
    ok["signed_err_gib"] = ok["peak_reserved_gib"] - ok["formula_gib"]

    res: dict = {}

    # ---- overview ---------------------------------------------------------
    res["overview"] = {
        "n": int(len(df)),
        "n_ok": int((~df["is_oom"]).sum()),
        "n_oom": int(df["is_oom"].sum()),
        "gpu": str(df["gpu_name"].dropna().iloc[0]),
        "capacity_gib": round(float(df["gpu_total_gib"].median()), 2),
        "baseline_gib": round(float(df["baseline_gib"].median()), 3),
        "per_arch": [
            {"arch": a, "n": int(len(g)), "n_oom": int(g["is_oom"].sum()),
             "oom_pct": round(100 * g["is_oom"].mean(), 1)}
            for a, g in df.groupby("arch")
        ],
    }

    # ---- regression view: measured / formula ------------------------------
    res["ratio_overall"] = {
        "n": int(len(ok)),
        "median": round(float(ok["ratio"].median()), 3),
        "p10": round(q(ok["ratio"], .10), 3),
        "p90": round(q(ok["ratio"], .90), 3),
        "share_underestimated": round(float((ok["ratio"] > 1).mean()), 3),
    }
    res["ratio_by_arch"] = ratio_table(ok, ["arch"])
    res["ratio_by_arch_precision"] = ratio_table(ok, ["arch", "precision"])
    res["ratio_by_optimizer"] = ratio_table(ok, ["optimizer"])
    res["ratio_by_arch_ckpt"] = ratio_table(ok[ok["arch"] != "mlp"], ["arch", "grad_checkpoint"])

    # Absolute error is what matters for a fit / no-fit call on a 40 GiB card;
    # the ratio blows up on tiny jobs where a few hundred MB of fixed overhead
    # dominates but nobody cares.
    big = ok[ok["peak_reserved_gib"] >= 4]
    global_k = float(ok["ratio"].median())
    res["abs_error"] = {
        "mae_gib_all": round(float(ok["abs_err_gib"].mean()), 3),
        "mae_gib_over_4gib": round(float(big["abs_err_gib"].mean()), 3),
        "mape_over_4gib": round(float((big["abs_err_gib"] / big["peak_reserved_gib"]).mean()), 3),
        "global_correction_factor": round(global_k, 3),
        "mae_gib_over_4gib_after_global_correction": round(
            float((big["peak_reserved_gib"] - big["formula_gib"] * global_k).abs().mean()), 3),
        "mae_by_arch_over_4gib": [
            {"arch": a, "n": int(len(g)), "mae_gib": round(float(g["abs_err_gib"].mean()), 3),
             "mean_signed_gib": round(float(g["signed_err_gib"].mean()), 3)}
            for a, g in big.groupby("arch")
        ],
    }

    # ---- the application view: fit / no-fit -------------------------------
    raw = confusion(df, decide(df, 1.0))
    res["oom_decision_raw_formula"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in raw.items()}
    missed = df[decide(df, 1.0).eq(False) & df["is_oom"]]
    res["missed_oom_by_arch"] = [
        {"arch": a, "missed": int(len(g)),
         "of_oom": int(df[(df["arch"] == a) & df["is_oom"]].shape[0])}
        for a, g in missed.groupby("arch")
    ]

    # Safety margin sweep: how big a multiplier would the formula need, and
    # how many runnable jobs would that wrongly block?
    curve = []
    for m in np.round(np.arange(0.5, 3.01, 0.02), 2):
        c = confusion(df, decide(df, float(m)))
        curve.append({"mult": float(m), "oom_recall": round(c["oom_recall"], 4),
                      "false_alarm_rate": round(c["false_alarm_rate"], 4)})
    res["margin_curve"] = curve
    for target in (0.90, 0.95, 0.99):
        hit = next((p for p in curve if p["oom_recall"] >= target), None)
        res[f"margin_for_recall_{int(target * 100)}"] = hit

    # Per-arch scatter points (measured vs formula) for the page
    pts = ok.sample(min(len(ok), 900), random_state=0)
    res["scatter"] = [
        {"arch": r.arch, "formula": round(r.formula_gib, 3), "measured": round(r.peak_reserved_gib, 3)}
        for r in pts.itertuples()
    ]

    out = ROOT / "results" / "baseline_findings.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")

    # ---- console summary --------------------------------------------------
    o = res["overview"]
    print(f"{o['n']} configs ({o['n_ok']} ok / {o['n_oom']} OOM) on {o['gpu']}, {o['capacity_gib']} GiB")
    r = res["ratio_overall"]
    print(f"\nmeasured/formula: median {r['median']}  p10 {r['p10']}  p90 {r['p90']}  "
          f"underestimated in {r['share_underestimated']:.0%} of runs")
    for t in res["ratio_by_arch"]:
        print(f"  {t['arch']:<12} n={t['n']:4d}  median {t['median']:.2f}  [{t['p10']:.2f}, {t['p90']:.2f}]")
    a = res["abs_error"]
    print(f"\nabs error on runs >= 4 GiB: MAE {a['mae_gib_over_4gib']} GiB, MAPE {a['mape_over_4gib']:.1%}")
    print(f"  after one global x{a['global_correction_factor']} correction: MAE {a['mae_gib_over_4gib_after_global_correction']} GiB")
    for t in a["mae_by_arch_over_4gib"]:
        print(f"  {t['arch']:<12} n={t['n']:4d}  MAE {t['mae_gib']:.2f} GiB  mean signed {t['mean_signed_gib']:+.2f}")
    d = res["oom_decision_raw_formula"]
    print(f"\nformula as an OOM detector: catches {d['oom_recall']:.1%} of OOMs "
          f"({d['fn']} of {d['tp'] + d['fn']} missed), false alarms {d['false_alarm_rate']:.1%}")
    for t in res["missed_oom_by_arch"]:
        print(f"  missed {t['arch']:<12} {t['missed']:4d} / {t['of_oom']}")
    for target in (90, 95, 99):
        h = res[f"margin_for_recall_{target}"]
        if h:
            print(f"  to catch {target}% of OOMs: multiply by {h['mult']:.2f} -> blocks "
                  f"{h['false_alarm_rate']:.1%} of jobs that would have run")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
