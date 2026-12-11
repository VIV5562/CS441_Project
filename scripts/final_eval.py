"""Final evaluation: train on the sweep, score on the hand-designed test set.

    python scripts/final_eval.py                       # test = data/test_raw.jsonl
    python scripts/final_eval.py --pseudo-test         # no test file yet: hold out seed 104 instead

Everything that needs tuning (GBT hyperparameters, safety factors, classifier
thresholds) is chosen on the training sweep with grouped cross-validation and then
applied unchanged to the test set. Groups are architecture family x parameter-count
quintile, so a validation fold holds out whole regions of model size instead of
near-duplicates of training configs.

Writes results/final/{summary.json, *.csv, *.png} and prints the headline tables.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from oomnet import features as F  # noqa: E402
from oomnet.data import load  # noqa: E402

OUT = ROOT / "results" / "final"
TARGETS = (95, 99)           # OOM catch rates a safety factor / threshold is tuned to on train
BIG_GIB = 4.0                # error metrics are also reported on runs that peaked at >= 4 GiB
REL = 0.10                   # a prediction is "right" if within 10% of the measured peak (TA's rule)
SEED = 0
SLICES = ["extrapolation", "unseen_arch", "real", "boundary"]

# name -> (learner, feature set, target).  target "residual" = log(measured / formula)
MODELS = {
    "linear":           ("linear", "full", "direct"),
    "mlp":              ("mlp", "full", "residual"),
    "gbt":              ("gbt", "full", "residual"),        # proposed
    "gbt_direct":       ("gbt", "full", "direct"),          # ablation: predict memory directly
    "gbt_config_only":  ("gbt", "config", "residual"),      # ablation: no formula parts as features
    "gbt_formula_only": ("gbt", "formula", "residual"),     # ablation: only formula parts
}
MAIN = ["formula", "formula_cal", "linear", "mlp", "gbt"]
ABLATIONS = ["gbt", "gbt_direct", "gbt_config_only", "gbt_formula_only"]
LABEL = {
    "formula": "Analytic formula", "formula_cal": "Formula x calibrated factor",
    "linear": "Linear regression (log)", "mlp": "MLP on residual", "gbt": "GBT on residual (ours)",
    "gbt_direct": "GBT, direct target", "gbt_config_only": "GBT, config features only",
    "gbt_formula_only": "GBT, formula parts only",
}


# --------------------------------------------------------------------------- data
def groups(df: pd.DataFrame) -> np.ndarray:
    fam = df["arch"].map(F.FAMILY).astype(str)
    q = pd.qcut(np.log(df["n_params"]), 5, labels=False, duplicates="drop").astype(str)
    return (fam + "_" + q).values


def load_data(pseudo: bool):
    train = load(str(ROOT / "data" / "train_s*.jsonl"))
    if pseudo:
        test = train[train["seed"] == 104].copy()
        test["slice"] = "pseudo"
        train = train[train["seed"] != 104].copy()
    else:
        # the test set may have been measured whole, in parts, or both; configs
        # measured twice are kept once (load drops duplicate config hashes)
        test = load([str(ROOT / "data" / "test_raw.jsonl"), str(ROOT / "data" / "test_part_*.jsonl")])
    return train.reset_index(drop=True), test.reset_index(drop=True)


# --------------------------------------------------------------------------- learners
def make_learner(kind: str, params: dict | None = None):
    if kind == "linear":
        return LinearRegression()
    if kind == "mlp":
        return make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(128, 64), alpha=1e-3, learning_rate_init=1e-3, max_iter=2000,
            early_stopping=True, validation_fraction=0.15, random_state=SEED))
    p = dict(n_estimators=600, max_depth=6, learning_rate=0.03, subsample=0.8,
             colsample_bytree=0.8, min_child_weight=1, random_state=SEED, n_jobs=4)
    p.update(params or {})
    return XGBRegressor(**p)


def target(df, mode):
    y = np.log(df["peak_reserved_gib"].values)
    return y - np.log(df["formula_gib"].values) if mode == "residual" else y


def to_gib(df, pred, mode):
    return np.exp(pred + (np.log(df["formula_gib"].values) if mode == "residual" else 0.0))


def fit_predict(name, train_ok, test_df, gbt_params):
    kind, fset, mode = MODELS[name]
    Xtr = F.build(train_ok, fset)
    Xte = F.build(test_df, fset).reindex(columns=Xtr.columns, fill_value=0.0)
    m = make_learner(kind, gbt_params if kind == "gbt" else None)
    m.fit(Xtr, target(train_ok, mode))
    return to_gib(test_df, m.predict(Xte), mode)


def grouped_oof(name, train, gbt_params, n_splits=5):
    """Out-of-fold predictions in GiB for every training row (OOM rows too)."""
    pred = np.zeros(len(train))
    g = groups(train)
    ok = ~train["is_oom"].values
    for tr, va in GroupKFold(n_splits).split(train, groups=g):
        tr_ok = train.iloc[tr][ok[tr]]
        pred[va] = fit_predict(name, tr_ok, train.iloc[va], gbt_params)
    return pred


def tune_gbt(train):
    """Small grid, scored by grouped-CV mean absolute error on runs that fit."""
    ok = ~train["is_oom"].values
    best, best_mae = None, np.inf
    rows = []
    for depth in (4, 6, 8):
        for n in (300, 600, 1200):
            params = dict(max_depth=depth, n_estimators=n, learning_rate=0.03 if n <= 600 else 0.02)
            pred = grouped_oof("gbt", train, params)
            mae = float(np.abs(pred[ok] - train["peak_reserved_gib"].values[ok]).mean())
            rows.append({"max_depth": depth, "n_estimators": n, "grouped_cv_mae_gib": round(mae, 4)})
            if mae < best_mae:
                best, best_mae = params, mae
    return best, pd.DataFrame(rows)


# --------------------------------------------------------------------------- metrics
def reg_metrics(meas, pred):
    rel = np.abs(meas - pred) / meas
    under = (meas - pred) / meas
    return {
        "n": int(len(meas)),
        "mae_gib": float(np.abs(meas - pred).mean()) if len(meas) else np.nan,
        "mape_pct": float(100 * rel.mean()) if len(meas) else np.nan,
        "within5_pct": float(100 * (rel <= 0.05).mean()) if len(meas) else np.nan,
        "within10_pct": float(100 * (rel <= REL).mean()) if len(meas) else np.nan,
        "under10_pct": float(100 * (under >= REL).mean()) if len(meas) else np.nan,
    }


def says_oom(df, pred_gib, mult):
    return pred_gib * mult + df["baseline_gib"].values > df["gpu_total_gib"].values


def oom_rates(df, flag):
    y = df["is_oom"].values
    return {
        "n_oom": int(y.sum()),
        "catch_pct": float(100 * (flag & y).sum() / max(y.sum(), 1)),
        "false_alarm_pct": float(100 * (flag & ~y).sum() / max((~y).sum(), 1)),
    }


def pick_mult(df, pred_gib, target_pct):
    y = df["is_oom"].values
    for m in np.arange(0.5, 3.0001, 0.005):
        if (says_oom(df, pred_gib, m) & y).sum() / max(y.sum(), 1) * 100 >= target_pct:
            return float(round(m, 3))
    return 3.0


def bootstrap_diff(err_a, err_b, B=5000, seed=SEED):
    """Paired bootstrap of mean(err_a) - mean(err_b); returns (diff, lo, hi, p two-sided)."""
    rng = np.random.default_rng(seed)
    n = len(err_a)
    idx = rng.integers(0, n, size=(B, n))
    d = err_a[idx].mean(1) - err_b[idx].mean(1)
    obs = float(err_a.mean() - err_b.mean())
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return obs, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(min(p, 1.0))


def bootstrap_ci(x, B=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# --------------------------------------------------------------------------- figures
def figures(test, preds, curve_rows, lc, oom_tab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = ~test["is_oom"].values
    slices = [s for s in SLICES if s in set(test["slice"])] or sorted(set(test["slice"]))
    colors = {"formula": "#9aa0a6", "formula_cal": "#c9b18a", "linear": "#6f9fd8", "mlp": "#b48ad6", "gbt": "#2a9d8f"}

    # 1. within-10% by slice
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.16
    for i, name in enumerate(MAIN):
        vals = []
        for s in slices + ["all"]:
            sel = ok & ((test["slice"].values == s) if s != "all" else True)
            vals.append(reg_metrics(test["peak_reserved_gib"].values[sel], preds[name][sel])["within10_pct"])
        ax.bar(np.arange(len(vals)) + (i - 2) * w, vals, w, label=LABEL[name], color=colors[name])
    ax.set_xticks(range(len(slices) + 1), [s.replace("_", " ") for s in slices] + ["all"])
    ax.set_ylabel("% of runs within 10%")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_within10_by_slice.png", dpi=180)
    plt.close(fig)

    # 2. measured vs predicted, formula and GBT
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    meas = test["peak_reserved_gib"].values[ok]
    lo, hi = max(0.01, meas.min() / 2), meas.max() * 2
    for ax, name in zip(axes, ["formula", "gbt"]):
        for s in slices:
            sel = test["slice"].values[ok] == s
            ax.scatter(preds[name][ok][sel], meas[sel], s=12, alpha=0.7, label=s.replace("_", " "))
        ax.plot([lo, hi], [lo, hi], ls="--", c="grey", lw=1)
        ax.fill_between([lo, hi], [lo / 1.1, hi / 1.1], [lo * 1.1, hi * 1.1], color="grey", alpha=0.12, lw=0)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_title(LABEL[name], fontsize=10)
        ax.set_xlabel("predicted peak (GiB)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("measured peak (GiB)")
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_scatter_test.png", dpi=180)
    plt.close(fig)

    # 3. learning curve
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    g = lc.groupby("n_train")
    ax.errorbar(g.size().index, g["within10_pct"].mean(), yerr=g["within10_pct"].std(), marker="o", c=colors["gbt"])
    ax.set_xscale("log")
    ax.set_xlabel("training configs")
    ax.set_ylabel("test runs within 10% (%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_learning_curve.png", dpi=180)
    plt.close(fig)

    # 4. OOM trade-off on the test set
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for name in ["formula", "gbt"]:
        c = pd.DataFrame([r for r in curve_rows if r["model"] == name])
        ax.plot(c["false_alarm_pct"], c["catch_pct"], c=colors[name], label=LABEL[name])
        for t in TARGETS:
            r = oom_tab[(oom_tab["model"] == name) & (oom_tab["target"] == t)].iloc[0]
            ax.scatter(r["false_alarm_pct"], r["catch_pct"], c=colors[name], s=30, zorder=3)
    for t in TARGETS:
        r = oom_tab[(oom_tab["model"] == "gbt_classifier") & (oom_tab["target"] == t)]
        if len(r):
            ax.scatter(r.iloc[0]["false_alarm_pct"], r.iloc[0]["catch_pct"], marker="s", c="#e76f51", s=30, zorder=3,
                       label="GBT classifier" if t == TARGETS[0] else None)
    ax.set_xlabel("runnable jobs flagged as OOM (%)")
    ax.set_ylabel("OOMs caught (%)")
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_oom_tradeoff_test.png", dpi=180)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pseudo-test", action="store_true")
    ap.add_argument("--quick", action="store_true", help="skip tuning and the learning curve")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    train, test = load_data(args.pseudo_test)
    tr_ok = train[~train["is_oom"]].reset_index(drop=True)
    print(f"train: {len(train)} configs ({len(tr_ok)} fit)   test: {len(test)} configs "
          f"({(~test['is_oom']).sum()} fit, {test['is_oom'].sum()} OOM)")
    print("test slices:", test["slice"].value_counts().to_dict())

    # ---- tune the GBT on grouped CV
    if args.quick:
        gbt_params, tune_tab = dict(max_depth=6, n_estimators=600, learning_rate=0.03), pd.DataFrame()
    else:
        gbt_params, tune_tab = tune_gbt(train)
        tune_tab.to_csv(OUT / "gbt_tuning.csv", index=False)
    print("GBT params:", gbt_params)

    # ---- grouped-CV predictions on train (for validation numbers and for choosing margins)
    k = float(np.median(tr_ok["peak_reserved_gib"] / tr_ok["formula_gib"]))
    oof = {"formula": train["formula_gib"].values, "formula_cal": train["formula_gib"].values * k}
    for name in MODELS:
        oof[name] = grouped_oof(name, train, gbt_params)

    # ---- fit on all training rows, predict the test set
    preds = {"formula": test["formula_gib"].values, "formula_cal": test["formula_gib"].values * k}
    for name in MODELS:
        preds[name] = fit_predict(name, tr_ok, test, gbt_params)

    # ---- regression metrics: grouped CV on train, and test by slice
    ok_tr = ~train["is_oom"].values
    ok_te = ~test["is_oom"].values
    rows = []
    for name in ["formula", "formula_cal", *MODELS]:
        r = reg_metrics(train["peak_reserved_gib"].values[ok_tr], oof[name][ok_tr])
        rows.append({"model": name, "split": "train_grouped_cv", "slice": "all", **r})
        for s in sorted(set(test["slice"])) + ["all"]:
            sel = ok_te & ((test["slice"].values == s) if s != "all" else True)
            for subset, mask in (("all_runs", sel), ("runs_ge_4gib", sel & (test["peak_reserved_gib"].fillna(0).values >= BIG_GIB))):
                r = reg_metrics(test["peak_reserved_gib"].values[mask], preds[name][mask])
                rows.append({"model": name, "split": "test", "slice": s, "subset": subset, **r})
    reg_tab = pd.DataFrame(rows)
    reg_tab.to_csv(OUT / "regression_metrics.csv", index=False)

    # ---- OOM decision: margin chosen on train OOF, applied to test; plus a direct classifier
    oom_rows, curve_rows = [], []
    for name in ["formula", "formula_cal", "linear", "mlp", "gbt"]:
        raw = oom_rates(test, says_oom(test, preds[name], 1.0))
        oom_rows.append({"model": name, "target": "none", "mult": 1.0, **raw})
        for t in TARGETS:
            m = pick_mult(train, oof[name], t)
            oom_rows.append({"model": name, "target": t, "mult": m, **oom_rates(test, says_oom(test, preds[name], m))})
        for m in np.arange(0.6, 2.5, 0.01):
            curve_rows.append({"model": name, "mult": float(m), **oom_rates(test, says_oom(test, preds[name], m))})

    def clf_X(df):
        X = F.build(df, "full")
        X["log_formula_over_cap"] = np.log((df["formula_gib"] + df["baseline_gib"]) / df["gpu_total_gib"])
        return X
    Xtr_c = clf_X(train)
    y_tr = train["is_oom"].values.astype(int)
    prob_oof = np.zeros(len(train))
    for tr, va in GroupKFold(5).split(train, groups=groups(train)):
        c = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          random_state=SEED, n_jobs=4, eval_metric="logloss")
        c.fit(Xtr_c.iloc[tr], y_tr[tr])
        prob_oof[va] = c.predict_proba(Xtr_c.iloc[va])[:, 1]
    clf = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        random_state=SEED, n_jobs=4, eval_metric="logloss")
    clf.fit(Xtr_c, y_tr)
    prob_te = clf.predict_proba(clf_X(test).reindex(columns=Xtr_c.columns, fill_value=0.0))[:, 1]
    for t in TARGETS:
        thr = 1.0
        for th in np.sort(prob_oof[y_tr == 1])[::-1]:
            if ((prob_oof >= th) & (y_tr == 1)).sum() / max(y_tr.sum(), 1) * 100 >= t:
                thr = float(th)
                break
        oom_rows.append({"model": "gbt_classifier", "target": t, "mult": None, "threshold": round(thr, 4),
                         **oom_rates(test, prob_te >= thr)})
    oom_tab = pd.DataFrame(oom_rows)
    oom_tab.to_csv(OUT / "oom_decision.csv", index=False)

    # ---- significance on the test set (runs that fit): GBT vs each other model
    sig_rows = []
    meas = test["peak_reserved_gib"].values[ok_te]
    err = {n: np.abs(meas - preds[n][ok_te]) for n in preds}
    miss = {n: (np.abs(meas - preds[n][ok_te]) / meas > REL).astype(float) for n in preds}
    for other in [n for n in preds if n != "gbt"]:
        d_mae = bootstrap_diff(err[other], err["gbt"])
        d_acc = bootstrap_diff(miss[other], miss["gbt"])
        try:
            w_p = float(stats.wilcoxon(err[other], err["gbt"]).pvalue)
        except ValueError:
            w_p = float("nan")
        sig_rows.append({
            "vs": other,
            "mae_gap_gib": round(d_mae[0], 3), "mae_gap_ci": [round(d_mae[1], 3), round(d_mae[2], 3)], "mae_gap_p": round(d_mae[3], 4),
            "miss10_gap_pct": round(100 * d_acc[0], 1), "miss10_gap_ci": [round(100 * d_acc[1], 1), round(100 * d_acc[2], 1)],
            "miss10_gap_p": round(d_acc[3], 4), "wilcoxon_p": w_p,
        })
    sig_tab = pd.DataFrame(sig_rows)
    sig_tab.to_csv(OUT / "significance_vs_gbt.csv", index=False)
    ci = {n: {"mae_ci": bootstrap_ci(err[n]), "within10_ci": [100 - x * 100 for x in bootstrap_ci(miss[n])[::-1]]} for n in MAIN}

    # ---- learning curve: GBT trained on subsets, scored on the test set
    lc_rows = []
    if not args.quick:
        rng = np.random.default_rng(SEED)
        sizes = [n for n in (100, 200, 400, 800) if n < len(tr_ok)] + [len(tr_ok)]
        for n in sizes:
            for rep in range(3 if n < len(tr_ok) else 1):
                sub = tr_ok.iloc[rng.choice(len(tr_ok), n, replace=False)]
                p = fit_predict("gbt", sub, test, gbt_params)
                lc_rows.append({"n_train": n, "rep": rep, **reg_metrics(meas, p[ok_te])})
    lc = pd.DataFrame(lc_rows)
    if len(lc):
        lc.to_csv(OUT / "learning_curve.csv", index=False)

    # ---- per-config predictions for the report / error analysis
    pd.DataFrame({
        "slice": test["slice"], "arch": test["arch"], "model_name": test["model_name"], "precision": test["precision"],
        "optimizer": test["optimizer"], "batch_size": test["batch_size"], "is_oom": test["is_oom"],
        "measured_gib": test["peak_reserved_gib"], **{f"pred_{n}": preds[n] for n in preds},
    }).to_csv(OUT / "test_predictions.csv", index=False)

    if len(lc):
        figures(test, preds, curve_rows, lc, oom_tab)

    # ---- save the final GBT and its train-chosen safety factors for the demo CLI
    model_dir = OUT / "model"
    model_dir.mkdir(exist_ok=True)
    Xfull = F.build(tr_ok, "full")
    final = make_learner("gbt", gbt_params)
    final.fit(Xfull, target(tr_ok, "residual"))
    final.save_model(str(model_dir / "gbt.json"))
    (model_dir / "meta.json").write_text(json.dumps({
        "columns": list(Xfull.columns),
        "target": "log(measured_reserved_gib / formula_gib)",
        "safety_factor": {str(t): pick_mult(train, oof["gbt"], t) for t in TARGETS},
        "trained_on": int(len(tr_ok)),
    }, indent=1), encoding="utf-8")

    summary = {
        "n_train": int(len(train)), "n_train_ok": int(len(tr_ok)), "n_test": int(len(test)),
        "n_test_ok": int(ok_te.sum()), "test_slices": test["slice"].value_counts().to_dict(),
        "gbt_params": gbt_params, "formula_calibration_factor": round(k, 4), "bootstrap_ci_test": ci,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")

    # ---- console
    pd.set_option("display.width", 200)
    t = reg_tab[(reg_tab["split"] == "test") & (reg_tab["subset"] == "all_runs")]
    print("\n=== TEST: % of runs within 10% of measured peak, by slice ===")
    print(t.pivot(index="model", columns="slice", values="within10_pct").reindex(MAIN + ABLATIONS[1:]).round(1).to_string())
    print("\n=== TEST: mean absolute error (GiB), by slice ===")
    print(t.pivot(index="model", columns="slice", values="mae_gib").reindex(MAIN + ABLATIONS[1:]).round(2).to_string())
    print("\n=== TEST: % underestimated by >= 10% ===")
    print(t.pivot(index="model", columns="slice", values="under10_pct").reindex(MAIN + ABLATIONS[1:]).round(1).to_string())
    v = reg_tab[reg_tab["split"] == "train_grouped_cv"].set_index("model")[["mae_gib", "within10_pct"]].round(2)
    print("\n=== TRAIN grouped CV (for reference) ===")
    print(v.to_string())
    print("\n=== TEST: OOM decision (margin / threshold picked on train) ===")
    print(oom_tab[["model", "target", "mult", "catch_pct", "false_alarm_pct", "n_oom"]].round(2).to_string(index=False))
    print("\n=== TEST: GBT vs others (positive gap = GBT better) ===")
    print(sig_tab[["vs", "mae_gap_gib", "mae_gap_ci", "mae_gap_p", "miss10_gap_pct", "miss10_gap_ci", "miss10_gap_p", "wilcoxon_p"]].to_string(index=False))
    if len(lc):
        print("\n=== learning curve (test within-10%) ===")
        print(lc.groupby("n_train")[["within10_pct", "mae_gib"]].mean().round(2).to_string())
    print(f"\nwrote results to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
