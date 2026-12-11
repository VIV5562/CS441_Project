"""Will it OOM?  Predict a training job's peak GPU memory before launching it.

    python scripts/will_it_oom.py --model gpt2-small --batch 16 --precision amp_bf16
    python scripts/will_it_oom.py --model resnet50 --precision fp32 --optimizer sgd_momentum --gpu-gib 24
    python scripts/will_it_oom.py --model vit-b16 --batch 128 --safety 95

Prints the formula's estimate, the model's prediction, a fit / no-fit call for the
card, and the largest batch size predicted to fit. Needs results/final/model/
(written by scripts/final_eval.py). Runs on CPU in about a second.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from oomnet import features as F  # noqa: E402
from oomnet.formula import estimate  # noqa: E402

GIB = 1024 ** 3
CUDA_CONTEXT_GIB = 0.49   # resident before any allocation, measured on every Delta A100 run

PRESETS = {
    "gpt2-small": dict(arch="transformer", d_model=768, n_layers=12, n_heads=12, ffn_mult=4,
                       vocab_size=50257, seq_len=1024, tie_embeddings=True),
    "bert-base": dict(arch="transformer", d_model=768, n_layers=12, n_heads=12, ffn_mult=4,
                      vocab_size=30522, seq_len=512),
    "resnet50": dict(arch="resnet", layers=[3, 4, 6, 3], base_channels=64, image_size=224, n_classes=1000),
    "vit-b16": dict(arch="vit", image_size=224, patch=16, d_model=768, n_layers=12, n_heads=12,
                    ffn_mult=4, n_classes=1000),
}


def row_for(cfg: dict) -> dict:
    e = estimate(cfg)
    return {
        "arch": cfg["arch"], "precision": cfg["precision"], "optimizer": cfg["optimizer"],
        "grad_checkpoint": cfg["grad_checkpoint"], "config": cfg,
        "n_params": e["n_params"], "param_gib": e["param_bytes"] / GIB, "grad_gib": e["grad_bytes"] / GIB,
        "optimizer_gib": e["optimizer_bytes"] / GIB, "activation_gib": e["activation_bytes"] / GIB,
        "formula_gib": e["formula_gib"],
    }


def predict(model, columns, cfgs):
    df = pd.DataFrame([row_for(c) for c in cfgs])
    X = F.build(df, "full").reindex(columns=columns, fill_value=0.0)
    return df["formula_gib"].values, df["formula_gib"].values * np.exp(model.predict(X))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=sorted(PRESETS), required=True)
    ap.add_argument("--batch", type=int, default=None, help="batch size to check (default: just search)")
    ap.add_argument("--precision", default="amp_bf16", choices=F.PRECISIONS)
    ap.add_argument("--optimizer", default="adamw", choices=F.OPTIMIZERS)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--gpu-gib", type=float, default=39.5, help="usable GPU memory (A100 40GB = 39.5)")
    ap.add_argument("--safety", default="99", choices=["95", "99"],
                    help="safety factor tuned to catch this %% of OOMs on the training sweep")
    args = ap.parse_args()

    mdir = ROOT / "results" / "final" / "model"
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    model = XGBRegressor()
    model.load_model(str(mdir / "gbt.json"))
    factor = float(meta["safety_factor"][args.safety])

    base = {**PRESETS[args.model], "precision": args.precision, "optimizer": args.optimizer,
            "grad_checkpoint": args.grad_checkpoint}
    budget = args.gpu_gib - CUDA_CONTEXT_GIB
    print(f"{args.model}, {args.precision}, {args.optimizer}"
          f"{', gradient checkpointing' if args.grad_checkpoint else ''}, on a {args.gpu_gib:g} GiB card")
    print(f"safety factor x{factor:.3f} (catches {args.safety}% of OOMs on our training data)\n")

    if args.batch:
        f, p = predict(model, meta["columns"], [{**base, "batch_size": args.batch}])
        verdict = "FITS" if p[0] * factor <= budget else "WILL OOM"
        print(f"batch {args.batch}:  formula {f[0]:.1f} GiB   predicted {p[0]:.1f} GiB   "
              f"with margin {p[0] * factor:.1f} GiB   ->  {verdict}\n")

    sizes = [1, 2, 4] + list(range(8, 4097, 8))     # the batch sizes people actually pick
    f, p = predict(model, meta["columns"], [{**base, "batch_size": b} for b in sizes])
    fits = [b for b, v in zip(sizes, p) if v * factor <= budget]
    if fits:
        b = max(fits)
        i = sizes.index(b)
        print(f"largest batch predicted to fit: {b}  (predicted {p[i]:.1f} GiB, with margin {p[i] * factor:.1f} GiB)")
        f_fits = [s for s, v in zip(sizes, f) if v + 0 <= budget]
        if f_fits:
            print(f"the plain formula would have allowed up to: {max(f_fits)}")
    else:
        print("even batch 1 is predicted not to fit on this card")


if __name__ == "__main__":
    main()
