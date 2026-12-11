"""Turn configs into a feature matrix that works for architectures never seen in training.

Training only contains MLPs, VGG-style CNNs and Transformer LMs. The test set adds
ViT, bottleneck ResNets and depthwise-separable CNNs. Rather than give each
architecture its own columns (which an unseen architecture would leave empty), every
config is described in the same terms:

    family        mlp / cnn / transformer   (ViT -> transformer, ResNet & DW-CNN -> cnn)
    depth         layers or blocks
    width         hidden size, d_model, or base channel count
    positions     sequence length, ViT patch tokens, image pixels, or 1 for an MLP
    out_dim       vocabulary size or number of classes
    ffn_mult, n_heads, batch_size, precision, optimizer, grad_checkpoint
    formula parts parameter / gradient / optimizer / activation GiB from formula.py

Three feature sets are compared in the ablation:
    config   the description above without the formula's parts
    formula  only the formula's parts (+ batch, precision, optimizer, checkpointing, family)
    full     both
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

FAMILY = {"mlp": "mlp", "cnn": "cnn", "transformer": "transformer",
          "vit": "transformer", "resnet": "cnn", "dwcnn": "cnn"}
FAMILIES = ["mlp", "cnn", "transformer"]
PRECISIONS = ["fp32", "amp_fp16", "amp_bf16", "bf16"]
OPTIMIZERS = ["sgd", "sgd_momentum", "adam", "adamw"]

GEOMETRY = ["depth", "width", "positions", "out_dim", "ffn_mult", "n_heads", "batch_size"]
FORMULA_PARTS = ["n_params", "param_gib", "grad_gib", "optimizer_gib", "activation_gib", "formula_gib"]


def geometry(cfg: Dict) -> Dict[str, float]:
    a = cfg["arch"]
    if a == "mlp":
        g = dict(depth=cfg["n_layers"], width=cfg["hidden"], positions=1, out_dim=cfg["n_classes"],
                 ffn_mult=0, n_heads=0)
    elif a == "cnn":
        g = dict(depth=2 * cfg["n_blocks"], width=cfg["base_channels"], positions=cfg["image_size"] ** 2,
                 out_dim=cfg["n_classes"], ffn_mult=0, n_heads=0)
    elif a == "transformer":
        g = dict(depth=cfg["n_layers"], width=cfg["d_model"], positions=cfg["seq_len"],
                 out_dim=cfg["vocab_size"], ffn_mult=cfg["ffn_mult"], n_heads=cfg["n_heads"])
    elif a == "vit":
        g = dict(depth=cfg["n_layers"], width=cfg["d_model"],
                 positions=(cfg["image_size"] // cfg["patch"]) ** 2 + 1,
                 out_dim=cfg["n_classes"], ffn_mult=cfg["ffn_mult"], n_heads=cfg["n_heads"])
    elif a == "resnet":
        g = dict(depth=3 * sum(cfg["layers"]), width=cfg["base_channels"], positions=cfg["image_size"] ** 2,
                 out_dim=cfg["n_classes"], ffn_mult=0, n_heads=0)
    elif a == "dwcnn":
        g = dict(depth=2 * cfg["n_stages"] * cfg["blocks_per_stage"], width=cfg["base_channels"],
                 positions=cfg["image_size"] ** 2, out_dim=cfg["n_classes"], ffn_mult=0, n_heads=0)
    else:
        raise ValueError(f"unknown arch {a!r}")
    g["batch_size"] = cfg["batch_size"]
    return g


def _categoricals(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    fam = df["arch"].map(FAMILY)
    for f in FAMILIES:
        out[f"family_{f}"] = (fam == f).astype(float)
    for p in PRECISIONS:
        out[f"precision_{p}"] = (df["precision"] == p).astype(float)
    for o in OPTIMIZERS:
        out[f"optimizer_{o}"] = (df["optimizer"] == o).astype(float)
    out["grad_checkpoint"] = df["grad_checkpoint"].astype(float)
    return out


def build(df: pd.DataFrame, feature_set: str = "full") -> pd.DataFrame:
    """Feature matrix with a fixed column order, identical for train and test."""
    geo = pd.DataFrame([geometry(c) for c in df["config"]], index=df.index).astype(float)
    parts = df[FORMULA_PARTS].astype(float)
    cols: List[pd.DataFrame] = []
    if feature_set in ("config", "full"):
        cols.append(np.log1p(geo))
    if feature_set == "formula":
        cols.append(np.log1p(geo[["batch_size"]]))
    if feature_set in ("formula", "full"):
        cols.append(np.log1p(parts))
    if feature_set == "config":
        cols.append(np.log1p(parts[["n_params"]]))   # a parameter count is part of any config description
    cols.append(_categoricals(df))
    X = pd.concat(cols, axis=1)
    return X.loc[:, ~X.columns.duplicated()]
