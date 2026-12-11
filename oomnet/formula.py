"""The analytic memory estimate: the non-ML reference we have to beat.

This is the back-of-the-envelope calculation people actually do before
launching a job -- parameters, gradients, optimizer states, plus a crude
activation term. It is pure arithmetic (no torch import) so it can also be used
as a feature generator during modelling.

`estimate` returns every component separately, not just the total, because the
components are exactly the features we want to hand to the ML model.
"""
from __future__ import annotations

import math
from typing import Any, Dict

# bytes per element of: stored parameters, gradients, activations
# (under AMP the master weights stay fp32 while activations are cast down)
DTYPE_BYTES = {
    "fp32":     {"param": 4, "grad": 4, "act": 4},
    "amp_fp16": {"param": 4, "grad": 4, "act": 2},
    "amp_bf16": {"param": 4, "grad": 4, "act": 2},
    "bf16":     {"param": 2, "grad": 2, "act": 2},
}

# extra per-parameter buffers the optimizer keeps, in units of parameter dtype
OPTIMIZER_STATES = {"sgd": 0, "sgd_momentum": 1, "adam": 2, "adamw": 2}

GIB = 1024 ** 3


# --------------------------------------------------------------------------- #
# layer-by-layer walks for the test-only architectures, shared by the parameter,
# activation and FLOP counts below so the three cannot disagree on the shapes
# --------------------------------------------------------------------------- #
def _resnet_blocks(cfg: Dict[str, Any]):
    """Yield (c_in, mid, out, hw_in, hw_out, has_down) for each bottleneck."""
    base, img = cfg["base_channels"], cfg["image_size"]
    side = img // 4                                       # 7x7 stride-2 stem, then 3x3 stride-2 maxpool
    c_in = base
    for i, n in enumerate(cfg["layers"]):
        mid = base * (2 ** i)
        out = mid * 4
        for j in range(n):
            stride = 2 if (j == 0 and i > 0) else 1
            side_out = side // stride
            yield c_in, mid, out, side * side, side_out * side_out, (stride != 1 or c_in != out)
            c_in, side = out, side_out


def _dw_blocks(cfg: Dict[str, Any]):
    """Yield (c_in, c_out, hw_out) for each depthwise-separable block."""
    base = cfg["base_channels"]
    side = cfg["image_size"] // 2                        # stride-2 stem
    c = base
    for i in range(cfg["n_stages"]):
        c_out = base * (2 ** (i + 1))
        for j in range(cfg["blocks_per_stage"]):
            if j == 0:
                side //= 2
            yield (c if j == 0 else c_out), c_out, side * side
        c = c_out


def _transformer_layer_params(d: int, f: int) -> int:
    return (
        2 * d                                              # ln1
        + 3 * d * d + 3 * d                                # qkv projection
        + d * d + d                                        # attention output projection
        + 2 * d                                            # ln2
        + d * f + f + f * d + d                            # ffn
    )


# --------------------------------------------------------------------------- #
# parameter counts
# --------------------------------------------------------------------------- #
def n_params(cfg: Dict[str, Any]) -> int:
    arch = cfg["arch"]
    if arch == "mlp":
        h, L = cfg["hidden"], cfg["n_layers"]
        n = cfg["input_dim"] * h + h                      # first layer
        n += (L - 1) * (h * h + h)                        # remaining hidden layers
        n += h * cfg["n_classes"] + cfg["n_classes"]      # head
        return n

    if arch == "cnn":
        n, c_in = 0, 3
        for i in range(cfg["n_blocks"]):
            c_out = cfg["base_channels"] * (2 ** i)
            n += c_in * c_out * 9 + 2 * c_out             # conv1 + bn1
            n += c_out * c_out * 9 + 2 * c_out            # conv2 + bn2
            c_in = c_out
        n += c_in * cfg["n_classes"] + cfg["n_classes"]   # head
        return n

    if arch == "transformer":
        d, L = cfg["d_model"], cfg["n_layers"]
        f = cfg["ffn_mult"] * d
        n = cfg["vocab_size"] * d + cfg["seq_len"] * d    # token + position embeddings
        n += L * _transformer_layer_params(d, f)
        n += 2 * d                                         # final ln
        if not cfg.get("tie_embeddings"):                  # a tied head reuses the token embedding
            n += d * cfg["vocab_size"] + cfg["vocab_size"]
        return n

    if arch == "vit":
        d, L, p = cfg["d_model"], cfg["n_layers"], cfg["patch"]
        n_tok = (cfg["image_size"] // p) ** 2 + 1
        n = 3 * d * p * p + d                              # patch embedding conv
        n += d + n_tok * d                                 # class token + position embedding
        n += L * _transformer_layer_params(d, cfg["ffn_mult"] * d)
        n += 2 * d                                         # final ln
        n += d * cfg["n_classes"] + cfg["n_classes"]       # classifier
        return n

    if arch == "resnet":
        b = cfg["base_channels"]
        n = 3 * b * 49 + 2 * b                             # stem conv + bn
        c_last = b
        for c_in, mid, out, _hw_in, _hw_out, down in _resnet_blocks(cfg):
            n += c_in * mid + 2 * mid                      # 1x1 + bn
            n += mid * mid * 9 + 2 * mid                   # 3x3 + bn
            n += mid * out + 2 * out                       # 1x1 + bn
            if down:
                n += c_in * out + 2 * out                  # projection shortcut + bn
            c_last = out
        n += c_last * cfg["n_classes"] + cfg["n_classes"]
        return n

    if arch == "dwcnn":
        b = cfg["base_channels"]
        n = 3 * b * 9 + 2 * b                              # stem conv + bn
        c_last = b
        for c_in, c_out, _hw in _dw_blocks(cfg):
            n += c_in * 9 + 2 * c_in                       # depthwise 3x3 + bn
            n += c_in * c_out + 2 * c_out                  # pointwise 1x1 + bn
            c_last = c_out
        n += c_last * cfg["n_classes"] + cfg["n_classes"]
        return n

    raise ValueError(f"unknown arch {cfg['arch']!r}")


# --------------------------------------------------------------------------- #
# activation estimate (deliberately crude -- this is the term the ML model is
# meant to correct)
# --------------------------------------------------------------------------- #
def activation_elements(cfg: Dict[str, Any]) -> float:
    arch, bs = cfg["arch"], cfg["batch_size"]

    if arch == "mlp":
        h, L = cfg["hidden"], cfg["n_layers"]
        # each layer saves its input for the weight gradient and its relu output
        return bs * (cfg["input_dim"] + 2.0 * h * L + cfg["n_classes"])

    if arch == "cnn":
        total, hw = 0.0, float(cfg["image_size"] ** 2)
        for i in range(cfg["n_blocks"]):
            c = cfg["base_channels"] * (2 ** i)
            # conv1, bn1, conv2, bn2 outputs live at this resolution
            total += 4.0 * bs * c * hw
            hw /= 4.0                                      # 2x2 maxpool
        if cfg.get("grad_checkpoint"):
            # only block boundaries are kept, plus one block recomputed
            total = total / max(cfg["n_blocks"], 1) + 4.0 * bs * cfg["base_channels"] * (
                cfg["image_size"] ** 2
            )
        return total

    if arch == "transformer":
        s, d, L = cfg["seq_len"], cfg["d_model"], cfg["n_layers"]
        f = cfg["ffn_mult"] * d
        # ~8 tensors of (bs, s, d) per layer: norms, q/k/v, attn out, residuals
        per_layer = 8.0 * bs * s * d + 2.0 * bs * s * f
        total = L * per_layer
        if cfg.get("grad_checkpoint"):
            total = L * bs * s * d + per_layer
        # the lm head logits, and the fp32 copy cross_entropy makes of them
        total += 3.0 * bs * s * cfg["vocab_size"]
        return total

    if arch == "vit":
        d, L = cfg["d_model"], cfg["n_layers"]
        s = (cfg["image_size"] // cfg["patch"]) ** 2 + 1   # patch tokens + class token
        f = cfg["ffn_mult"] * d
        per_layer = 8.0 * bs * s * d + 2.0 * bs * s * f     # same per-layer count as the LM
        total = L * per_layer
        if cfg.get("grad_checkpoint"):
            total = L * bs * s * d + per_layer
        total += bs * s * d                                 # patch-embedding output
        total += 3.0 * bs * cfg["n_classes"]                # logits only for the class token
        return total

    if arch == "resnet":
        b, img = cfg["base_channels"], cfg["image_size"]
        stem = 2.0 * bs * b * (img // 2) ** 2 + bs * b * (img // 4) ** 2   # conv+bn, then maxpool
        blocks, bounds = [], 0.0
        for _c_in, mid, out, hw_in, hw_out, down in _resnet_blocks(cfg):
            a = 2.0 * bs * mid * hw_in                      # 1x1 conv + bn
            a += 2.0 * bs * mid * hw_out                    # 3x3 conv + bn
            a += 2.0 * bs * out * hw_out                    # 1x1 conv + bn
            a += (2.0 * bs * out * hw_out) if down else 0.0 # shortcut conv + bn
            a += bs * out * hw_out                          # residual sum
            blocks.append(a)
            bounds += bs * out * hw_out
        if cfg.get("grad_checkpoint"):
            return stem + bounds + max(blocks)              # block outputs kept, one block recomputed
        return stem + sum(blocks)

    if arch == "dwcnn":
        b, img = cfg["base_channels"], cfg["image_size"]
        stem = 2.0 * bs * b * (img // 2) ** 2
        blocks, bounds = [], 0.0
        for c_in, c_out, hw in _dw_blocks(cfg):
            blocks.append(2.0 * bs * c_in * hw + 2.0 * bs * c_out * hw)   # depthwise+bn, pointwise+bn
            bounds += bs * c_out * hw
        if cfg.get("grad_checkpoint"):
            return stem + bounds + max(blocks)
        return stem + sum(blocks)

    raise ValueError(f"unknown arch {arch!r}")


# --------------------------------------------------------------------------- #
# the estimate
# --------------------------------------------------------------------------- #
def estimate(cfg: Dict[str, Any]) -> Dict[str, float]:
    b = DTYPE_BYTES[cfg["precision"]]
    p = n_params(cfg)
    states = OPTIMIZER_STATES[cfg["optimizer"]]

    param_bytes = p * b["param"]
    grad_bytes = p * b["grad"]
    optimizer_bytes = p * states * b["param"]
    activation_bytes = activation_elements(cfg) * b["act"]

    total = param_bytes + grad_bytes + optimizer_bytes + activation_bytes
    return {
        "n_params": float(p),
        "param_bytes": float(param_bytes),
        "grad_bytes": float(grad_bytes),
        "optimizer_bytes": float(optimizer_bytes),
        "activation_bytes": float(activation_bytes),
        "formula_bytes": float(total),
        "formula_gib": total / GIB,
        "log_formula_bytes": math.log(max(total, 1.0)),
    }


def formula_gib(cfg: Dict[str, Any]) -> float:
    return estimate(cfg)["formula_gib"]


# --------------------------------------------------------------------------- #
# compute cost -- not part of the memory model, only used to keep the sweep
# from spending its wall clock inside one enormous matmul
# --------------------------------------------------------------------------- #
def approx_flops_per_step(cfg: Dict[str, Any]) -> float:
    """Very rough FLOPs for one forward+backward+update, counting matmuls only."""
    arch, bs = cfg["arch"], cfg["batch_size"]

    if arch == "mlp":
        h, L = cfg["hidden"], cfg["n_layers"]
        macs = bs * (cfg["input_dim"] * h + (L - 1) * h * h + h * cfg["n_classes"])
    elif arch == "cnn":
        macs, hw, c_in = 0.0, float(cfg["image_size"] ** 2), 3
        for i in range(cfg["n_blocks"]):
            c = cfg["base_channels"] * (2 ** i)
            macs += bs * 9 * hw * (c_in * c + c * c)
            c_in, hw = c, hw / 4.0
    elif arch == "transformer":
        d, L, s = cfg["d_model"], cfg["n_layers"], cfg["seq_len"]
        f = cfg["ffn_mult"] * d
        macs = bs * s * L * (4 * d * d + 2 * d * f)   # projections + ffn
        macs += 2.0 * bs * L * s * s * d              # attention scores and context
        macs += bs * s * d * cfg["vocab_size"]        # lm head
    elif arch == "vit":
        d, L, p = cfg["d_model"], cfg["n_layers"], cfg["patch"]
        s = (cfg["image_size"] // p) ** 2 + 1
        f = cfg["ffn_mult"] * d
        macs = bs * s * L * (4 * d * d + 2 * d * f) + 2.0 * bs * L * s * s * d
        macs += bs * s * 3 * p * p * d                # patch embedding
    elif arch == "resnet":
        b, img = cfg["base_channels"], cfg["image_size"]
        macs = bs * 3 * b * 49 * (img // 2) ** 2      # stem
        for c_in, mid, out, hw_in, hw_out, down in _resnet_blocks(cfg):
            macs += bs * (c_in * mid * hw_in + 9 * mid * mid * hw_out + mid * out * hw_out)
            if down:
                macs += bs * c_in * out * hw_out
    elif arch == "dwcnn":
        b, img = cfg["base_channels"], cfg["image_size"]
        macs = bs * 27 * b * (img // 2) ** 2          # stem
        for c_in, c_out, hw in _dw_blocks(cfg):
            macs += bs * (9 * c_in + c_in * c_out) * hw
    else:
        raise ValueError(f"unknown arch {arch!r}")

    # 2 flops per MAC, and backward costs roughly twice the forward
    return 2.0 * macs * 3.0


# --------------------------------------------------------------------------- #
# Alternative estimators, used only as extra baselines
# --------------------------------------------------------------------------- #
def static_gib(cfg: Dict[str, Any]) -> float:
    """Parameters + gradients + optimizer state, no activations.

    This is what simple tools and the "Adam training is ~4x the model size"
    rule of thumb compute.
    """
    e = estimate(cfg)
    return (e["param_bytes"] + e["grad_bytes"] + e["optimizer_bytes"]) / GIB


def korthikanti_gib(cfg: Dict[str, Any]) -> float | None:
    """Transformer activation memory from Korthikanti et al., 2022,
    "Reducing Activation Recomputation in Large Transformer Models".

    Per layer, with 16-bit activations and no recomputation:
        s*b*h * (34 + 5*a*s/h)  bytes
    = attention 11sbh + 5as^2b, MLP 19sbh, two layernorms 4sbh.
    The MLP term assumes a 4h hidden layer; we generalise it to 3sbh + 4*f*sbh
    (equal to 19sbh at f = 4). With full recomputation only each layer's input
    (2sbh) is kept, plus one layer's activations during backward.
    Added on top, as the paper does not cover them: the embedding output and
    the LM-head logits with the fp32 copy cross-entropy makes.
    Returns None for non-Transformer configs, which the paper does not cover.
    """
    if cfg["arch"] != "transformer":
        return None
    s, b, h = cfg["seq_len"], cfg["batch_size"], cfg["d_model"]
    a, L, f, V = cfg["n_heads"], cfg["n_layers"], cfg["ffn_mult"], cfg["vocab_size"]
    act = DTYPE_BYTES[cfg["precision"]]["act"]
    scale = act / 2.0                       # the paper's counts are for 2-byte activations
    per_layer = s * b * h * (11 + 4 + 3 + 4 * f) + 5 * a * s * s * b
    per_layer *= scale
    if cfg.get("grad_checkpoint"):
        acts = L * 2 * s * b * h * scale + per_layer
    else:
        acts = L * per_layer
    acts += s * b * h * act                 # embedding output
    acts += s * b * V * (act + 4)           # logits + fp32 copy for the loss
    e = estimate(cfg)
    return (e["param_bytes"] + e["grad_bytes"] + e["optimizer_bytes"] + acts) / GIB
