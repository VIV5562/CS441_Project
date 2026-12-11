"""Build the hand-designed test set: four slices, written to configs/test_set.jsonl.

    python scripts/make_test_configs.py

The test set is NOT a random split of the training sweep. Each slice asks a
different question:

  extrapolation  Seen architectures, but at least one setting beyond anything in
                 training (deeper, wider, longer sequences, bigger vocab, bigger
                 batch). Does the predictor hold up outside its training range?
  unseen_arch    ViT, bottleneck ResNet and depthwise-separable CNN, none of which
                 appears in training. Does it transfer to new network shapes?
  real           Configurations people actually run: GPT-2 small, a BERT-base-sized
                 encoder, ResNet-50 and ViT-B/16 at common batch sizes.
  boundary       Seen architectures picked so the job lands close to the card's
                 limit, where the fit / no-fit call is hardest. None duplicates a
                 training config.

Every slice is spread over sizes so that it holds both jobs that fit and jobs
that run out of memory. Each config carries a "slice" field.
"""
from __future__ import annotations

import collections
import glob
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from oomnet import config_space as cs  # noqa: E402
from oomnet.config_space import canonical, sample_config, validate  # noqa: E402
from oomnet.formula import approx_flops_per_step, estimate  # noqa: E402

CAPACITY_GIB = 39.5          # A100-SXM4-40GB as PyTorch reports it on Delta
MEDIAN_BIAS = 1.26           # measured / formula on the training sweep (median)
MAX_TFLOPS = 150.0           # keep any single config from eating the job's hour
SEED = 2026
PRECISIONS = cs.PRECISIONS
OPTIMIZERS = cs.OPTIMIZERS


def ratio(cfg) -> float:
    return estimate(cfg)["formula_gib"] / CAPACITY_GIB


def ok_cost(cfg, cap=MAX_TFLOPS) -> bool:
    return approx_flops_per_step(cfg) / 1e12 <= cap


def training_keys() -> set:
    keys = set()
    for path in glob.glob(str(ROOT / "data" / "train_s*.jsonl")) + [str(ROOT / "data" / "pilot.jsonl")]:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    keys.add(canonical(json.loads(line)["config"]))
                except Exception:
                    continue
    return keys


def fill_bins(rng, draw, bins, seen, label, max_tries=200000):
    """Draw candidates until each (lo, hi, quota) bin of formula/capacity is full."""
    counts = [0] * len(bins)
    out = []
    for _ in range(max_tries):
        if all(c >= q for c, (_, _, q) in zip(counts, bins)):
            break
        cfg = draw(rng)
        if cfg is None:
            continue
        try:
            validate(cfg)
        except ValueError:
            continue
        key = canonical(cfg)
        if key in seen or not ok_cost(cfg):
            continue
        r = ratio(cfg)
        for i, (lo, hi, q) in enumerate(bins):
            if lo <= r < hi and counts[i] < q:
                seen.add(key)
                counts[i] += 1
                out.append({**cfg, "slice": label})
                break
    short = [f"{lo}-{hi}x: {c}/{q}" for c, (lo, hi, q) in zip(counts, bins) if c < q]
    if short:
        print(f"  [{label}] could not fill bins: {short}")
    return out


# ---------------------------------------------------------------------------
# 1. extrapolation: training draw, then push one or two settings past the range
# ---------------------------------------------------------------------------
BEYOND = {
    "mlp": {"n_layers": [32, 48], "hidden": [20480, 24576], "batch_size": [65536], "input_dim": [8192]},
    "cnn": {"image_size": [448, 512], "base_channels": [320, 384], "batch_size": [2048]},
    "transformer": {"d_model": [2048, 4096], "seq_len": [8192], "n_layers": [48, 64],
                    "batch_size": [256], "vocab_size": [128256]},
}


def draw_extrapolation(rng):
    arch = rng.choice(["mlp", "cnn", "transformer"])
    cfg = sample_config(rng, arch)
    keys = list(BEYOND[arch])
    for k in rng.sample(keys, rng.choice([1, 1, 2])):
        cfg[k] = rng.choice(BEYOND[arch][k])
    if arch == "transformer":
        heads = [h for h in (8, 16, 32) if cfg["d_model"] % h == 0]
        cfg["n_heads"] = rng.choice(heads)
    return cfg


# ---------------------------------------------------------------------------
# 2. unseen architectures
# ---------------------------------------------------------------------------
def draw_vit(rng):
    d = rng.choice([192, 384, 512, 768, 1024])
    heads = [h for h in (3, 4, 6, 8, 12, 16) if d % h == 0]
    return {
        "arch": "vit", "image_size": rng.choice([96, 128, 160, 224, 256, 384]),
        "patch": rng.choice([8, 16, 32]), "d_model": d, "n_layers": rng.choice([4, 6, 8, 12, 16, 24]),
        "n_heads": rng.choice(heads), "ffn_mult": 4, "n_classes": rng.choice([10, 100, 1000]),
        "batch_size": rng.choice([8, 16, 32, 64, 128, 256, 512, 1024]),
        "grad_checkpoint": rng.random() < 0.2,
        "precision": rng.choice(PRECISIONS), "optimizer": rng.choice(OPTIMIZERS),
    }


def draw_resnet(rng):
    return {
        "arch": "resnet",
        "layers": rng.choice([[2, 2, 2, 2], [3, 4, 6, 3], [3, 4, 23, 3], [3, 8, 36, 3]]),
        "base_channels": rng.choice([32, 64, 96, 128]),
        "image_size": rng.choice([96, 128, 160, 224, 288, 320]), "n_classes": rng.choice([10, 100, 1000]),
        "batch_size": rng.choice([8, 16, 32, 64, 128, 256, 512]),
        "grad_checkpoint": rng.random() < 0.2,
        "precision": rng.choice(PRECISIONS), "optimizer": rng.choice(OPTIMIZERS),
    }


def draw_dwcnn(rng):
    return {
        "arch": "dwcnn", "n_stages": rng.choice([3, 4, 5]), "blocks_per_stage": rng.choice([1, 2, 3, 4]),
        "base_channels": rng.choice([16, 32, 48, 64, 96]),
        "image_size": rng.choice([64, 128, 192, 224, 256, 320, 384]), "n_classes": rng.choice([10, 100, 1000]),
        "batch_size": rng.choice([16, 32, 64, 128, 256, 512, 1024, 2048]),
        "grad_checkpoint": rng.random() < 0.2,
        "precision": rng.choice(PRECISIONS), "optimizer": rng.choice(OPTIMIZERS),
    }


# ---------------------------------------------------------------------------
# 3. real configurations
# ---------------------------------------------------------------------------
def real_configs():
    gpt2 = dict(arch="transformer", d_model=768, n_layers=12, n_heads=12, ffn_mult=4,
                vocab_size=50257, seq_len=1024, tie_embeddings=True)
    bert = dict(arch="transformer", d_model=768, n_layers=12, n_heads=12, ffn_mult=4,
                vocab_size=30522, seq_len=512)
    r50 = dict(arch="resnet", layers=[3, 4, 6, 3], base_channels=64, image_size=224, n_classes=1000)
    vitb = dict(arch="vit", image_size=224, patch=16, d_model=768, n_layers=12, n_heads=12,
                ffn_mult=4, n_classes=1000)
    out = []

    def add(name, base, bs, precision, optimizer, ckpt=False):
        out.append({**base, "batch_size": bs, "grad_checkpoint": ckpt, "precision": precision,
                    "optimizer": optimizer, "slice": "real", "model_name": name})

    # Batch sizes run from what people start with up to what someone pushing
    # for the largest batch would try, so the slice also holds jobs that do not fit.
    for bs in (1, 2, 4, 8, 16, 24, 32, 48):
        for p in ("fp32", "amp_bf16"):
            add("gpt2-small", gpt2, bs, p, "adamw")
    for bs in (16, 32):
        add("gpt2-small", gpt2, bs, "amp_bf16", "adamw", ckpt=True)
    for bs in (8, 16, 32, 64, 128):
        for p in ("fp32", "amp_bf16"):
            add("bert-base-sized", bert, bs, p, "adamw")
    for bs in (32, 64, 128, 256, 512):
        for p in ("fp32", "amp_fp16"):
            add("resnet50", r50, bs, p, "sgd_momentum")
    for bs in (16, 32, 64, 128, 256):
        for p in ("fp32", "amp_bf16"):
            add("vit-b16", vitb, bs, p, "adamw")
    return out


# ---------------------------------------------------------------------------
# 4. boundary: training distribution, near the limit once the formula's typical
#    underestimate is accounted for
# ---------------------------------------------------------------------------
def make_boundary(rng, seen, per_arch=17):
    out = []
    for arch in ("mlp", "cnn", "transformer"):
        lo, hi = 0.85 / MEDIAN_BIAS, 1.20 / MEDIAN_BIAS   # median-corrected estimate within -15%..+20% of the card
        out += fill_bins(rng, lambda r, a=arch: sample_config(r, a), [(lo, hi, per_arch)], seen, "boundary")
    return out


def main() -> None:
    rng = random.Random(SEED)
    seen = training_keys()
    n_train = len(seen)
    configs = []

    configs += real_configs()
    for c in configs:
        seen.add(canonical({k: v for k, v in c.items() if k not in ("slice", "model_name")}))

    configs += fill_bins(rng, draw_extrapolation,
                         [(0.10, 0.50, 10), (0.50, 0.80, 12), (0.80, 1.20, 12), (1.20, 2.00, 11)],
                         seen, "extrapolation")
    for draw in (draw_vit, draw_resnet, draw_dwcnn):
        configs += fill_bins(rng, draw, [(0.05, 0.50, 6), (0.50, 0.90, 6), (0.90, 2.00, 6)],
                             seen, "unseen_arch")
    configs += make_boundary(rng, seen)

    # Interleave the slices, so that if the job is cut short every slice still has data.
    rng.shuffle(configs)

    out = ROOT / "configs" / "test_set.jsonl"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in configs:
            f.write(json.dumps(c) + "\n")

    print(f"excluded {n_train} training/pilot configs from the test set")
    print(f"wrote {len(configs)} configs to {out.relative_to(ROOT)}\n")
    by = collections.defaultdict(list)
    for c in configs:
        by[c["slice"]].append(c)
    print(f"{'slice':<14} {'n':>4}  {'archs':<34} {'formula says OOM':>17} {'corrected formula says OOM':>27}")
    total_tf = 0.0
    for s in ("extrapolation", "unseen_arch", "real", "boundary"):
        cs_ = by[s]
        archs = collections.Counter(c["arch"] for c in cs_)
        raw = sum(ratio(c) > 1 for c in cs_)
        corr = sum(ratio(c) * MEDIAN_BIAS > 1 for c in cs_)
        total_tf += sum(approx_flops_per_step(c) for c in cs_) / 1e12
        print(f"{s:<14} {len(cs_):>4}  {dict(archs)!s:<34} {raw:>10} ({raw / len(cs_):.0%}) {corr:>17} ({corr / len(cs_):.0%})")
    print(f"\ntotal compute ~{total_tf:.0f} TFLOP per step summed over configs (5 steps each)")


if __name__ == "__main__":
    main()
