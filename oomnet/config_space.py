"""The space of training configurations we measure.

A config is a plain dict so it can be dumped to JSON and handed to a worker
subprocess.

Two things matter about how we sample, and both exist because a naive uniform
draw over these ranges produces a useless dataset on a big card:

1. **Stratification by size.** Sampling parameter values uniformly makes most
   configs tiny -- on a 40 GiB A100 the median draw needed under 1 GiB and
   almost nothing ran out of memory, so the model would never see the fit /
   no-fit boundary that the whole application is about. We therefore bin
   candidates by their analytic estimate relative to the card's capacity and
   fill each bin to a quota, with the heaviest quota on the band around 1.0x
   where the decision is actually hard.

2. **Two rejection rules.** Configs whose estimate is more than ~3x capacity are
   dropped: they are trivially out of memory and nobody would ever submit them.
   Configs over a FLOP budget are dropped too, because they would spend the
   sweep's wall clock sitting in one matmul and time out.

Both rules use the analytic formula, which is also the baseline we compare
against. That is a selection effect worth stating in the report, but it only
removes the extremes -- nothing near the boundary is touched.

Test-set configs are written by hand (see configs/) and fed to the sweep driver
with --configs, so the test set is not a random split of this distribution.
"""
from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Dict, List, Sequence, Tuple

from .formula import approx_flops_per_step, estimate

ARCHS = ["mlp", "cnn", "transformer"]
PRECISIONS = ["fp32", "amp_fp16", "amp_bf16", "bf16"]
OPTIMIZERS = ["sgd", "sgd_momentum", "adam", "adamw"]

# --- per-architecture ranges -------------------------------------------------
# Explicit value lists rather than continuous ranges, so the held-out validation
# split can remove *whole* values (every hidden=4096 config, say) instead of
# near-duplicates of configs that are also in training.

MLP = dict(
    n_layers=[2, 3, 4, 6, 8, 12, 16, 24],
    hidden=[128, 256, 512, 1024, 2048, 4096, 8192, 12288, 16384],
    input_dim=[128, 512, 1024, 2048, 4096],
    batch_size=[8, 32, 128, 512, 1024, 2048, 4096, 8192, 16384, 32768],
)

CNN = dict(
    n_blocks=[2, 3, 4, 5],
    base_channels=[16, 32, 64, 96, 128, 192, 256],
    image_size=[32, 64, 96, 128, 160, 224, 320, 384],
    batch_size=[2, 8, 16, 32, 64, 128, 256, 512, 1024],
)

TRANSFORMER = dict(
    n_layers=[2, 4, 6, 8, 12, 16, 24, 32],
    d_model=[128, 256, 384, 512, 768, 1024, 1536, 2048, 3072],
    ffn_mult=[2, 4],
    seq_len=[64, 128, 256, 512, 1024, 2048, 4096],
    vocab_size=[2048, 8192, 32000, 50257],
    batch_size=[1, 2, 4, 8, 16, 32, 64, 128],
)

N_CLASSES = 1000  # classification head width for mlp / cnn

# Candidate is dropped above this multiple of the card's capacity.
MAX_CAPACITY_RATIO = 3.0
# Rough ceiling on arithmetic per training step, to keep single configs from
# eating the sweep. ~100 TFLOP is a few seconds on an A100.
MAX_TFLOPS_PER_STEP = 100.0

# (upper edge as a fraction of capacity, share of the sample)
# The 0.8-1.2x band is where fit / no-fit is genuinely uncertain, so it gets
# the largest share.
SIZE_BINS: Sequence[Tuple[float, float]] = (
    (0.05, 0.10),
    (0.20, 0.15),
    (0.50, 0.20),
    (0.80, 0.15),
    (1.20, 0.25),
    (MAX_CAPACITY_RATIO, 0.15),
)


def _pick(rng: random.Random, xs: List[Any]) -> Any:
    return xs[rng.randrange(len(xs))]


def _head_choices(d_model: int) -> List[int]:
    return [h for h in (1, 2, 4, 8, 12, 16) if d_model % h == 0]


def sample_config(rng: random.Random, arch: str | None = None) -> Dict[str, Any]:
    arch = arch or _pick(rng, ARCHS)
    cfg: Dict[str, Any] = {"arch": arch}

    if arch == "mlp":
        cfg.update(
            n_layers=_pick(rng, MLP["n_layers"]),
            hidden=_pick(rng, MLP["hidden"]),
            input_dim=_pick(rng, MLP["input_dim"]),
            n_classes=N_CLASSES,
            batch_size=_pick(rng, MLP["batch_size"]),
            grad_checkpoint=False,
        )
    elif arch == "cnn":
        cfg.update(
            n_blocks=_pick(rng, CNN["n_blocks"]),
            base_channels=_pick(rng, CNN["base_channels"]),
            image_size=_pick(rng, CNN["image_size"]),
            n_classes=N_CLASSES,
            batch_size=_pick(rng, CNN["batch_size"]),
            grad_checkpoint=rng.random() < 0.25,
        )
    elif arch == "transformer":
        d_model = _pick(rng, TRANSFORMER["d_model"])
        cfg.update(
            n_layers=_pick(rng, TRANSFORMER["n_layers"]),
            d_model=d_model,
            n_heads=_pick(rng, _head_choices(d_model)),
            ffn_mult=_pick(rng, TRANSFORMER["ffn_mult"]),
            seq_len=_pick(rng, TRANSFORMER["seq_len"]),
            vocab_size=_pick(rng, TRANSFORMER["vocab_size"]),
            batch_size=_pick(rng, TRANSFORMER["batch_size"]),
            grad_checkpoint=rng.random() < 0.25,
        )
    else:
        raise ValueError(f"unknown arch {arch!r}")

    cfg["precision"] = _pick(rng, PRECISIONS)
    cfg["optimizer"] = _pick(rng, OPTIMIZERS)
    return cfg


def canonical(cfg: Dict[str, Any]) -> str:
    """Stable string form of a config, used for dedup across sweep restarts."""
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"))


def config_hash(cfg: Dict[str, Any]) -> str:
    return hashlib.sha1(canonical(cfg).encode()).hexdigest()[:16]


def validate(cfg: Dict[str, Any]) -> None:
    """Raise if a config is structurally impossible (not the same as "will OOM")."""
    if cfg["batch_size"] < 1:
        raise ValueError("batch_size must be >= 1")
    arch = cfg["arch"]
    if arch == "cnn":
        if cfg["image_size"] % (2 ** cfg["n_blocks"]) != 0:
            raise ValueError("image_size must be divisible by 2**n_blocks")
    elif arch == "transformer":
        if cfg["d_model"] % cfg["n_heads"] != 0:
            raise ValueError("d_model must be divisible by n_heads")
    elif arch == "vit":
        if cfg["image_size"] % cfg["patch"] != 0:
            raise ValueError("image_size must be divisible by patch")
        if cfg["d_model"] % cfg["n_heads"] != 0:
            raise ValueError("d_model must be divisible by n_heads")
    elif arch == "resnet":
        if cfg["image_size"] % 32 != 0:
            raise ValueError("image_size must be divisible by 32")
    elif arch == "dwcnn":
        if cfg["image_size"] % (2 ** (cfg["n_stages"] + 1)) != 0:
            raise ValueError("image_size must be divisible by 2**(n_stages+1)")
    elif arch != "mlp":
        raise ValueError(f"unknown arch {arch!r}")


def _bin_index(ratio: float) -> int | None:
    for i, (upper, _share) in enumerate(SIZE_BINS):
        if ratio <= upper:
            return i
    return None


def sample_many(
    n: int,
    seed: int = 0,
    archs: List[str] | None = None,
    capacity_gib: float = 40.0,
    max_tflops: float = MAX_TFLOPS_PER_STEP,
) -> List[Dict[str, Any]]:
    """n distinct configs, stratified by analytic size relative to `capacity_gib`."""
    rng = random.Random(seed)
    archs = archs or ARCHS
    quota = [max(1, round(n * share)) for _upper, share in SIZE_BINS]
    counts = [0] * len(SIZE_BINS)

    seen: set[str] = set()
    out: List[Dict[str, Any]] = []
    # First pass respects the per-bin quotas; the second fills any shortfall
    # with whatever passes the rejection rules, in case a bin is hard to hit.
    for enforce_quota in (True, False):
        attempts = 0
        budget = n * 400
        while len(out) < n and attempts < budget:
            attempts += 1
            cfg = sample_config(rng, _pick(rng, archs))
            try:
                validate(cfg)
            except ValueError:
                continue

            h = config_hash(cfg)
            if h in seen:
                continue

            ratio = estimate(cfg)["formula_gib"] / capacity_gib
            b = _bin_index(ratio)
            if b is None:
                continue
            if enforce_quota and counts[b] >= quota[b]:
                continue
            if approx_flops_per_step(cfg) / 1e12 > max_tflops:
                continue

            seen.add(h)
            counts[b] += 1
            out.append(cfg)

    rng.shuffle(out)
    return out


def bin_report(configs: Sequence[Dict[str, Any]], capacity_gib: float = 40.0) -> str:
    """Human-readable check that a sample is spread the way we intended."""
    counts = [0] * (len(SIZE_BINS) + 1)
    for cfg in configs:
        b = _bin_index(estimate(cfg)["formula_gib"] / capacity_gib)
        counts[len(SIZE_BINS) if b is None else b] += 1
    lines, lo = [], 0.0
    for i, (upper, share) in enumerate(SIZE_BINS):
        n = counts[i]
        lines.append(
            f"  {lo:4.2f}-{upper:4.2f}x capacity  {n:5d}  "
            f"({n / max(len(configs), 1):5.1%}, target {share:4.0%})"
        )
        lo = upper
    return "\n".join(lines)
