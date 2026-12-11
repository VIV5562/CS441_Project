"""Model builders for the measurement sweep.

Everything here is hand-rolled on top of plain torch.nn so that the training
distribution has no dependency beyond torch itself, and so that every knob in
config_space maps onto something explicit in the graph. The *test* set also
uses real third-party models (torchvision / HuggingFace); those live in
configs/ and are built by `build_external` below.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# --------------------------------------------------------------------------- #
# MLP
# --------------------------------------------------------------------------- #
class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden: int, n_layers: int, n_classes: int):
        super().__init__()
        dims = [input_dim] + [hidden] * n_layers
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(dims[i], dims[i + 1]), nn.ReLU()) for i in range(n_layers)
        )
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.head(x)


# --------------------------------------------------------------------------- #
# CNN (VGG-ish: two convs + BN + ReLU per block, then a 2x downsample)
# --------------------------------------------------------------------------- #
class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self, n_blocks: int, base_channels: int, n_classes: int, grad_checkpoint: bool):
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        chans = [3] + [base_channels * (2 ** i) for i in range(n_blocks)]
        self.blocks = nn.ModuleList(ConvBlock(chans[i], chans[i + 1]) for i in range(n_blocks))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(chans[-1], n_classes)

    def forward(self, x):
        for b in self.blocks:
            if self.grad_checkpoint and self.training:
                x = checkpoint(b, x, use_reentrant=False)
            else:
                x = b(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


# --------------------------------------------------------------------------- #
# Transformer (pre-norm encoder stack with an LM head)
# --------------------------------------------------------------------------- #
class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_mult: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model),
            nn.GELU(),
            nn.Linear(ffn_mult * d_model, d_model),
        )

    def forward(self, x):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, ffn_mult, seq_len, grad_checkpoint,
                 tie_embeddings=False):
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, ffn_mult) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        # GPT-2 shares the token embedding with the output layer and has no
        # output bias; with tie_embeddings the parameter count matches it exactly.
        self.head = nn.Linear(d_model, vocab_size, bias=not tie_embeddings)
        if tie_embeddings:
            self.head.weight = self.tok.weight

    def forward(self, idx):
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        for b in self.blocks:
            if self.grad_checkpoint and self.training:
                x = checkpoint(b, x, use_reentrant=False)
            else:
                x = b(x)
        return self.head(self.ln_f(x))


# --------------------------------------------------------------------------- #
# Architectures that appear ONLY in the test set. None of them is in the
# training sweep, so they measure whether a predictor transfers to network
# shapes it has never seen. ViT and ResNet follow torchvision's layouts exactly
# (same parameter counts as vit_b_16 / resnet50) without depending on it.
# --------------------------------------------------------------------------- #
def _maybe_checkpoint(module: nn.Module, x, enabled: bool):
    return checkpoint(module, x, use_reentrant=False) if enabled else module(x)


class ViT(nn.Module):
    """Vision Transformer: 16x16 patches become tokens, plus a class token."""

    def __init__(self, image_size, patch, d_model, n_layers, n_heads, ffn_mult, n_classes, grad_checkpoint):
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        n_tokens = (image_size // patch) ** 2 + 1
        self.patch = nn.Conv2d(3, d_model, kernel_size=patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d_model))
        self.blocks = nn.ModuleList(Block(d_model, n_heads, ffn_mult) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], dim=1) + self.pos
        for b in self.blocks:
            x = _maybe_checkpoint(b, x, self.grad_checkpoint and self.training)
        return self.head(self.ln(x[:, 0]))


class Bottleneck(nn.Module):
    """ResNet bottleneck: 1x1 squeeze, 3x3, 1x1 expand (x4), plus a skip connection."""

    def __init__(self, c_in: int, mid: int, stride: int):
        super().__init__()
        out = mid * 4
        self.conv1 = nn.Conv2d(c_in, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, mid, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid)
        self.conv3 = nn.Conv2d(mid, out, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out)
        self.relu = nn.ReLU(inplace=True)
        self.down = None
        if stride != 1 or c_in != out:
            self.down = nn.Sequential(nn.Conv2d(c_in, out, 1, stride=stride, bias=False), nn.BatchNorm2d(out))

    def forward(self, x):
        skip = x if self.down is None else self.down(x)
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.relu(self.bn2(self.conv2(y)))
        y = self.bn3(self.conv3(y))
        return self.relu(y + skip)


class ResNet(nn.Module):
    """Bottleneck ResNet. layers=[3,4,6,3], base_channels=64 is ResNet-50."""

    def __init__(self, layers, base_channels, n_classes, grad_checkpoint):
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        self.stem = nn.Sequential(
            nn.Conv2d(3, base_channels, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        blocks, c_in = [], base_channels
        for i, n in enumerate(layers):
            mid = base_channels * (2 ** i)
            for j in range(n):
                blocks.append(Bottleneck(c_in, mid, stride=2 if (j == 0 and i > 0) else 1))
                c_in = mid * 4
        self.blocks = nn.ModuleList(blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c_in, n_classes)

    def forward(self, x):
        x = self.stem(x)
        for b in self.blocks:
            x = _maybe_checkpoint(b, x, self.grad_checkpoint and self.training)
        return self.fc(self.pool(x).flatten(1))


class DWBlock(nn.Module):
    """Depthwise-separable conv (MobileNet style): per-channel 3x3, then a 1x1 mix."""

    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_in, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class DWCNN(nn.Module):
    """Stem (stride 2), then n_stages stages that each halve the resolution and double the channels."""

    def __init__(self, n_stages, blocks_per_stage, base_channels, n_classes, grad_checkpoint):
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        self.stem = nn.Sequential(
            nn.Conv2d(3, base_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        blocks, c = [], base_channels
        for i in range(n_stages):
            c_out = base_channels * (2 ** (i + 1))
            for j in range(blocks_per_stage):
                blocks.append(DWBlock(c if j == 0 else c_out, c_out, stride=2 if j == 0 else 1))
            c = c_out
        self.blocks = nn.ModuleList(blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c, n_classes)

    def forward(self, x):
        x = self.stem(x)
        for b in self.blocks:
            x = _maybe_checkpoint(b, x, self.grad_checkpoint and self.training)
        return self.fc(self.pool(x).flatten(1))


# --------------------------------------------------------------------------- #
# dispatch
# --------------------------------------------------------------------------- #
BatchFn = Callable[[], Tuple[torch.Tensor, torch.Tensor]]


def build_model(cfg: Dict[str, Any], device: torch.device) -> Tuple[nn.Module, BatchFn, Callable]:
    """Return (model, make_batch, loss_fn). The model is on `device`, fp32."""
    arch = cfg["arch"]
    bs = cfg["batch_size"]

    if arch == "mlp":
        model = MLP(cfg["input_dim"], cfg["hidden"], cfg["n_layers"], cfg["n_classes"])
        in_dim, n_cls = cfg["input_dim"], cfg["n_classes"]

        def make_batch():
            x = torch.randn(bs, in_dim, device=device)
            y = torch.randint(0, n_cls, (bs,), device=device)
            return x, y

        def loss_fn(out, y):
            return F.cross_entropy(out, y)

    elif arch == "cnn":
        model = CNN(cfg["n_blocks"], cfg["base_channels"], cfg["n_classes"], cfg["grad_checkpoint"])
        img, n_cls = cfg["image_size"], cfg["n_classes"]

        def make_batch():
            x = torch.randn(bs, 3, img, img, device=device)
            y = torch.randint(0, n_cls, (bs,), device=device)
            return x, y

        def loss_fn(out, y):
            return F.cross_entropy(out, y)

    elif arch == "transformer":
        model = TransformerLM(
            cfg["vocab_size"], cfg["d_model"], cfg["n_layers"], cfg["n_heads"],
            cfg["ffn_mult"], cfg["seq_len"], cfg["grad_checkpoint"],
            tie_embeddings=cfg.get("tie_embeddings", False),
        )
        seq, vocab = cfg["seq_len"], cfg["vocab_size"]

        def make_batch():
            x = torch.randint(0, vocab, (bs, seq), device=device)
            y = torch.randint(0, vocab, (bs, seq), device=device)
            return x, y

        def loss_fn(out, y):
            return F.cross_entropy(out.reshape(-1, out.shape[-1]), y.reshape(-1))

    elif arch in ("vit", "resnet", "dwcnn"):
        if arch == "vit":
            model = ViT(cfg["image_size"], cfg["patch"], cfg["d_model"], cfg["n_layers"],
                        cfg["n_heads"], cfg["ffn_mult"], cfg["n_classes"], cfg["grad_checkpoint"])
        elif arch == "resnet":
            model = ResNet(cfg["layers"], cfg["base_channels"], cfg["n_classes"], cfg["grad_checkpoint"])
        else:
            model = DWCNN(cfg["n_stages"], cfg["blocks_per_stage"], cfg["base_channels"],
                          cfg["n_classes"], cfg["grad_checkpoint"])
        img, n_cls = cfg["image_size"], cfg["n_classes"]

        def make_batch():
            x = torch.randn(bs, 3, img, img, device=device)
            y = torch.randint(0, n_cls, (bs,), device=device)
            return x, y

        def loss_fn(out, y):
            return F.cross_entropy(out, y)

    else:
        raise ValueError(f"unknown arch {arch!r}")

    model = model.to(device)
    return model, make_batch, loss_fn


def build_optimizer(name: str, params) -> torch.optim.Optimizer:
    if name == "sgd":
        return torch.optim.SGD(params, lr=1e-3)
    if name == "sgd_momentum":
        return torch.optim.SGD(params, lr=1e-3, momentum=0.9)
    if name == "adam":
        return torch.optim.Adam(params, lr=1e-3)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=1e-3)
    raise ValueError(f"unknown optimizer {name!r}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
