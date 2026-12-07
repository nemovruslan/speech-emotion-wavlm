"""Classification head over WavLM embeddings and the end-to-end network."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from transformers import WavLMModel

from ser.data import class_weights


class Head(nn.Module):
    """Standardisation + MLP; with n_layers > 1 also a learned layer mixture.

    Input: [batch, hidden] or [batch, n_layers, hidden].
    """

    def __init__(self, hidden: int, n_classes: int, n_layers: int = 1, width: int = 256,
                 dropout: float = 0.3):
        super().__init__()
        self.n_layers = n_layers
        self.register_buffer("mean", torch.zeros(hidden))
        self.register_buffer("std", torch.ones(hidden))
        self.layer_logits = nn.Parameter(torch.zeros(n_layers)) if n_layers > 1 else None
        self.mlp = nn.Sequential(nn.Linear(hidden, width), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(width, n_classes))

    def mix(self, x: torch.Tensor) -> torch.Tensor:
        if self.layer_logits is None:
            return x
        w = torch.softmax(self.layer_logits, dim=0)
        return (x * w[None, :, None]).sum(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp((self.mix(x) - self.mean) / self.std)


def fit_head(x: np.ndarray, y: np.ndarray, n_classes: int, seed: int = 0, epochs: int = 150,
             lr: float = 1e-3, weight_decay: float = 1e-2, balanced: bool = True) -> Head:
    """Full-batch training of the head; class-weighted loss for imbalanced classes."""
    torch.manual_seed(seed)
    xt, yt = torch.from_numpy(x).float(), torch.from_numpy(y).long()
    n_layers = xt.shape[1] if xt.ndim == 3 else 1
    head = Head(xt.shape[-1], n_classes, n_layers)
    pooled = xt.mean(dim=1) if xt.ndim == 3 else xt
    head.mean.copy_(pooled.mean(dim=0))
    head.std.copy_(pooled.std(dim=0).clamp_min(1e-6))
    weight = torch.from_numpy(class_weights(y, n_classes)) if balanced else None
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    head.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss_fn(head(xt), yt).backward()
        opt.step()
        sched.step()
    return head.eval()


@torch.inference_mode()
def predict_head(head: Head, x: np.ndarray) -> np.ndarray:
    return head(torch.from_numpy(x).float()).argmax(dim=1).numpy()


class EmotionNet(nn.Module):
    """Waveform -> logits: WavLM cut after `layer` transformer blocks + head.

    Cutting the encoder is the compression step: the probe shows which layer
    carries the emotion information, the blocks above it are dropped.
    """

    def __init__(self, wavlm: WavLMModel, head: Head, layer: int):
        super().__init__()
        if head.n_layers != 1:
            raise ValueError("EmotionNet needs a single-layer head")
        if not 1 <= layer <= len(wavlm.encoder.layers):
            raise ValueError("layer out of range")
        wavlm.encoder.layers = nn.ModuleList(list(wavlm.encoder.layers)[:layer])
        wavlm.config.num_hidden_layers = layer
        self.wavlm, self.head, self.layer = wavlm, head, layer

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        hidden = self.wavlm(wave).last_hidden_state      # [batch, frames, hidden]
        return self.head(hidden.mean(dim=1))
