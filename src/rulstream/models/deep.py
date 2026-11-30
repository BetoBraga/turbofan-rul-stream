"""Temporal convolution + GRU network over the raw window, with Monte Carlo dropout.

Requires the ``deep`` extra (PyTorch). The network sees the regime-normalised sensor window
plus the engine age; the target is RUL / cap so the output layer works on a unit scale.
Uncertainty comes from keeping dropout active at inference and sampling the network
(Gal & Ghahramani, 2016): the 10th and 90th percentiles of the samples form the interval.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rulstream.config import RUL_CAP
from rulstream.features import fill_padding
from rulstream.models.base import Prediction

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised only without the extra
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


def _require_torch() -> None:
    if torch is None:  # pragma: no cover
        raise ImportError("the deep model needs PyTorch: pip install 'rulstream[deep]'")


def _build_net(n_sensors: int, hidden: int, dropout: float) -> Any:
    class CnnGru(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(n_sensors, hidden, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
                nn.GELU(),
            )
            self.gru = nn.GRU(hidden, hidden, batch_first=True)
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden + 1, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            )

        def forward(self, x: Any, age: Any) -> Any:
            h = self.conv(x.transpose(1, 2)).transpose(1, 2)
            _, last = self.gru(h)
            return self.head(torch.cat([last[-1], age], dim=1)).squeeze(1)

    return CnnGru()


@dataclass
class DeepRUL:
    name: str = "cnn_gru"
    cap: int = RUL_CAP
    hidden: int = 64
    dropout: float = 0.3
    noise: float = 0.1  # Gaussian input noise during training, in normalised units
    weight_decay: float = 1e-3
    epochs: int = 60
    batch_size: int = 256
    lr: float = 1e-3
    patience: int = 8
    mc_samples: int = 50
    seed: int = 0
    age_scale: float = 400.0
    state_: dict[str, Any] | None = None
    n_sensors_: int = 0
    history_: list[dict[str, float]] = field(default_factory=list)

    def _tensors(self, X: np.ndarray, cycles: np.ndarray) -> tuple[Any, Any]:
        x = torch.as_tensor(fill_padding(X), dtype=torch.float32)
        age = torch.as_tensor(cycles[:, -1:] / self.age_scale, dtype=torch.float32)
        return x, age

    def _net(self) -> Any:
        net = _build_net(self.n_sensors_, self.hidden, self.dropout)
        if self.state_ is not None:
            net.load_state_dict(self.state_)
        return net

    def fit(self, X, cycles, y, X_val=None, cycles_val=None, y_val=None) -> DeepRUL:
        _require_torch()
        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        self.n_sensors_ = X.shape[2]
        net = _build_net(self.n_sensors_, self.hidden, self.dropout)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        x, age = self._tensors(X, cycles)
        target = torch.as_tensor(np.asarray(y) / self.cap, dtype=torch.float32)
        has_val = X_val is not None and cycles_val is not None and y_val is not None
        if has_val:
            xv, agev = self._tensors(X_val, cycles_val)
            yv = torch.as_tensor(np.asarray(y_val) / self.cap, dtype=torch.float32)

        best, best_state, bad = np.inf, None, 0
        for epoch in range(self.epochs):
            net.train()
            perm = torch.randperm(len(x), generator=gen)
            total = 0.0
            for i in range(0, len(x), self.batch_size):
                idx = perm[i : i + self.batch_size]
                opt.zero_grad()
                xb = x[idx] + self.noise * torch.randn(x[idx].shape, generator=gen)
                loss = nn.functional.mse_loss(net(xb, age[idx]), target[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                total += float(loss.detach()) * len(idx)
            sched.step()
            record = {"epoch": epoch, "train_rmse": float(np.sqrt(total / len(x))) * self.cap}
            if has_val:
                net.eval()
                with torch.no_grad():
                    val = float(nn.functional.mse_loss(net(xv, agev), yv))
                record["val_rmse"] = float(np.sqrt(val)) * self.cap
                if val < best - 1e-6:
                    best, best_state, bad = val, copy.deepcopy(net.state_dict()), 0
                else:
                    bad += 1
            self.history_.append(record)
            if has_val and bad >= self.patience:
                break
        self.state_ = best_state if best_state is not None else net.state_dict()
        return self

    def predict(self, X: np.ndarray, cycles: np.ndarray) -> Prediction:
        _require_torch()
        net = self._net()
        x, age = self._tensors(X, cycles)
        torch.manual_seed(self.seed)
        with torch.no_grad():
            net.eval()
            point = net(x, age).numpy() * self.cap
            net.train()  # dropout on: Monte Carlo samples
            samples = np.stack([net(x, age).numpy() for _ in range(self.mc_samples)]) * self.cap
        lo, hi = np.percentile(samples, [10, 90], axis=0)
        clip = lambda a: np.clip(a, 0, self.cap)  # noqa: E731
        return Prediction(
            rul=clip(point), lower=clip(np.minimum(lo, point)), upper=clip(np.maximum(hi, point))
        )
