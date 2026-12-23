"""Posterior containers (weighted samples, Gaussian, hybrid mix) and evaluation metrics."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Tuple

import torch

from jwst_mass.config import LEVELS


def wquantile(
    samples: torch.Tensor,
    qs: Iterable[float],
    weights: torch.Tensor | None = None,
) -> List[torch.Tensor]:
    """Compute quantiles of [G, S] draws, optionally weighted ([G, S], rows summing to 1)."""
    srt, order = samples.sort(dim=1)
    n_s = samples.shape[1]
    w = torch.full_like(srt, 1.0 / n_s) if weights is None else torch.gather(weights, 1, order)
    cdf = torch.cumsum(w, dim=1) - 0.5 * w
    cdf = cdf / w.sum(dim=1, keepdim=True)
    out: List[torch.Tensor] = []
    for qv in qs:
        k = (cdf < qv).sum(dim=1).clamp(1, n_s - 1)
        v0, v1 = srt.gather(1, (k - 1)[:, None]), srt.gather(1, k[:, None])
        c0, c1 = cdf.gather(1, (k - 1)[:, None]), cdf.gather(1, k[:, None])
        t = ((qv - c0) / (c1 - c0).clamp_min(1e-12)).clamp(0.0, 1.0)
        out.append((v0 + t * (v1 - v0)).squeeze(1))
    return out


class Post:
    """Posterior draws of a scalar quantity for G galaxies, optionally weighted. samples: [G, S]."""

    def __init__(self, samples: torch.Tensor, weights: torch.Tensor | None = None) -> None:
        self.s = samples
        self.w = None if weights is None else weights / weights.sum(dim=1, keepdim=True)

    def mean(self) -> torch.Tensor:
        return self.s.mean(dim=1) if self.w is None else (self.s * self.w).sum(dim=1)

    def interval(self, level: float) -> List[torch.Tensor]:
        return wquantile(self.s, [(1.0 - level) / 2.0, (1.0 + level) / 2.0], self.w)


class GaussPost:
    """Gaussian posterior estimate (Stage 2): mean and standard deviation per galaxy."""

    def __init__(self, mu: torch.Tensor, sig: torch.Tensor) -> None:
        self.mu = mu
        self.sig = sig

    def mean(self) -> torch.Tensor:
        return self.mu

    def interval(self, level: float) -> List[torch.Tensor]:
        zc = math.sqrt(2.0) * torch.erfinv(torch.tensor(float(level))).item()
        return [self.mu - zc * self.sig, self.mu + zc * self.sig]


class MixPost:
    """Galaxy-by-galaxy hybrid posterior: `a` where `use_a` is True, `b` otherwise."""

    def __init__(self, use_a: torch.Tensor, a, b) -> None:
        self.use_a = use_a
        self.a = a
        self.b = b

    def mean(self) -> torch.Tensor:
        return torch.where(self.use_a, self.a.mean(), self.b.mean())

    def interval(self, level: float) -> List[torch.Tensor]:
        return [
            torch.where(self.use_a, u, v)
            for u, v in zip(self.a.interval(level), self.b.interval(level))
        ]


def rmse_of(pred: torch.Tensor, truth: torch.Tensor) -> float:
    return (pred - truth).pow(2).mean().sqrt().item()


def coverage(post, truth: torch.Tensor, level: float = 0.68) -> float:
    lo, hi = post.interval(level)
    return ((truth >= lo) & (truth <= hi)).float().mean().item()


def score(
    post,
    truth: torch.Tensor,
    boot: torch.Tensor | None = None,
) -> Tuple[Dict[str, float], torch.Tensor | None]:
    """Compute RMSE, MAE, mean bias, credible-interval coverage, and bootstrap RMSE draws."""
    err = post.mean() - truth
    row: Dict[str, float] = {
        "RMSE (dex)": err.pow(2).mean().sqrt().item(),
        "RMSE +/- (dex)": float("nan"),
        "MAE (dex)": err.abs().mean().item(),
        "Mean bias (dex)": err.mean().item(),
    }
    for lv in LEVELS:
        row[f"cover {round(100 * lv)}%"] = coverage(post, truth, lv)
    rb = None
    if boot is not None:
        rb = (err[boot] ** 2).mean(dim=1).sqrt()
        row["RMSE +/- (dex)"] = rb.std().item()
    return row, rb