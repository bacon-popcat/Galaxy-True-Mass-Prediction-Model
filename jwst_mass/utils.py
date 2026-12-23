"""Reproducibility, logging, plotting defaults, and small numeric helpers."""

from __future__ import annotations

import datetime
import random
from pathlib import Path
from typing import List

import matplotlib
import numpy as np
import seaborn as sns
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_plotting(show_plots: bool = False) -> None:
    """Configure Matplotlib backend and paper-style theme."""
    if not show_plots:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    sns.set_theme(style="ticks", context="talk")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )


def all_to(device: str, *tensors: torch.Tensor) -> List[torch.Tensor]:
    """Move an arbitrary sequence of tensors to `device`."""
    return [t.to(device) for t in tensors]


def to_np(tensor: torch.Tensor) -> np.ndarray:
    """Detach and convert a PyTorch tensor to a NumPy array."""
    return tensor.detach().cpu().numpy()


def robust_sd(values: np.ndarray, min_count: int = 50) -> float:
    """MAD-based robust standard deviation (1.4826 * MAD)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < min_count:
        return float("nan")
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


class RunLogger:
    """Prints to stdout and mirrors every line to `results/run_log_<RUN_TAG>.txt`."""

    def __init__(self, log_path: Path | None = None) -> None:
        self.log_path = log_path
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log(f"\n===== Run started {datetime.datetime.now():%Y-%m-%d %H:%M} =====")

    def log(self, *args, sep: str = " ", end: str = "\n") -> None:
        text = sep.join(str(a) for a in args) + end
        print(text, end="", flush=True)
        if self.log_path is not None:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(text)

    __call__ = log