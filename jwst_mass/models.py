"""Neural network models and checkpointed trainers for Stages 1, 2, and 3."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from jwst_mass.config import (
    I_LOGF,
    N_BANDS,
    N_PAR,
    NPE_HIDDEN,
    NPE_TRANSFORMS,
    P_HI,
    P_LO,
    Z_RANGE,
)
from jwst_mass.utils import set_seed


# ---- Generic early-stopping trainer ------------------------------------------
def fit_with_early_stopping(
    model: nn.Module,
    loss_on: Callable,
    n_train_rows: int,
    max_epochs: int,
    lr: float,
    device: str,
    batch: int = 256,
    patience: int = 25,
) -> Tuple[float, int]:
    """Train with AdamW + cosine annealing and restore the best validation-loss weights."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr / 30)
    best, best_state, stale = float("inf"), None, 0
    last_epoch = 0
    for epoch in range(max_epochs):
        last_epoch = epoch + 1
        model.train()
        perm = torch.randperm(n_train_rows, device=device)
        for i in range(0, n_train_rows, batch):
            opt.zero_grad()
            loss_on(model, "train", perm[i : i + batch]).backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            val = loss_on(model, "val", None).item()
        if val < best - 1e-5:
            best, stale = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return best, last_epoch


# ---- Stage 1: Neural Posterior Estimation (sbi Neural Spline Flow) -----------
def train_or_load_npe(
    theta: torch.Tensor,
    x: torch.Tensor,
    prior,
    tag: str,
    seed: int,
    ckpt_dir: Path,
    run_tag: str,
    max_epochs: int,
    device: str,
    log=print,
):
    """Train an NPE density estimator, or rebuild it from saved state_dict weights."""
    from sbi.inference import NPE
    from sbi.neural_nets import posterior_nn

    ckpt = ckpt_dir / f"{tag}_{run_tag}_seed{seed}.pt"
    build = posterior_nn(model="nsf", hidden_features=NPE_HIDDEN, num_transforms=NPE_TRANSFORMS)
    if ckpt.exists():
        net = build(theta[:512].cpu(), x[:512].cpu())
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        log(f"[{tag} | seed {seed}] loaded {ckpt.name}")
    else:
        set_seed(seed)
        inference = NPE(prior=prior, density_estimator=build, device=device)
        inference.append_simulations(theta, x)
        net = inference.train(
            training_batch_size=min(256, max(32, len(theta) // 4)),
            max_num_epochs=max_epochs,
            show_train_summary=False,
        )
        torch.save(net.state_dict(), ckpt)
        log(f"[{tag} | seed {seed}] trained on {len(theta)} galaxies for {inference.epoch} epochs")
    return net.to(device).eval()


@torch.no_grad()
def sample_posterior(
    net,
    prior,
    x: torch.Tensor,
    n_samples: int = 300,
    oversample: int = 4,
    chunk: int = 250,
    return_inside: bool = False,
):
    """Draw posterior samples for many galaxies: [G, n_samples, n_params], rejecting out-of-box draws."""
    lo, hi = prior.base_dist.low, prior.base_dist.high
    out, frac = [], []
    for i in range(0, len(x), chunk):
        s = net.sample((n_samples * oversample,), condition=x[i : i + chunk]).permute(1, 0, 2)
        inside = ((s >= lo) & (s <= hi)).all(dim=-1)
        order = torch.argsort((~inside).int(), dim=1, stable=True)[:, :n_samples]
        s = torch.gather(s, 1, order.unsqueeze(-1).expand(-1, -1, s.shape[-1]))
        out.append(torch.minimum(torch.maximum(s, lo), hi))
        frac.append(inside.float().mean(dim=1))
    return (torch.cat(out), torch.cat(frac)) if return_inside else torch.cat(out)


def sample_ensemble(nets: list, prior, x: torch.Tensor, n_samples: int = 300) -> torch.Tensor:
    """Pool equal numbers of posterior draws from each seed in an NPE ensemble."""
    per = math.ceil(n_samples / len(nets))
    return torch.cat([sample_posterior(net, prior, x, per) for net in nets], dim=1)


# ---- Stage 2: Direct Heteroscedastic Regression (MassBurstNet) ---------------
class MassBurstNet(nn.Module):
    """Photometry -> stellar mass and burst mass fraction, each with Gaussian uncertainty."""

    def __init__(self, x_mean: torch.Tensor, x_std: torch.Tensor, hidden: int = 128) -> None:
        super().__init__()
        self.register_buffer("x_mean", x_mean)
        self.register_buffer("x_std", x_std)
        d = x_mean.shape[0]
        self.body = nn.Sequential(
            nn.Linear(d, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.head = nn.Linear(hidden, 4)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        o = self.head(self.body((x - self.x_mean) / self.x_std))
        return {
            "mass_mu": 9.0 + o[:, 0],
            "mass_sig": 1e-3 + F.softplus(o[:, 1]),
            "logf_mu": -1.75 + o[:, 2],
            "logf_sig": 1e-3 + F.softplus(o[:, 3]),
        }


def train_or_load_stage2(
    seed: int,
    x_obs: torch.Tensor,
    mstar: torch.Tensor,
    theta_full: torch.Tensor,
    idx_val: slice,
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    n_train: int,
    ckpt_dir: Path,
    run_tag: str,
    max_epochs: int,
    device: str,
    n_rows: int | None = None,
    tag: str = "stage2_massburst",
    log=print,
) -> MassBurstNet:
    """Train or load one Stage 2 MassBurstNet checkpoint."""
    n = n_rows or n_train

    def _nll(mu, sig, y):
        return F.gaussian_nll_loss(mu, y, sig ** 2)

    def loss_on(model, split, rows):
        sl = slice(0, n) if split == "train" else idx_val
        x, m, lf = x_obs[sl], mstar[sl], theta_full[sl, I_LOGF]
        if rows is not None:
            x, m, lf = x[rows], m[rows], lf[rows]
        out = model(x)
        return _nll(out["mass_mu"], out["mass_sig"], m) + _nll(out["logf_mu"], out["logf_sig"], lf)

    set_seed(seed)
    model = MassBurstNet(x_mean, x_std).to(device)
    ckpt = ckpt_dir / f"{tag}_{run_tag}_seed{seed}.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        model.eval()
        log(f"[{tag} | seed {seed}] loaded {ckpt.name}")
    else:
        best, n_ep = fit_with_early_stopping(model, loss_on, n, max_epochs, lr=2e-3, device=device)
        torch.save(model.state_dict(), ckpt)
        log(f"[{tag} | seed {seed}] trained on {n} galaxies: best validation NLL {best:.3f} after {n_ep} epochs")
    return model


@torch.no_grad()
def stage2_ensemble(x: torch.Tensor, models: List[MassBurstNet]) -> Dict[str, torch.Tensor]:
    """Combine Stage 2 ensemble members: mean of means, total variance = mean var + epistemic var."""
    outs = [m(x) for m in models]
    res: Dict[str, torch.Tensor] = {}
    for key in ("mass", "logf"):
        mu = torch.stack([o[f"{key}_mu"] for o in outs])
        var = torch.stack([o[f"{key}_sig"] ** 2 for o in outs])
        res[f"{key}_mu"] = mu.mean(0)
        res[f"{key}_sig"] = torch.sqrt(var.mean(0) + mu.var(0, unbiased=False))
    return res


# ---- Stage 3: Differentiable SED Emulator ------------------------------------
class SEDEmulator(nn.Module):
    """Differentiable surrogate for bursty Bagpipes photometry and H-alpha / [NII] / continuum."""

    def __init__(self, hidden: int = 160, depth: int = 3) -> None:
        super().__init__()
        self.register_buffer("lo", torch.tensor(P_LO[1:] + [Z_RANGE[0]]))
        self.register_buffer("hi", torch.tensor(P_HI[1:] + [Z_RANGE[1]]))
        layers: List[nn.Module] = []
        d = N_PAR
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, N_BANDS + 3))
        self.net = nn.Sequential(*layers)

    def forward(self, theta: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([theta[..., 1:], z], dim=-1)
        u = 2.0 * (inp - self.lo) / (self.hi - self.lo) - 1.0
        return (theta[..., :1] - 10.0) + self.net(u)


def train_or_load_emulator(
    tag: str,
    train_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    val_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ckpt_dir: Path,
    run_tag: str,
    max_epochs: int,
    device: str,
) -> Tuple[SEDEmulator, torch.Tensor]:
    """Train or load the Stage 3 SED emulator and return (model, per-output validation RMS error)."""

    def loss_on(model, split, rows):
        th, zz, y = train_data if split == "train" else val_data
        if rows is not None:
            th, zz, y = th[rows], zz[rows], y[rows]
        return F.mse_loss(model(th, zz), y)

    set_seed(42)
    emu = SEDEmulator().to(device)
    ckpt = ckpt_dir / f"{tag}_{run_tag}.pt"
    if ckpt.exists():
        emu.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        emu.eval()
    else:
        fit_with_early_stopping(
            emu, loss_on, len(train_data[0]), max_epochs, lr=2e-3, device=device, batch=512, patience=60
        )
        torch.save(emu.state_dict(), ckpt)
    for p in emu.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        sig = (emu(*val_data[:2]) - val_data[2]).pow(2).mean(0).sqrt()
    return emu, sig