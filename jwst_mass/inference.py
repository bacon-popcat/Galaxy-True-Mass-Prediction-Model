"""Stage 3 inference: importance sampling fast path, 4-chain PyTorch HMC, PPC, reweighting & OOD."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable, Dict, Tuple

import torch
import torch.nn.functional as F

from jwst_mass.config import (
    HA_FRAC_ERR,
    HA_SIG_FLOOR,
    I_LOGF,
    I_LOGTB,
    I_MASS,
    LN10,
    M_FAST,
    M_HMC,
    M_PIPE,
    M_S1,
    M_S2,
    MASS_SLOPE,
    N_BANDS,
    N_PAR,
    N_WARMUP,
    P_HI,
    P_LO,
    RHAT_TARGET,
    SYS_FRAC,
)
from jwst_mass.models import sample_ensemble, sample_posterior, stage2_ensemble
from jwst_mass.posteriors import GaussPost, MixPost, Post
from jwst_mass.simulator import log_ew_from_lines

# Alternative burst-fraction priors (log-weight relative to uniform-in-log_fburst)
ALT_BURST_PRIORS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "weak bursts favoured (density ~ 1/f_burst)": lambda th: -LN10 * th[..., I_LOGF],
    "strong bursts favoured (density ~ f_burst)": lambda th: LN10 * th[..., I_LOGF],
}


def burst_ssfr(th: torch.Tensor) -> torch.Tensor:
    """log10 of burst mass fraction per Gyr: log10(f_burst / t_burst)."""
    return th[..., I_LOGF] - th[..., I_LOGTB]


def log_prior(theta: torch.Tensor) -> torch.Tensor:
    """Up to a constant: uniform in box times the declining stellar mass function."""
    return -MASS_SLOPE * LN10 * theta[..., I_MASS]


def model_flux_and_var(
    theta: torch.Tensor,
    z: torch.Tensor,
    sig_sky: torch.Tensor,
    mdl: dict,
    sys_frac: float = SYS_FRAC,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Predicted flux and total variance (sky + calibration floor + emulator RMS)."""
    m = 10.0 ** mdl["emu"](theta, z)[..., :N_BANDS]
    var = sig_sky ** 2 + (sys_frac * m) ** 2 + (LN10 * m * mdl["emu_sig"][:N_BANDS]) ** 2
    return m, var


def split_rhat(chains: torch.Tensor) -> torch.Tensor:
    """Split R-hat diagnostic. chains: [G, C, T] -> [G]."""
    half = chains.shape[-1] // 2
    halves = torch.cat([chains[..., :half], chains[..., half : 2 * half]], dim=1)
    w = halves.var(dim=-1, unbiased=True).mean(dim=1)
    b = half * halves.mean(dim=-1).var(dim=1, unbiased=True)
    return torch.sqrt(((half - 1) / half * w + b / half) / w.clamp_min(1e-12))


# ---- Fast path: Importance Sampling ------------------------------------------
@torch.no_grad()
def importance_sample(
    x: torch.Tensor,
    flux: torch.Tensor,
    sig_sky: torch.Tensor,
    avail: torch.Tensor,
    z: torch.Tensor,
    mdl: dict,
    prior_full,
    n_is: int = 1000,
    chunk: int = 200,
    sys_frac: float = SYS_FRAC,
) -> Dict[str, torch.Tensor]:
    """Reweight Stage 1 NPE ensemble draws by the exact emulator likelihood and physical prior."""
    nets = mdl["npe"]
    per = math.ceil(n_is / len(nets))
    th_all, w_all = [], []
    for i in range(0, len(x), chunk):
        sl = slice(i, i + chunk)
        parts, logz = [], []
        for net in nets:
            s, frac = sample_posterior(
                net, prior_full, x[sl], per, oversample=3, chunk=chunk, return_inside=True
            )
            parts.append(s)
            logz.append(torch.log(frac.clamp_min(1e-3)))
        th = torch.cat(parts, dim=1)  # [B, S, P]
        th_t = th.permute(1, 0, 2).contiguous()
        logq = torch.stack(
            [
                net.log_prob(th_t, condition=x[sl]).permute(1, 0) - lz[:, None]
                for net, lz in zip(nets, logz)
            ]
        )
        logq = torch.logsumexp(logq, dim=0) - math.log(len(nets))
        n_b, n_s = th.shape[:2]
        m, var = model_flux_and_var(
            th,
            z[sl].view(n_b, 1, 1).expand(n_b, n_s, 1),
            sig_sky[sl][:, None, :],
            mdl,
            sys_frac=sys_frac,
        )
        w_band = avail[sl].float()[:, None, :]
        loglike = -0.5 * (w_band * ((flux[sl][:, None, :] - m) ** 2 / var + torch.log(var))).sum(dim=-1)
        logw = torch.nan_to_num(loglike + log_prior(th) - logq, nan=-1e30, posinf=-1e30, neginf=-1e30)
        w = torch.exp(logw - logw.max(dim=1, keepdim=True).values)
        w_all.append(w / w.sum(dim=1, keepdim=True))
        th_all.append(th)
    theta, w = torch.cat(th_all), torch.cat(w_all)
    return {"theta": theta, "w": w, "ess": 1.0 / (w ** 2).sum(dim=1)}


# ---- Stage 3: Vectorized 4-Chain PyTorch HMC ---------------------------------
def run_hmc(
    flux_obs: torch.Tensor,
    sig_sky: torch.Tensor,
    avail: torch.Tensor,
    z: torch.Tensor,
    init_theta: torch.Tensor,
    mdl: dict,
    n_chains: int = 4,
    n_warmup: int = N_WARMUP,
    n_samples: int = 300,
    n_leapfrog: int = 20,
    target_accept: float = 0.8,
    seed: int = 0,
    sys_frac: float = SYS_FRAC,
):
    """Hamiltonian Monte Carlo over all 9 physical parameters for G galaxies in parallel."""
    device = flux_obs.device
    lo = torch.tensor(P_LO, device=device)
    hi = torch.tensor(P_HI, device=device)
    span = hi - lo

    g_cpu = torch.Generator().manual_seed(seed)
    rand = lambda *s: torch.rand(*s, generator=g_cpu).to(device)
    randn = lambda *s: torch.randn(*s, generator=g_cpu).to(device)

    g_count = flux_obs.shape[0]
    fo, ss, w_mask = flux_obs[:, None, :], sig_sky[:, None, :], avail.float()[:, None, :]
    zc = z.view(g_count, 1, 1).expand(g_count, n_chains, 1)

    def to_theta(u: torch.Tensor) -> torch.Tensor:
        return lo + span * torch.sigmoid(u)

    def potential(u: torch.Tensor) -> torch.Tensor:
        theta = to_theta(u)
        m, var = model_flux_and_var(theta, zc, ss, mdl, sys_frac=sys_frac)
        nll = 0.5 * (w_mask * ((fo - m) ** 2 / var + torch.log(var))).sum(dim=-1)
        log_jac = (F.logsigmoid(u) + F.logsigmoid(-u)).sum(dim=-1)
        return nll - log_prior(theta) - log_jac

    def potential_and_grad(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u = u.detach().requires_grad_(True)
        with torch.enable_grad():
            u_pot = potential(u)
            (grad,) = torch.autograd.grad(u_pot.sum(), u)
        return u_pot.detach(), grad

    unit = ((init_theta - lo) / span).clamp(0.01, 0.99)
    u_init = torch.logit(unit)
    dev = u_init - u_init.mean(dim=1, keepdim=True)
    cov = dev.transpose(1, 2) @ dev / (u_init.shape[1] - 1)
    diag = torch.diag_embed(torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2) + 1e-3))
    chol, failed = torch.linalg.cholesky_ex(cov + 1e-3 * torch.eye(N_PAR, device=device))
    chol = torch.where((failed > 0).view(-1, 1, 1), diag, chol)
    chol_t = chol.transpose(1, 2)

    pick = torch.randperm(u_init.shape[1], generator=g_cpu)[:n_chains].to(device)
    u = u_init[:, pick].clone()
    u_pot, grad = potential_and_grad(u)
    log_eps = torch.full((g_count, 1, 1), math.log(0.1), device=device)
    trace = torch.empty(g_count, n_chains, n_warmup + n_samples, device=device)
    kept, acc_sum = [], torch.zeros(g_count, device=device)

    for it in range(n_warmup + n_samples):
        eps = torch.exp(log_eps) * (0.8 + 0.4 * rand(1).item())
        p0 = randn(g_count, n_chains, N_PAR)
        p = p0 - 0.5 * eps * (grad @ chol)
        u_new = u
        for step in range(n_leapfrog):
            u_new = u_new + eps * (p @ chol_t)
            u_pot_new, grad_new = potential_and_grad(u_new)
            p = p - (eps if step < n_leapfrog - 1 else 0.5 * eps) * (grad_new @ chol)
        log_ratio = (u_pot + 0.5 * (p0 ** 2).sum(-1)) - (u_pot_new + 0.5 * (p ** 2).sum(-1))
        log_ratio = torch.nan_to_num(log_ratio, nan=-float("inf"), posinf=-float("inf"))
        accept = torch.log(rand(g_count, n_chains)) < log_ratio
        acc_prob = torch.exp(log_ratio.clamp(max=0.0))
        a3 = accept.unsqueeze(-1)
        u = torch.where(a3, u_new, u)
        grad = torch.where(a3, grad_new, grad)
        u_pot = torch.where(accept, u_pot_new, u_pot)
        trace[:, :, it] = to_theta(u)[..., I_MASS]
        if it < n_warmup:
            lr = 2.0 / (it + 10.0) ** 0.6
            log_eps = (
                log_eps + lr * (acc_prob.mean(dim=1).view(g_count, 1, 1) - target_accept)
            ).clamp(-9.0, 1.0)
        else:
            kept.append(to_theta(u))
            acc_sum += accept.float().mean(dim=1)

    samples = torch.stack(kept, dim=2)  # [G, C, T, 9]
    return samples, acc_sum / n_samples, split_rhat(samples[..., I_MASS]), trace


def _stage3_chunk(
    flux: torch.Tensor,
    sig_sky: torch.Tensor,
    avail: torch.Tensor,
    z: torch.Tensor,
    init_theta: torch.Tensor,
    seed: int,
    mdl: dict,
) -> Dict[str, torch.Tensor]:
    """Run HMC on a chunk and automatically rerun unconverged galaxies (R-hat > RHAT_TARGET)."""
    samples, acc, rhat, trace = run_hmc(flux, sig_sky, avail, z, init_theta, mdl, n_warmup=N_WARMUP, seed=seed)
    rhat_first = rhat.clone()
    bad = rhat > RHAT_TARGET
    if bad.any():
        s2, a2, r2, _ = run_hmc(
            flux[bad],
            sig_sky[bad],
            avail[bad],
            z[bad],
            init_theta[bad],
            mdl,
            n_warmup=2 * N_WARMUP,
            n_samples=600,
            seed=seed + 1,
        )
        samples[bad] = s2[:, :, ::2]
        acc[bad], rhat[bad] = a2, r2
    return {
        "theta": samples[:, :, ::2].reshape(samples.shape[0], -1, N_PAR),
        "accept": acc,
        "rhat": rhat,
        "rhat_first": rhat_first,
        "rerun": bad,
        "trace": trace,
    }


def run_stage3(
    flux: torch.Tensor,
    sig_sky: torch.Tensor,
    avail: torch.Tensor,
    z: torch.Tensor,
    init_theta: torch.Tensor,
    seed: int,
    mdl: dict,
    s3_cache_dir: Path | None = None,
    cache: str | None = None,
    chunk: int = 1000,
) -> dict:
    """Run Stage 3 HMC in cached chunks so interrupted runs resume cleanly."""
    device = flux.device
    parts, fresh = [], False
    for ci, i in enumerate(range(0, len(flux), chunk)):
        sl = slice(i, i + chunk)
        fp = flux[sl].double().sum().item()
        path = (s3_cache_dir / f"{cache}_{ci}.pt") if (cache and s3_cache_dir is not None) else None
        part = None
        if path is not None and path.exists():
            part = {k: v.to(device) for k, v in torch.load(path, weights_only=True).items()}
            same = len(part["rhat"]) == len(flux[sl]) and abs(part["fp"].item() - fp) <= 1e-6 * max(1.0, abs(fp))
            part = part if same else None
        if part is None:
            part = _stage3_chunk(flux[sl], sig_sky[sl], avail[sl], z[sl], init_theta[sl], seed + 10 * ci, mdl)
            part["fp"] = torch.tensor([fp], dtype=torch.float64)
            fresh = True
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({k: v.cpu() for k, v in part.items()}, path)
        part.pop("fp")
        parts.append(part)
    out = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    out["fresh"] = fresh
    return out


# ---- Goodness-of-fit, spectroscopic reweighting & OOD detection --------------
@torch.no_grad()
def ppc_pvalue(
    theta: torch.Tensor,
    flux_obs: torch.Tensor,
    sig_sky: torch.Tensor,
    avail: torch.Tensor,
    z: torch.Tensor,
    mdl: dict,
    weights: torch.Tensor | None = None,
    n_draws: int = 200,
    seed: int = 0,
    sys_frac: float = SYS_FRAC,
) -> torch.Tensor:
    """Posterior-predictive p-value per galaxy."""
    device = theta.device
    g_cpu = torch.Generator().manual_seed(seed)
    g_count, n_s = theta.shape[:2]
    if weights is None:
        idx = torch.randint(0, n_s, (g_count, n_draws), generator=g_cpu)
    else:
        idx = torch.multinomial(weights.cpu().double(), n_draws, replacement=True, generator=g_cpu)
    th = torch.gather(theta, 1, idx.to(device)[..., None].expand(-1, -1, theta.shape[-1]))
    m, var = model_flux_and_var(
        th,
        z.view(g_count, 1, 1).expand(g_count, n_draws, 1),
        sig_sky[:, None, :],
        mdl,
        sys_frac=sys_frac,
    )
    w_mask = avail.float()[:, None, :]
    chi_obs = (w_mask * (flux_obs[:, None, :] - m) ** 2 / var).sum(-1)
    chi_rep = (w_mask * torch.randn(m.shape, generator=g_cpu).to(device) ** 2).sum(-1)
    return (chi_rep >= chi_obs).float().mean(dim=1)


@torch.no_grad()
def ha_weights(theta: torch.Tensor, z: torch.Tensor, ha_measured: torch.Tensor, mdl: dict):
    """Importance weights adding a measured H-alpha flux to posterior draws, plus ESS."""
    g_count, n_s = theta.shape[:2]
    m = 10.0 ** mdl["emu"](theta, z.view(g_count, 1, 1).expand(g_count, n_s, 1))[..., N_BANDS]
    var = (HA_FRAC_ERR * m) ** 2 + HA_SIG_FLOOR ** 2 + (LN10 * m * mdl["emu_sig"][N_BANDS]) ** 2
    logw = -0.5 * ((ha_measured[:, None] - m) ** 2 / var + torch.log(var))
    w = torch.exp(logw - logw.max(dim=1, keepdim=True).values)
    w = w / w.sum(dim=1, keepdim=True)
    return w, 1.0 / (w ** 2).sum(dim=1)


@torch.no_grad()
def model_log_ew(theta: torch.Tensor, z: torch.Tensor, mdl: dict, chunk: int = 200) -> torch.Tensor:
    """Predicted log10 observed-frame H-alpha + [NII] equivalent width (Angstrom) per draw. [G, S]."""
    g_count, n_s = theta.shape[:2]
    parts = []
    for i in range(0, g_count, chunk):
        th = theta[i : i + chunk]
        g = th.shape[0]
        out = mdl["emu"](th, z[i : i + chunk].reshape(g, 1, 1).expand(g, n_s, 1))
        parts.append(log_ew_from_lines(out[..., N_BANDS : N_BANDS + 3]))
    return torch.cat(parts)


def ew_loglik(
    theta: torch.Tensor,
    z: torch.Tensor,
    log_ew_meas: torch.Tensor,
    sig_meas: torch.Tensor,
    mdl: dict,
) -> torch.Tensor:
    """Log-likelihood of measured log10 observed-frame H-alpha + [NII] EW. NaN entries receive 0."""
    model = model_log_ew(theta, z, mdl)
    var = sig_meas[:, None] ** 2 + mdl["emu_sig"][N_BANDS] ** 2 + mdl["emu_sig"][N_BANDS + 2] ** 2
    ll = -0.5 * (log_ew_meas[:, None] - model) ** 2 / var
    return torch.where(torch.isfinite(log_ew_meas)[:, None], ll, torch.zeros_like(ll))


@torch.no_grad()
def ew_weights(
    theta: torch.Tensor,
    z: torch.Tensor,
    log_ew_meas: torch.Tensor,
    sig_meas: torch.Tensor,
    mdl: dict,
):
    """Importance weights adding a measured H-alpha + [NII] EW to equal-weight draws, plus ESS."""
    logw = ew_loglik(theta, z, log_ew_meas, sig_meas, mdl)
    w = torch.exp(logw - logw.max(dim=1, keepdim=True).values)
    w = w / w.sum(dim=1, keepdim=True)
    return w, 1.0 / (w ** 2).sum(dim=1)


class OODDetector:
    """5th-nearest-neighbor distance in standardized 19D feature space."""

    def __init__(
        self,
        x_train: torch.Tensor,
        x_val_subset: torch.Tensor,
        x_mean: torch.Tensor,
        x_std: torch.Tensor,
    ):
        self.x_mean = x_mean
        self.x_std = x_std
        self.ref = (x_train - x_mean) / x_std
        self.cut = self.knn_dist(x_val_subset).quantile(0.99)

    @torch.no_grad()
    def knn_dist(self, x: torch.Tensor, k: int = 5, chunk: int = 500) -> torch.Tensor:
        out = []
        for i in range(0, len(x), chunk):
            qv = (x[i : i + chunk] - self.x_mean) / self.x_std
            out.append(torch.cdist(qv, self.ref).topk(k, largest=False).values[:, -1])
        return torch.cat(out)

    @torch.no_grad()
    def is_ood(self, x: torch.Tensor) -> torch.Tensor:
        return self.knn_dist(x) > self.cut


# ---- Full pipeline orchestration helpers -------------------------------------
def _scatter(part: dict, mask: torch.Tensor, n: int) -> dict:
    """Scatter subset tensors indexed by boolean `mask` back into length-`n` arrays."""
    out = {}
    for k, v in part.items():
        if not torch.is_tensor(v):
            out[k] = v
            continue
        full = torch.zeros((n,) + tuple(v.shape[1:]), dtype=v.dtype, device=v.device)
        full[mask] = v
        out[k] = full
    return out


def run_methods(
    x: torch.Tensor,
    flux: torch.Tensor,
    sig_sky: torch.Tensor,
    avail: torch.Tensor,
    z: torch.Tensor,
    mdl: dict,
    prior_full,
    ood_detector: OODDetector,
    seed: int,
    n_is: int = 1000,
    s3_cache_dir: Path | None = None,
    cache: str | None = None,
    hmc_all: bool = True,
    ess_min: float | None = None,
) -> dict:
    """Run Stage 1, Stage 2, fast-path importance sampling, and (conditionally) Stage 3 HMC."""
    device = x.device
    g_count = len(x)
    s1 = sample_ensemble(mdl["npe"], prior_full, x)
    s2 = stage2_ensemble(x, mdl["s2"])
    t0 = time.time()
    isr = importance_sample(x, flux, sig_sky, avail, z, mdl, prior_full=prior_full, n_is=n_is)
    t_is = time.time() - t0
    need = torch.ones(g_count, dtype=torch.bool, device=device) if hmc_all else (isr["ess"] < ess_min)
    ppc = ppc_pvalue(isr["theta"], flux, sig_sky, avail, z, mdl, weights=isr["w"])
    s3, t_hmc, fresh = None, 0.0, False
    if need.any():
        t0 = time.time()
        part = run_stage3(
            flux[need],
            sig_sky[need],
            avail[need],
            z[need],
            s1[need],
            seed,
            mdl=mdl,
            s3_cache_dir=s3_cache_dir,
            cache=cache,
        )
        t_hmc, fresh = time.time() - t0, part.pop("fresh")
        ppc[need] = ppc_pvalue(part["theta"], flux[need], sig_sky[need], avail[need], z[need], mdl)
        s3 = _scatter(part, need, g_count)
    return {
        "s1": s1,
        "s2": s2,
        "isr": isr,
        "s3": s3,
        "hmc_ran": need,
        "ppc": ppc,
        "ood": ood_detector.is_ood(x),
        "t_is": t_is,
        "t_hmc": t_hmc,
        "hmc_fresh": fresh,
    }


def build_posts(res: dict, ess_min: float) -> dict:
    """Build mass posterior objects for all methods from `run_methods` output."""
    is_post = Post(res["isr"]["theta"][:, :, I_MASS], res["isr"]["w"])
    posts = {
        M_S1: Post(res["s1"][:, :, I_MASS]),
        M_S2: GaussPost(res["s2"]["mass_mu"], res["s2"]["mass_sig"]),
        M_FAST: is_post,
    }
    if res["s3"] is None:
        posts[M_PIPE] = is_post
        return posts
    hmc_post = Post(res["s3"]["theta"][:, :, I_MASS])
    if res["hmc_ran"].all():
        posts[M_HMC] = hmc_post
    posts[M_PIPE] = MixPost((res["isr"]["ess"] >= ess_min) | ~res["hmc_ran"], is_post, hmc_post)
    return posts


def _weighted_mean(
    vals: torch.Tensor,
    theta: torch.Tensor,
    w: torch.Tensor,
    reweight: Callable[[torch.Tensor], torch.Tensor] | None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if reweight is not None:
        lw = reweight(theta)
        w = w * torch.exp(lw - lw.max(dim=1, keepdim=True).values)
        w = w / w.sum(dim=1, keepdim=True)
    return (vals * w).sum(dim=1), 1.0 / (w ** 2).sum(dim=1)


def pipeline_mean(
    res: dict,
    fn: Callable[[torch.Tensor], torch.Tensor],
    ess_min: float,
    reweight: Callable[[torch.Tensor], torch.Tensor] | None = None,
    return_ess: bool = False,
):
    """Posterior mean of `fn(theta)` under the routed pipeline (fast path + HMC)."""
    th = res["isr"]["theta"]
    val, ess = _weighted_mean(fn(th), th, res["isr"]["w"], reweight)
    if res["s3"] is not None:
        th3 = res["s3"]["theta"]
        use_hmc = res["hmc_ran"] & (res["isr"]["ess"] < ess_min)
        v3, e3 = _weighted_mean(
            fn(th3),
            th3,
            torch.full(th3.shape[:2], 1.0 / th3.shape[1], device=th3.device),
            reweight,
        )
        val, ess = torch.where(use_hmc, v3, val), torch.where(use_hmc, e3, ess)
    return (val, ess) if return_ess else val


def hmc_mean(
    res: dict,
    fn: Callable[[torch.Tensor], torch.Tensor],
    reweight: Callable[[torch.Tensor], torch.Tensor] | None = None,
    return_ess: bool = False,
):
    """Posterior mean of `fn(theta)` over equal-weight HMC draws (used for all reweightings)."""
    assert res["s3"] is not None and bool(res["hmc_ran"].all()), "hmc_mean requires HMC draws for every galaxy"
    th = res["s3"]["theta"]
    val, ess = _weighted_mean(
        fn(th),
        th,
        torch.full(th.shape[:2], 1.0 / th.shape[1], device=th.device),
        reweight,
    )
    return (val, ess) if return_ess else val


@torch.no_grad()
def band_residuals(
    res: dict,
    flux: torch.Tensor,
    sig_sky: torch.Tensor,
    avail: torch.Tensor,
    z: torch.Tensor,
    ess_min: float,
    mdl: dict,
    chunk: int = 100,
    return_model: bool = False,
):
    """Normalized per-band residuals (observed - posterior-mean model) / sigma. [G, N_BANDS]."""
    g_count = len(flux)
    use_hmc = torch.zeros(g_count, dtype=torch.bool, device=flux.device)
    if res["s3"] is not None:
        use_hmc = res["hmc_ran"] & (res["isr"]["ess"] < ess_min)
    out = torch.empty(g_count, N_BANDS, device=flux.device)
    model = torch.empty(g_count, N_BANDS, device=flux.device)
    for i in range(0, g_count, chunk):
        j = slice(i, i + chunk)
        g = len(flux[j])
        for take_hmc in (False, True):
            if take_hmc and (res["s3"] is None or not use_hmc[j].any()):
                continue
            if not take_hmc and use_hmc[j].all():
                continue
            th = res["s3"]["theta"][j] if take_hmc else res["isr"]["theta"][j]
            n_s = th.shape[1]
            w = torch.full((g, n_s), 1.0 / n_s, device=th.device) if take_hmc else res["isr"]["w"][j]
            m, var = model_flux_and_var(
                th, z[j].view(g, 1, 1).expand(g, n_s, 1), sig_sky[j][:, None, :], mdl
            )
            m_mean, var_mean = (w[..., None] * m).sum(1), (w[..., None] * var).sum(1)
            r = (flux[j] - m_mean) / var_mean.sqrt()
            sel = use_hmc[j] if take_hmc else ~use_hmc[j]
            out[j][sel] = r[sel]
            model[j][sel] = m_mean[sel]
    out = torch.where(avail, out, torch.full_like(out, float("nan")))
    return (out, model) if return_model else out