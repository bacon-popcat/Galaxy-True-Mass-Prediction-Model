"""NIRCam filter preparation, Bagpipes SED simulation, noise model, and dataset assembly."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm.auto import tqdm

from jwst_mass.config import (
    BAGPIPES_VARIANTS,
    BAND_JITTER,
    BANDS,
    CORE_IDX,
    DEPTH_RANGE,
    DETECT_MIN_BANDS,
    DETECT_SNR,
    EW_FLOOR_DEX,
    EW_MIN_SN,
    EXTRA_IDX,
    F090W_ZMAX,
    HA_FRAC_ERR,
    HA_SIG_FLOOR,
    I_F090,
    I_F444,
    LN10,
    MASS_SLOPE,
    N_BANDS,
    P_HI,
    P_LO,
    P_MISSING_EXTRA,
    SIG_REF,
    SYS_FRAC,
    T_BC,
    Z_CENTER,
    Z_HALF,
    Z_RANGE,
)


def prepare_nircam_filters(filters_dir: Path) -> Tuple[List[str], np.ndarray]:
    """Write JWST NIRCam throughput curves from sedpy and return paths & effective wavelengths (um)."""
    from sedpy import observate

    filters_dir = Path(filters_dir)
    filters_dir.mkdir(parents=True, exist_ok=True)
    filter_paths: List[str] = []
    band_wave_um: List[float] = []
    for band in BANDS:
        filt = observate.Filter(f"jwst_{band}")
        path = filters_dir / f"jwst_{band}.txt"
        if not path.exists():
            np.savetxt(path, np.column_stack([filt.wavelength, filt.transmission]))
        filter_paths.append(str(path))
        band_wave_um.append(float(filt.wave_effective) / 1e4)
    return filter_paths, np.array(band_wave_um, dtype=float)


def add_agn(
    flux_star: torch.Tensor,
    frac: torch.Tensor,
    slope: float,
    band_wave_um: np.ndarray,
) -> torch.Tensor:
    """Add an AGN power law (F_nu ~ lambda^slope) carrying `frac` times stellar F444W flux at F444W."""
    lam = torch.tensor(
        band_wave_um / band_wave_um[I_F444], dtype=torch.float32, device=flux_star.device
    )
    return flux_star + frac[:, None] * flux_star[:, [I_F444]] * (lam ** slope)


def _bagpipes_components(shape, z: float, burst: bool, variant: str | None = None) -> dict:
    """Build Bagpipes model dictionary at reference mass formed = 1e10 M_sun. shape = PARAMS[1:]."""
    age, av, logf, logtb, logz, logtau, logu, delta = (float(v) for v in shape)
    zmet = 10.0 ** logz
    f = 10.0 ** logf if burst else 0.0
    comp = {
        "redshift": float(z),
        "t_bc": T_BC,
        "exponential": {
            "massformed": 10.0 + math.log10(1.0 - f),
            "age": age,
            "tau": 10.0 ** logtau,
            "metallicity": zmet,
        },
        "dust": {"type": "Salim", "Av": av, "delta": delta, "B": 0.0},
        "nebular": {"logU": logu},
    }
    if burst:
        comp["constant"] = {
            "massformed": 10.0 + logf,
            "age_max": 10.0 ** logtb,
            "age_min": 0.0,
            "metallicity": zmet,
        }
    if variant == "two_bursts":
        hi = min(0.15, age)
        comp["constant2"] = {
            "massformed": 10.0 + math.log10(0.25),
            "age_max": hi,
            "age_min": min(0.05, 0.5 * hi),
            "metallicity": zmet,
        }
    if variant == "birth_cloud_dust":
        comp["dust"]["eta"] = 3.0
    return comp


class ShapeSimulator:
    """Runs Bagpipes at reference mass formed = 1e10 M_sun.

    Broadband flux, line flux, and surviving stellar mass all scale linearly with mass formed,
    so one call gives the SED shape and any stellar mass is an exact shift in log10 space.
    """

    def __init__(self, filter_paths: List[str]) -> None:
        self.filter_paths = filter_paths
        self.models: dict = {}
        self.line_keys: List[str] | None = None
        self.cont_pix: np.ndarray | None = None

    def run(self, shape, z: float, burst: bool, variant: str | None = None):
        import bagpipes as pipes

        key = (burst, variant if variant in BAGPIPES_VARIANTS else None)
        comp = _bagpipes_components(shape, z, burst, key[1])
        if key not in self.models:
            self.models[key] = pipes.model_galaxy(comp, filt_list=self.filter_paths, phot_units="mujy")
            if self.line_keys is None:
                lf = self.models[key].line_fluxes
                self.line_keys = [next(k for k in lf if tag in k) for tag in ("6562", "6548", "6583")]
                wav = self.models[key].wavelengths  # rest-frame Angstrom
                self.cont_pix = ((wav > 6400) & (wav < 6510)) | ((wav > 6620) & (wav < 6700))
        m = self.models[key]
        m.update(comp)
        ha = m.line_fluxes[self.line_keys[0]]
        nii = m.line_fluxes[self.line_keys[1]] + m.line_fluxes[self.line_keys[2]]
        cont = np.median(m.spectrum_full[self.cont_pix])  # erg/s/cm^2/A, observed frame
        lines = np.log10([ha / 1e-18, nii / 1e-18, cont / 1e-20])
        return np.log10(m.photometry), float(m.sfh.stellar_mass), lines


def draw_shapes(rng: np.random.Generator, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Uniform draws of the 8 shape parameters and redshift."""
    lo, hi = np.array(P_LO[1:]), np.array(P_HI[1:])
    return lo + (hi - lo) * rng.random((n, len(lo))), rng.uniform(*Z_RANGE, n)


def simulate_shapes(
    sim: ShapeSimulator,
    rng: np.random.Generator,
    n: int,
    with_host: bool,
    desc: str,
    variant: str | None = None,
    log=print,
) -> Dict[str, torch.Tensor]:
    """Simulate `n` galaxies with finite photometry; non-finite draws are counted and replaced."""
    keys = ["shape", "z", "lf_t", "ms_t", "ln_t"] + (["lf_h", "ms_h"] if with_host else [])
    cols: Dict[str, list] = {k: [] for k in keys}
    n_failed = 0
    pbar = tqdm(total=n, desc=desc)
    while len(cols["z"]) < n:
        shapes, zs = draw_shapes(rng, n - len(cols["z"]))
        for shape, z in zip(shapes, zs):
            row = {"shape": shape, "z": z}
            row["lf_t"], row["ms_t"], row["ln_t"] = sim.run(shape, z, True, variant)
            if with_host:
                row["lf_h"], row["ms_h"], _ = sim.run(shape, z, False)
            if not all(np.all(np.isfinite(v)) for v in row.values()):
                n_failed += 1
                continue
            for k in keys:
                cols[k].append(row[k])
            pbar.update(1)
    pbar.close()
    log(f"{desc}: {n} galaxies ({n_failed} rejected for non-finite photometry)")
    return {k: torch.tensor(np.array(v), dtype=torch.float32) for k, v in cols.items()}


def load_or_simulate_shapes(
    sim_path: Path,
    filter_paths: List[str],
    n_sim: int,
    n_emu_extra: int,
    log=print,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Load cached Bagpipes shapes or run simulations and save to disk."""
    if sim_path.exists():
        cache = torch.load(sim_path, weights_only=True)
        raw, raw_emu = cache["main"], cache["emu"]
        log(f"Loaded {len(raw['z'])} + {len(raw_emu['z'])} cached simulations from {sim_path.name}")
        return raw, raw_emu

    rng = np.random.default_rng(42)
    sim = ShapeSimulator(filter_paths)
    raw = simulate_shapes(
        sim, rng, n_sim, True, "Bagpipes: training, validation and test galaxies", log=log
    )
    raw_emu = simulate_shapes(
        sim, rng, n_emu_extra, False, "Bagpipes: extra emulator galaxies", log=log
    )
    torch.save({"main": raw, "emu": raw_emu}, sim_path)
    return raw, raw_emu


# ---- Noise, detection, features & dataset assembly ---------------------------
def draw_noise(n: int, g: torch.Generator, z: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Draw per-galaxy depth, per-band jitter, and optional-band availability mask."""
    depth = DEPTH_RANGE[0] + (DEPTH_RANGE[1] - DEPTH_RANGE[0]) * torch.rand(n, 1, generator=g)
    band_depth = depth + BAND_JITTER * (2.0 * torch.rand(n, N_BANDS, generator=g) - 1.0)
    sig_sky = 3631e6 * 10.0 ** (-0.4 * band_depth) / 5.0
    avail = torch.ones(n, N_BANDS, dtype=torch.bool)
    avail[:, EXTRA_IDX] = torch.rand(n, len(EXTRA_IDX), generator=g) >= P_MISSING_EXTRA
    if z is not None:
        avail[:, I_F090] &= z <= F090W_ZMAX
    return sig_sky, avail


def total_sigma(flux: torch.Tensor, sig_sky: torch.Tensor, sys_frac: float = SYS_FRAC) -> torch.Tensor:
    """Combine sky noise and multiplicative calibration floor in quadrature."""
    return torch.sqrt(sig_sky ** 2 + (sys_frac * flux.clamp_min(0.0)) ** 2)


def observe(log_flux: torch.Tensor, sig_sky: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Sample noisy linear NIRCam fluxes (micro-Jy) from log10 true fluxes."""
    flux = 10.0 ** log_flux
    return flux + total_sigma(flux, sig_sky) * torch.randn(flux.shape, generator=g)


def detected(flux_obs: torch.Tensor, sig_sky: torch.Tensor) -> torch.Tensor:
    """Selection criterion on observed fluxes only: >= DETECT_MIN_BANDS core bands at S/N >= DETECT_SNR."""
    return ((flux_obs / sig_sky)[:, CORE_IDX] >= DETECT_SNR).sum(dim=1) >= DETECT_MIN_BANDS


def sample_log_mass(n: int, g: torch.Generator) -> torch.Tensor:
    """Sample log10(M*/M_sun) from dN/dlogM ~ M^-MASS_SLOPE truncated to [P_LO[0], P_HI[0]]."""
    b, lo, hi = MASS_SLOPE * LN10, P_LO[0], P_HI[0]
    u = torch.rand(n, generator=g)
    return lo - torch.log(1.0 - u * (1.0 - math.exp(-b * (hi - lo)))) / b


def to_features(
    flux_obs: torch.Tensor,
    sig_sky: torch.Tensor,
    avail: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """Build 19D network features: asinh fluxes, log10 sky noise, missing-band flags, normalized z."""
    a = avail.float()
    feat = torch.asinh(flux_obs / (2.0 * SIG_REF)) * a
    lsig = torch.log10(sig_sky / SIG_REF) * a
    missing = 1.0 - a[:, EXTRA_IDX]
    return torch.cat([feat, lsig, missing, ((z - Z_CENTER) / Z_HALF)[:, None]], dim=1)


def build_observed(
    lf_ref: torch.Tensor,
    ms_ref: torch.Tensor,
    z_ref: torch.Tensor,
    pool: Tuple[int, int],
    n_target: int,
    g: torch.Generator,
) -> Tuple[Dict[str, torch.Tensor], float]:
    """Draw (shape, mass, noise) jointly from rows `pool[0]:pool[1]` and keep detected galaxies."""
    kept, n_drawn, n_kept = [], 0, 0
    while n_kept < n_target:
        m = max(3 * (n_target - n_kept), 512)
        idx = torch.randint(pool[0], pool[1], (m,), generator=g)
        mass = sample_log_mass(m, g)
        log_flux = lf_ref[idx] + (mass - ms_ref[idx])[:, None]
        sig, avail = draw_noise(m, g, z_ref[idx])
        f_obs = observe(log_flux, sig, g)
        ok = torch.nonzero(detected(f_obs, sig)).squeeze(1)[: n_target - n_kept]
        filled = len(ok) == n_target - n_kept
        n_drawn += int(ok[-1]) + 1 if (filled and len(ok)) else m
        n_kept += len(ok)
        kept.append(
            {
                "idx": idx[ok],
                "mstar": mass[ok],
                "sig": sig[ok],
                "avail": avail[ok],
                "F": f_obs[ok],
                "logF": log_flux[ok],
            }
        )
    return {k: torch.cat([r[k] for r in kept]) for k in kept[0]}, n_kept / n_drawn


def log_ew_from_lines(ln: torch.Tensor) -> torch.Tensor:
    """log10 observed-frame H-alpha + [NII] equivalent width (Angstrom) from [log Ha, log NII, log cont]."""
    return torch.log10(10.0 ** ln[..., 0] + 10.0 ** ln[..., 1]) - ln[..., 2] + 2.0


def emu_rows(raw_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Format Bagpipes shapes into emulator training rows at log10(M*) = 10."""
    th = torch.cat([torch.full((len(raw_dict["z"]), 1), 10.0), raw_dict["shape"]], dim=1)
    y = torch.cat([raw_dict["lf_t"], raw_dict["ln_t"]], dim=1) - (raw_dict["ms_t"] - 10.0)[:, None]
    return th, raw_dict["z"][:, None], y


def assemble_datasets(raw: Dict[str, torch.Tensor], seed: int = 42) -> dict:
    """Deterministically build train/val/test bursty and smooth datasets from cached Bagpipes shapes."""
    gen = torch.Generator().manual_seed(seed)
    n_total = len(raw["z"])
    n_train, n_val = int(0.70 * n_total), int(0.15 * n_total)
    n_test = n_total - n_train - n_val
    pools = [(0, n_train), (n_train, n_train + n_val), (n_train + n_val, n_total)]

    def _assemble(lf_ref: torch.Tensor, ms_ref: torch.Tensor):
        parts, accs = [], []
        for pool in pools:
            d, a = build_observed(lf_ref, ms_ref, raw["z"], pool, pool[1] - pool[0], gen)
            parts.append(d)
            accs.append(a)
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}, float(np.mean(accs))

    # (a) Bursty galaxies
    obs_b, acc_b = _assemble(raw["lf_t"], raw["ms_t"])
    ib = obs_b["idx"]
    mstar = obs_b["mstar"]
    f_obs, sig_obs, avail_obs, logf_true = obs_b["F"], obs_b["sig"], obs_b["avail"], obs_b["logF"]
    zgal = raw["z"][ib]
    theta_full = torch.cat([mstar[:, None], raw["shape"][ib]], dim=1)
    x_obs = to_features(f_obs, sig_obs, avail_obs, zgal)
    excess_true = (
        raw["lf_t"][ib] - raw["lf_h"][ib] - torch.log10(1.0 - 10.0 ** raw["shape"][ib, 2])[:, None]
    )

    ha_true = 10.0 ** (raw["ln_t"][ib, 0] + (mstar - raw["ms_t"][ib]))
    ha_noise_sd = torch.sqrt((HA_FRAC_ERR * ha_true) ** 2 + HA_SIG_FLOOR ** 2)
    ha_obs = ha_true + ha_noise_sd * torch.randn(n_total, generator=gen)

    log_ew_true = log_ew_from_lines(raw["ln_t"][ib])
    ew_sig = torch.sqrt(
        (HA_FRAC_ERR ** 2 + (HA_SIG_FLOOR / ha_true) ** 2) / LN10 ** 2 + EW_FLOOR_DEX ** 2
    )
    log_ew_obs = log_ew_true + ew_sig * torch.randn(n_total, generator=gen)
    ha_detected = ha_obs / ha_noise_sd >= EW_MIN_SN
    log_ew_obs = torch.where(ha_detected, log_ew_obs, torch.full_like(log_ew_obs, float("nan")))

    # (b) Smooth galaxies (same hosts, no burst)
    obs_s, acc_s = _assemble(raw["lf_h"], raw["ms_h"])
    isx = obs_s["idx"]
    theta_smooth = torch.cat(
        [obs_s["mstar"][:, None], raw["shape"][isx][:, [0, 1, 4, 5, 6, 7]]], dim=1
    )
    x_obs_s = to_features(obs_s["F"], obs_s["sig"], obs_s["avail"], raw["z"][isx])

    return {
        "N": n_total,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "idx_train": slice(0, n_train),
        "idx_val": slice(n_train, n_train + n_val),
        "idx_test": slice(n_train + n_val, n_total),
        "acc_b": acc_b,
        "acc_s": acc_s,
        "theta_full": theta_full,
        "theta_smooth": theta_smooth,
        "x_obs": x_obs,
        "x_obs_s": x_obs_s,
        "F_obs": f_obs,
        "sig_obs": sig_obs,
        "avail_obs": avail_obs,
        "zgal": zgal,
        "mstar": mstar,
        "logF_true": logf_true,
        "excess_true": excess_true,
        "ha_true": ha_true,
        "ha_obs": ha_obs,
        "log_ew_obs": log_ew_obs,
        "ew_sig": ew_sig,
        "log_ew_true": log_ew_true,
        "ha_detected": ha_detected,
    }