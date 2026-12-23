#!/usr/bin/env python3
"""End-to-end CLI for the three-stage burst-aware JWST stellar-mass pipeline (revision 9)."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sbi.utils import BoxUniform
from scipy.stats import spearmanr

# Allow running directly as `python scripts/run_pipeline.py` from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jwst_mass.config import (
    BANDS,
    CORE_IDX,
    ERR_SCALE_RANGE,
    EW_MIN_SN,
    EW_UNKNOWN_SIG_DEX,
    I_F444,
    I_LOGF,
    I_MASS,
    LC_METHODS,
    M_EW,
    M_FAST,
    M_HA,
    M_HMC,
    M_PIPE,
    M_S1,
    M_S2,
    M_SMOOTH,
    METHODS,
    N_BANDS,
    N_PAR,
    OOD_METHODS,
    OOD_VARIANTS,
    P_HI,
    P_LO,
    PARAMS,
    RESID_COLS,
    RHAT_TARGET,
    SMOOTH_IDX,
    SYS_FRAC,
    RunConfig,
)
from jwst_mass.dja import build_dja_catalog, load_real_catalog
from jwst_mass.inference import (
    ALT_BURST_PRIORS,
    OODDetector,
    band_residuals,
    build_posts,
    burst_ssfr,
    ew_loglik,
    ew_weights,
    ha_weights,
    hmc_mean,
    model_log_ew,
    pipeline_mean,
    ppc_pvalue,
    run_methods,
)
from jwst_mass.models import (
    sample_ensemble,
    stage2_ensemble,
    train_or_load_emulator,
    train_or_load_npe,
    train_or_load_stage2,
)
from jwst_mass.plotting import (
    plot_burst_physics_and_bias,
    plot_learning_curve,
    plot_pipeline_diagnostics,
    plot_real_galaxies,
    plot_unseen_physics,
)
from jwst_mass.posteriors import Post, coverage, rmse_of, score
from jwst_mass.simulator import (
    ShapeSimulator,
    add_agn,
    assemble_datasets,
    build_observed,
    emu_rows,
    load_or_simulate_shapes,
    prepare_nircam_filters,
    simulate_shapes,
    to_features,
)
from jwst_mass.utils import RunLogger, all_to, configure_plotting, robust_sd, set_seed, to_np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the burst-aware JWST NIRCam stellar-mass pipeline (v9)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./outputs"),
        help="Directory for data/checkpoints/results.",
    )
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Run a small N=3000, 1-seed smoke test.",
    )
    parser.add_argument(
        "--n-sim",
        type=int,
        default=None,
        help="Override primary simulation count (default: 50000 or 3000).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Random seeds for ensembles.")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="PyTorch compute device.",
    )
    parser.add_argument(
        "--run-learning-curve",
        action="store_true",
        help="Run the training-size learning curve experiment.",
    )
    parser.add_argument("--skip-ood", action="store_true", help="Skip the 4 unseen-physics stress tests.")
    parser.add_argument("--skip-real", action="store_true", help="Skip real JWST galaxy analysis.")
    parser.add_argument(
        "--catalog-csv",
        type=Path,
        default=None,
        help="Custom real-galaxy CSV (disables automatic DJA download).",
    )
    parser.add_argument("--no-dja", action="store_true", help="Disable automatic DJA v4.4 download.")
    parser.add_argument(
        "--include-lensed",
        action="store_true",
        help="Keep lensing-cluster fields when filtering DJA.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display plots interactively in addition to saving PNGs.",
    )
    return parser.parse_args()


def run_ood_stress_tests(
    cfg: RunConfig,
    filter_paths: list[str],
    band_wave_um: np.ndarray,
    main_mdl: dict,
    prior_full,
    ood_detector: OODDetector,
    ess_min: float,
    res_te: dict,
    m_te: torch.Tensor,
    device: str,
    log: RunLogger,
) -> None:
    """Evaluate all methods on four unseen-physics test sets (Cell 7)."""
    ood_path = cfg.data_dir / f"ood_sims_{cfg.run_tag}_r2.pt"
    if ood_path.exists():
        ood_raw = torch.load(ood_path, weights_only=True)
    else:
        rng = np.random.default_rng(7)
        sim = ShapeSimulator(filter_paths)
        ood_raw = {}
        for name in OOD_VARIANTS:
            r = simulate_shapes(sim, rng, cfg.n_ood, False, f"Bagpipes: {name}", variant=name, log=log)
            if name.startswith("agn_"):
                frac = torch.tensor(rng.uniform(0.3, 1.0, cfg.n_ood), dtype=torch.float32)
                slope = 2.0 if name == "agn_power_law" else 3.0
                r["lf_t"] = torch.log10(add_agn(10.0 ** r["lf_t"], frac, slope, band_wave_um))
            ood_raw[name] = r
        torch.save(ood_raw, ood_path)

    def ood_row(label: str, res: dict, truth: torch.Tensor) -> dict:
        p = build_posts(res, ess_min)
        row = {"Test set": label}
        for name in OOD_METHODS:
            short = name.split(":")[0]
            row[f"{short} RMSE"] = rmse_of(p[name].mean(), truth)
            row[f"{short} bias"] = (p[name].mean() - truth).mean().item()
        row["Stage 3 cover 68%"] = coverage(p[M_HMC], truth)
        row["poor fit (p<0.01) %"] = 100.0 * (res["ppc"] < 0.01).float().mean().item()
        row["outside range %"] = 100.0 * res["ood"].float().mean().item()
        row["median ESS"] = res["isr"]["ess"].median().item()
        return row

    ood_rows = [ood_row("Training physics (test set)", res_te, m_te)]
    g_ood = torch.Generator().manual_seed(7)
    for name in OOD_VARIANTS:
        r = ood_raw[name]
        d, _ = build_observed(r["lf_t"], r["ms_t"], r["z"], (0, cfg.n_ood), cfg.n_ood, g_ood)
        z_o = r["z"][d["idx"]]
        x_o, f_o, sig_o, av_o, z_o, m_o = all_to(
            device,
            to_features(d["F"], d["sig"], d["avail"], z_o),
            d["F"],
            d["sig"],
            d["avail"],
            z_o,
            d["mstar"],
        )
        set_seed(cfg.seeds[0])
        res_o = run_methods(
            x_o,
            f_o,
            sig_o,
            av_o,
            z_o,
            mdl=main_mdl,
            prior_full=prior_full,
            ood_detector=ood_detector,
            seed=11,
            n_is=cfg.n_is,
            s3_cache_dir=cfg.s3_cache_dir,
            cache=f"ood_{name}{cfg.n_ood}_r2",
        )
        ood_rows.append(ood_row(name, res_o, m_o))

    df_ood = pd.DataFrame(ood_rows)
    df_ood.to_csv(cfg.res_dir / f"unseen_physics_{cfg.run_tag}.csv", index=False)
    log("=== PHYSICS THE METHODS NEVER SAW ===")
    for name, desc in OOD_VARIANTS.items():
        log(f"   {name}: {desc}")
    log(df_ood.round(3).to_string(index=False))
    plot_unseen_physics(
        df_ood, cfg.res_dir / f"fig4_unseen_physics_{cfg.run_tag}.png", show=cfg.show_plots
    )


def run_learning_curve_experiment(
    cfg: RunConfig,
    ds: dict,
    th_m: torch.Tensor,
    z_m: torch.Tensor,
    y_m: torch.Tensor,
    th_e: torch.Tensor,
    z_e: torch.Tensor,
    y_e: torch.Tensor,
    emu_val: tuple,
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    prior_full,
    ood_detector: OODDetector,
    ess_min: float,
    posts: dict,
    x_te: torch.Tensor,
    f_te: torch.Tensor,
    sig_te: torch.Tensor,
    av_te: torch.Tensor,
    z_te: torch.Tensor,
    m_te: torch.Tensor,
    device: str,
    log: RunLogger,
) -> None:
    """Retrain all three stages on fractions of the training set (Cell 8)."""
    lc_test_n = min(cfg.lc_test_max, ds["n_test"])
    lc = slice(0, lc_test_n)
    boot_lc = torch.randint(0, lc_test_n, (300, lc_test_n), generator=torch.Generator().manual_seed(0)).to(
        device
    )
    lc_rows = []

    def lc_record(n_gal: int, preds: dict) -> None:
        for name in LC_METHODS:
            err = preds[name] - m_te[lc]
            lc_rows.append(
                {
                    "Training galaxies": n_gal,
                    "Method": name,
                    "RMSE (dex)": err.pow(2).mean().sqrt().item(),
                    "RMSE +/- (dex)": (err[boot_lc] ** 2).mean(dim=1).sqrt().std().item(),
                }
            )

    for frac in cfg.lc_fractions:
        n = int(frac * ds["n_train"])
        n_extra = int(round(frac * len(th_e)))
        emu_n, sig_n = train_or_load_emulator(
            f"stage3_sed_emulator_lc{n}",
            (
                torch.cat([th_m[:n], th_e[:n_extra]]),
                torch.cat([z_m[:n], z_e[:n_extra]]),
                torch.cat([y_m[:n], y_e[:n_extra]]),
            ),
            emu_val,
            cfg.ckpt_dir,
            cfg.run_tag,
            cfg.emu_max_epochs,
            device,
        )
        mdl_n = {
            "npe": [
                train_or_load_npe(
                    ds["theta_full"][:n],
                    ds["x_obs"][:n],
                    prior_full,
                    f"npe_burst_lc{n}",
                    s,
                    cfg.ckpt_dir,
                    cfg.run_tag,
                    cfg.npe_max_epochs,
                    device,
                    log=log,
                )
                for s in cfg.seeds
            ],
            "s2": [
                train_or_load_stage2(
                    s,
                    ds["x_obs"],
                    ds["mstar"],
                    ds["theta_full"],
                    ds["idx_val"],
                    x_mean,
                    x_std,
                    ds["n_train"],
                    cfg.ckpt_dir,
                    cfg.run_tag,
                    cfg.s2_max_epochs,
                    device,
                    n_rows=n,
                    tag=f"stage2_massburst_lc{n}",
                    log=log,
                )
                for s in cfg.seeds
            ],
            "emu": emu_n,
            "emu_sig": sig_n,
        }
        set_seed(cfg.seeds[0])
        res_n = run_methods(
            x_te[lc],
            f_te[lc],
            sig_te[lc],
            av_te[lc],
            z_te[lc],
            mdl=mdl_n,
            prior_full=prior_full,
            ood_detector=ood_detector,
            seed=21,
            n_is=cfg.n_is,
            s3_cache_dir=cfg.s3_cache_dir,
            cache=f"lc{n}_{lc_test_n}",
        )
        p_n = build_posts(res_n, ess_min)
        lc_record(n, {name: p_n[name].mean() for name in LC_METHODS})

    lc_record(ds["n_train"], {name: posts[name].mean()[lc] for name in LC_METHODS})
    df_lc = pd.DataFrame(lc_rows)
    df_lc.to_csv(cfg.res_dir / f"learning_curve_{cfg.run_tag}.csv", index=False)
    log(f"=== LEARNING CURVE (first {lc_test_n} test galaxies) ===")
    log(
        df_lc.pivot(index="Training galaxies", columns="Method", values="RMSE (dex)")[LC_METHODS]
        .round(4)
        .to_string()
    )
    plot_learning_curve(
        df_lc, lc_test_n, cfg.res_dir / f"fig5_learning_curve_{cfg.run_tag}.png", show=cfg.show_plots
    )


def run_real_galaxy_analysis(
    cfg: RunConfig,
    ds: dict,
    ens_smooth: list,
    prior_smooth,
    prior_full,
    main_mdl: dict,
    ood_detector: OODDetector,
    ess_min: float,
    res_te: dict,
    posts_te: dict,
    f_te: torch.Tensor,
    sig_te: torch.Tensor,
    av_te: torch.Tensor,
    z_te: torch.Tensor,
    m_te: torch.Tensor,
    sim_rho: float,
    sim_rho_flux: float,
    device: str,
    log: RunLogger,
) -> None:
    """Run inference, calibration checks, burst-prior tests, and H-alpha EW reweighting on real JWST data (Cell 9)."""
    catalog_csv = cfg.real_catalog_csv
    if catalog_csv is None and cfg.use_dja:
        dja_path = cfg.data_dir / "dja_z5to7_8band_sample_v9.csv"
        if not dja_path.exists():
            build_dja_catalog(
                dja_path,
                cfg.data_dir,
                max_match_arcsec=cfg.max_match_arcsec,
                exclude_lensed=cfg.exclude_lensed,
                log=log,
            )
        catalog_csv = dja_path

    if catalog_csv is None or not catalog_csv.exists():
        log("No real catalog supplied; skipping real-galaxy analysis.")
        return

    real = load_real_catalog(catalog_csv, device=device, log=log)
    cat = real["cat"]
    fv, ev, av_np = real["Fv"], real["Ev"], real["av_np"]
    f_real, e_real, av_real, z_real = real["F_real"], real["E_real"], real["av_real"], real["z_real"]

    # ---- Catalog-error scaling check -----------------------------------------
    rs_sim_t, mod_sim = band_residuals(res_te, f_te, sig_te, av_te, z_te, ess_min, main_mdl, return_model=True)
    sky_sim = to_np((sig_te > 2.0 * SYS_FRAC * mod_sim) & av_te)
    rs_sim = to_np(rs_sim_t)

    err_scale = 1.0
    k_first = np.full(N_BANDS, np.nan)
    rs_pre = np.empty((len(cat), N_BANDS))
    sky_real = np.zeros((len(cat), N_BANDS), dtype=bool)
    for it in range(2):
        e_try = torch.where(av_real, e_real * err_scale, e_real)
        res_pre = run_methods(
            to_features(f_real, e_try, av_real, z_real),
            f_real,
            e_try,
            av_real,
            z_real,
            mdl=main_mdl,
            prior_full=prior_full,
            ood_detector=ood_detector,
            seed=7,
            n_is=cfg.n_is,
            s3_cache_dir=cfg.s3_cache_dir,
            cache=f"real_pre{len(cat)}_e{100 * err_scale:.0f}",
            hmc_all=False,
            ess_min=0.0,
        )
        rs_pre_t, mod_pre = band_residuals(
            res_pre, f_real, e_try, av_real, z_real, 0.0, main_mdl, return_model=True
        )
        sky_real = to_np((e_try > 2.0 * SYS_FRAC * mod_pre) & av_real)
        rs_pre = to_np(rs_pre_t)
        k_band = np.array(
            [
                robust_sd(rs_pre[sky_real[:, i], i]) / robust_sd(rs_sim[sky_sim[:, i], i])
                for i in range(N_BANDS)
            ]
        )
        k_step = float(np.nanmedian(k_band))
        if it == 0:
            k_first = k_band
        if not np.isfinite(k_step):
            break
        err_scale = float(np.clip(err_scale * k_step, *ERR_SCALE_RANGE))
        if abs(k_step - 1.0) < 0.03:
            break

    log(
        "Catalog-error check: residual spread where the catalog error dominates, real / simulated: "
        + ", ".join(f"{b.upper()} {v:.2f}" for b, v in zip(BANDS, k_first) if np.isfinite(v))
    )
    if "field" in cat.columns:
        surv = cat["field"].astype(str).str.split("-").str[0].values
        parts = []
        for sv in pd.Series(surv).value_counts().index:
            sel = (surv == sv)[:, None] & sky_real
            if sel.sum() >= 200:
                parts.append(f"{sv} {robust_sd(rs_pre[sel]) / robust_sd(rs_sim[sky_sim]):.2f}")
        log("   by survey, after the scaling (1.00 = right; all bands pooled): " + ", ".join(parts))
    log(
        f"Catalog errors are multiplied by {err_scale:.2f} for everything below "
        f"(1.00 = the catalog errors are right; kept within {ERR_SCALE_RANGE[0]}-{ERR_SCALE_RANGE[1]})."
    )

    e_real = torch.where(av_real, e_real * err_scale, e_real)
    x_real = to_features(f_real, e_real, av_real, z_real)
    real_tag = f"{len(cat)}_e{100 * err_scale:.0f}"

    # ---- Main real-galaxy pipeline run ---------------------------------------
    set_seed(cfg.seeds[0])
    r0 = sample_ensemble(ens_smooth, prior_smooth, x_real)[:, :, 0].mean(dim=1)
    res_r = run_methods(
        x_real,
        f_real,
        e_real,
        av_real,
        z_real,
        mdl=main_mdl,
        prior_full=prior_full,
        ood_detector=ood_detector,
        seed=7,
        n_is=cfg.n_is,
        s3_cache_dir=cfg.s3_cache_dir,
        cache=f"real{real_tag}",
        hmc_all=False,
        ess_min=ess_min,
    )
    posts_r = build_posts(res_r, ess_min)
    pipe = posts_r[M_PIPE]
    p_lo, p_hi = pipe.interval(0.68)
    fast_r = ~res_r["hmc_ran"]
    rhat_r = (
        torch.where(fast_r, torch.full_like(r0, float("nan")), res_r["s3"]["rhat"])
        if res_r["s3"] is not None
        else torch.full_like(r0, float("nan"))
    )
    if res_r["hmc_ran"].any() and res_r["hmc_fresh"]:
        log(
            f"Fast path kept {int(fast_r.sum())} of {len(cat)} galaxies ({res_r['t_is']:.0f} s for all); "
            f"HMC ran on the other {int((~fast_r).sum())} ({res_r['t_hmc']:.0f} s)"
        )

    use_ew, known = real["use_ew"], real["known_ew_sn"]
    log(
        f"\nH-alpha equivalent widths in the catalog: {int(np.isfinite(real['ew_meas']).sum())}; "
        f"usable {int(use_ew.sum())} ({int((use_ew & known).sum())} with a measured S/N, "
        f"{int((use_ew & ~known).sum())} with the assumed {EW_UNKNOWN_SIG_DEX} dex error)"
    )

    out = pd.DataFrame(
        {
            "id": cat["id"],
            "z_spec": cat["z_spec"],
            "n_bands": av_np.sum(1),
            "inside_training_range": to_np(~res_r["ood"]),
            "fast_path": to_np(fast_r),
            "ess": to_np(res_r["isr"]["ess"]),
            "ppc_pvalue": to_np(res_r["ppc"]),
            "poor_fit": to_np(res_r["ppc"] < 0.01),
            "rhat": to_np(rhat_r),
            "mass_smooth_npe": to_np(r0),
            "mass_stage1": to_np(posts_r[M_S1].mean()),
            "mass_stage2": to_np(res_r["s2"]["mass_mu"]),
            "mass_stage2_sig": to_np(res_r["s2"]["mass_sig"]),
            "mass_pipeline": to_np(pipe.mean()),
            "mass_pipeline_lo": to_np(p_lo),
            "mass_pipeline_hi": to_np(p_hi),
            "log_fburst": to_np(pipeline_mean(res_r, lambda th: th[..., I_LOGF], ess_min)),
            "log_burst_ssfr": to_np(pipeline_mean(res_r, burst_ssfr, ess_min)),
            "ha_ew_rest_used": np.where(use_ew, real["ew_rest"], np.nan),
            "ha_flux_over_f444w": np.where(real["flux_ok"], real["flux_ratio"], np.nan),
            "lrd_like_colours": real["lrd_like"],
            "F277W_minus_F444W": real["c_277_444"],
            "F150W_minus_F200W": real["c_150_200"],
        }
    )
    for extra in ["field", "ra", "dec", "z_phot", "log_mass_eazy"]:
        if extra in cat.columns:
            out[extra] = cat[extra].values

    resid_r, model_r = band_residuals(
        res_r, f_real, e_real, av_real, z_real, ess_min, main_mdl, return_model=True
    )
    out[RESID_COLS] = to_np(resid_r)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["median_core_snr"] = np.nanmedian(np.where(av_np, fv / ev, np.nan)[:, CORE_IDX], axis=1)
    out_csv = cfg.res_dir / f"real_galaxy_masses_{cfg.run_tag}.csv"
    out.to_csv(out_csv, index=False)

    # Save 300 equally weighted posterior draws per real galaxy
    g_cpu = torch.Generator().manual_seed(0)
    pick = torch.multinomial(res_r["isr"]["w"].cpu().double(), 300, replacement=True, generator=g_cpu).to(
        device
    )
    draws = torch.gather(res_r["isr"]["theta"], 1, pick[..., None].expand(-1, -1, N_PAR))
    if res_r["s3"] is not None:
        sub = torch.randperm(res_r["s3"]["theta"].shape[1], generator=g_cpu)[:300].to(device)
        draws = torch.where(res_r["hmc_ran"][:, None, None], res_r["s3"]["theta"][:, sub], draws)
    np.savez_compressed(
        cfg.res_dir / f"real_posterior_draws_{cfg.run_tag}.npz",
        ids=cat["id"].values.astype(str),
        params=np.array(PARAMS),
        draws=to_np(draws).astype(np.float32),
    )

    usable = out["inside_training_range"] & ~out["poor_fit"] & ~out["lrd_like_colours"]
    good = out[usable]
    lrd = out["lrd_like_colours"]
    log(
        f"\n{len(out)} real galaxies: {int(out['inside_training_range'].sum())} inside the training range, "
        f"{int(out['poor_fit'].sum())} poorly fit by the model (p < 0.01), {int(lrd.sum())} with little-red-dot colours "
        f"({int((lrd & out['poor_fit']).sum())} of them poorly fit), {int(out['fast_path'].sum())} on the fast path. "
        f"{len(good)} are inside the range, well fit and not LRD-like; the summary below uses those."
    )
    log(
        f"Fit quality: median posterior-predictive p = {out['ppc_pvalue'].median():.2f} "
        f"(0.5 if the noise model matches the data); p < 0.05 for {100 * (out['ppc_pvalue'] < 0.05).mean():.0f}% (5% expected)"
    )
    for col, label in [("mass_stage1", "Stage 1"), ("mass_stage2", "Stage 2"), ("mass_pipeline", "Pipeline")]:
        dlt = good[col] - good["mass_smooth_npe"]
        log(
            f"   {label:<9} minus smooth-only NPE: median {dlt.median():+.2f} dex "
            f"(16th-84th pct {dlt.quantile(0.16):+.2f} to {dlt.quantile(0.84):+.2f})"
        )
    log("There is no ground-truth mass here: these are model-dependent shifts, not measured corrections.")
    if lrd.any():
        dl = (out["mass_pipeline"] - out["mass_smooth_npe"])[lrd & out["inside_training_range"]]
        log(
            f"LRD-like galaxies (kept out of the summary): pipeline minus smooth-only NPE, median {dl.median():+.2f} dex"
        )

    # ---- Full HMC on every real galaxy (for reweighting checks) --------------
    res_rh = run_methods(
        x_real,
        f_real,
        e_real,
        av_real,
        z_real,
        mdl=main_mdl,
        prior_full=prior_full,
        ood_detector=ood_detector,
        seed=7,
        n_is=cfg.n_is,
        s3_cache_dir=cfg.s3_cache_dir,
        cache=f"real_hmc{real_tag}",
        hmc_all=True,
        ess_min=ess_min,
    )
    get_mass = lambda th: th[..., I_MASS]
    low_ess = lambda e: f"{100 * (to_np(e)[usable.values] < 20).mean():.0f}%"
    m_hmc_r = to_np(hmc_mean(res_rh, get_mass))
    log(
        f"\nHMC on every real galaxy: median |HMC - pipeline mass| "
        f"{np.median(np.abs(m_hmc_r - out['mass_pipeline'].values)[usable.values]):.3f} dex; "
        f"R-hat < 1.01 for {100 * (to_np(res_rh['s3']['rhat']) < 1.01).mean():.0f}%"
    )

    # ---- Burst-prior sensitivity check ---------------------------------------
    m_smooth_te = posts_te[M_SMOOTH].mean()
    prior_rows = []
    for label, rw in [("training prior (uniform in log f_burst)", None)] + list(ALT_BURST_PRIORS.items()):
        m_r, ess_r = hmc_mean(res_rh, get_mass, reweight=rw, return_ess=True)
        m_s = hmc_mean(res_te, get_mass, reweight=rw)
        prior_rows.append(
            {
                "burst prior": label,
                "real: burst-aware - smooth (median dex)": float(
                    np.median(to_np(m_r)[usable.values] - good["mass_smooth_npe"].values)
                ),
                "real: median ESS": float(np.median(to_np(ess_r)[usable.values])),
                "real: ESS < 20": low_ess(ess_r),
                "simulated: burst-aware - smooth (median dex)": (m_s - m_smooth_te).median().item(),
                "simulated: RMSE vs truth": rmse_of(m_s, m_te),
            }
        )
    log(
        f"\nBurst-prior check (HMC draws, reweighted; real = the galaxies in the summary; ESS out of "
        f"{res_rh['s3']['theta'].shape[1]} draws):"
    )
    log(pd.DataFrame(prior_rows).round(3).to_string(index=False))
    log(
        f"On simulated test galaxies the true median shift (true mass - smooth-only NPE) is "
        f"{(m_te - m_smooth_te).median().item():+.3f} dex; they were drawn from the training prior. The spread "
        f"of the real-galaxy shift across the three priors is how much of it the prior decides."
    )

    # ---- H-alpha + [NII] EW reweighting --------------------------------------
    log_ew_r = torch.tensor(real["log_ew_np"], dtype=torch.float32, device=device)
    ew_sig_r = torch.tensor(real["ew_sig_np"], dtype=torch.float32, device=device)
    ew_rw = lambda th: ew_loglik(th, z_real, log_ew_r, ew_sig_r, main_mdl)
    pred_ew = to_np(hmc_mean(res_rh, lambda th: model_log_ew(th, z_real, main_mdl)))
    m_ew, ess_ew_r = hmc_mean(res_rh, get_mass, reweight=ew_rw, return_ess=True)
    out["has_ha_ew"] = use_ew
    out["log_ew_measured"] = real["log_ew_np"]
    out["log_ew_predicted_from_photometry"] = pred_ew
    out["mass_pipeline_with_ew"] = np.where(use_ew, to_np(m_ew), out["mass_pipeline"].values)
    out.to_csv(out_csv, index=False)

    ue = use_ew & usable.values
    te = ds["idx_test"]
    if ue.sum() >= 10:
        off = real["log_ew_np"][ue] - pred_ew[ue]
        log(
            f"H-alpha equivalent width: usable for {int(use_ew.sum())} galaxies ({int(ue.sum())} in the summary). "
            f"Measured minus predicted from photometry alone: median {np.median(off):+.2f} dex, "
            f"scatter {robust_sd(off):.2f} dex; Spearman rho {spearmanr(real['log_ew_np'][ue], pred_ew[ue]).statistic:+.2f}."
        )
        if abs(np.median(off)) > 0.4:
            log(
                "WARNING: the measured and predicted equivalent widths disagree by more than 0.4 dex on "
                "average. Check whether the catalog's equivalent widths are rest frame (this script assumes "
                "observed frame) before using the 'with EW' masses."
            )
        d_no = m_hmc_r[ue] - out["mass_smooth_npe"].values[ue]
        d_ew = out["mass_pipeline_with_ew"].values[ue] - out["mass_smooth_npe"].values[ue]
        log(
            f"   Pipeline minus smooth-only NPE on these galaxies: median {np.median(d_no):+.3f} dex without the "
            f"EW, {np.median(d_ew):+.3f} dex with it (HMC draws); median ESS after adding it "
            f"{np.median(to_np(ess_ew_r)[ue]):.0f}, below 20 for {100 * (to_np(ess_ew_r)[ue] < 20).mean():.0f}%"
        )
        ew_te = lambda th: ew_loglik(th, z_te, ds["log_ew_obs"][te], ds["ew_sig"][te], main_mdl)
        rows = []
        for label, rw in [("training prior", None)] + list(ALT_BURST_PRIORS.items()):
            both = (lambda th, rw=rw: ew_rw(th) + rw(th)) if rw is not None else ew_rw
            both_te = (lambda th, rw=rw: ew_te(th) + rw(th)) if rw is not None else ew_te
            r_no = to_np(hmc_mean(res_rh, get_mass, reweight=rw))[ue] - out["mass_smooth_npe"].values[ue]
            r_ew = to_np(hmc_mean(res_rh, get_mass, reweight=both))[ue] - out["mass_smooth_npe"].values[ue]
            s_ew = hmc_mean(res_te, get_mass, reweight=both_te)
            rows.append(
                {
                    "burst prior": label.split(" (")[0],
                    "real, no EW (median dex)": float(np.median(r_no)),
                    "real, with EW (median dex)": float(np.median(r_ew)),
                    "simulated, with EW (median dex)": (s_ew - m_smooth_te).median().item(),
                    "simulated, with EW: RMSE vs truth": rmse_of(s_ew, m_te),
                }
            )
        tab_ew = pd.DataFrame(rows)
        log("   Burst-prior check on the galaxies with an equivalent width (HMC draws; burst-aware minus smooth-only NPE):")
        log(tab_ew.round(3).to_string(index=False))
        spread = lambda col: tab_ew[col].max() - tab_ew[col].min()
        log(
            f"   Spread across the three priors: {spread('real, no EW (median dex)'):.3f} dex without the EW, "
            f"{spread('real, with EW (median dex)'):.3f} dex with it."
        )
    else:
        log("H-alpha equivalent width: fewer than 10 usable measurements in the summary; not used.")

    # ---- Per-band residuals & poor-fit diagnostics ---------------------------
    p05 = (out["ppc_pvalue"] < 0.05).values
    resid_te = to_np(band_residuals(res_te, f_te, sig_te, av_te, z_te, ess_min, main_mdl))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rtab = pd.DataFrame(
            [
                np.nanmedian(resid_te, axis=0),
                np.nanmedian(out.loc[~p05, RESID_COLS], axis=0),
                np.nanmedian(out.loc[p05, RESID_COLS], axis=0),
                np.sqrt(np.nanmean(resid_te ** 2, axis=0)),
                np.sqrt(np.nanmean(out.loc[~p05, RESID_COLS] ** 2, axis=0)),
                np.sqrt(np.nanmean(out.loc[p05, RESID_COLS] ** 2, axis=0)),
            ],
            index=[
                "median, simulated test galaxies",
                f"median, real with p >= 0.05 ({int((~p05).sum())})",
                f"median, real with p < 0.05 ({int(p05.sum())})",
                "rms, simulated test galaxies",
                "rms, real with p >= 0.05",
                "rms, real with p < 0.05",
            ],
            columns=[b.upper() for b in BANDS],
        )
    log(
        "\nPer-band residuals, (observed - fitted model) / sigma. Positive: the galaxy is brighter in that band "
        "than the model. The simulated rows show what a correct model gives."
    )
    log(rtab.round(2).to_string())
    if p05.any():
        worst = (
            out.loc[p05, RESID_COLS].abs().idxmax(axis=1).str.replace("resid_", "").str.upper().value_counts()
        )
        log("Largest |residual| of each galaxy with p < 0.05: " + ", ".join(f"{b} {n}" for b, n in worst.items()))

    def p05_share(keys, label: str, min_n: int = 20) -> None:
        parts = []
        for key, sub in out.groupby(keys, observed=True):
            if len(sub) >= min_n:
                parts.append(f"{key}: {100 * (sub['ppc_pvalue'] < 0.05).mean():.0f}% of {len(sub)}")
        log(f"   by {label}: " + (" | ".join(parts) if parts else f"(no group has {min_n} or more galaxies)"))

    log(f"Share of real galaxies with p < 0.05 ({100 * p05.mean():.0f}% overall, 5% expected):")
    p05_share(pd.cut(out["z_spec"], [5.0, 5.5, 6.0, 6.5, 7.0], include_lowest=True), "redshift")
    p05_share(pd.cut(out["median_core_snr"], [0, 5, 10, 20, 50, np.inf]), "median core-band S/N")
    p05_share(out["n_bands"], "number of bands used")
    if "field" in out.columns:
        p05_share(out["field"].astype(str).str.split("-").str[0], "survey")
    p05_share(out["lrd_like_colours"].map({True: "LRD-like", False: "not LRD-like"}), "colours", min_n=1)

    def ppc_with_floor(frac: float) -> np.ndarray:
        pv = ppc_pvalue(
            res_r["isr"]["theta"],
            f_real,
            e_real,
            av_real,
            z_real,
            main_mdl,
            weights=res_r["isr"]["w"],
            sys_frac=frac,
        )
        if res_r["s3"] is not None and res_r["hmc_ran"].any():
            h = res_r["hmc_ran"]
            pv[h] = ppc_pvalue(
                res_r["s3"]["theta"][h], f_real[h], e_real[h], av_real[h], z_real[h], main_mdl, sys_frac=frac
            )
        return to_np(pv)

    log(
        "If the calibration floor were larger (same fits, so approximate): "
        + ", ".join(
            f"{100 * f:.0f}% -> p < 0.05 for {100 * (ppc_with_floor(f) < 0.05).mean():.0f}%"
            for f in (0.12, 0.15, 0.20)
        )
        + f" (now {100 * SYS_FRAC:.0f}%). If no floor gets near 5%, the misfit has a shape a floor cannot absorb."
    )

    # ---- Band-offset sensitivity check ---------------------------------------
    ref = usable.values & (out["median_core_snr"].values > 20)
    ratio = np.where(av_np, fv / np.maximum(to_np(model_r), 1e-30), np.nan)
    zp = np.array(
        [np.nanmedian(ratio[ref, i]) if np.isfinite(ratio[ref, i]).sum() >= 30 else 1.0 for i in range(N_BANDS)]
    )
    zp = np.where(np.isfinite(zp) & (zp > 0), zp, 1.0)
    log(
        f"\nBand offsets, observed / model, median over {int(ref.sum())} well-fit galaxies with core S/N > 20: "
        + ", ".join(f"{b.upper()} {100 * (v - 1):+.1f}%" for b, v in zip(BANDS, zp))
    )
    zp_t = torch.tensor(zp, dtype=torch.float32, device=device)
    f_zp, e_zp = f_real / zp_t, torch.where(av_real, e_real / zp_t, e_real)
    x_zp = to_features(f_zp, e_zp, av_real, z_real)
    set_seed(cfg.seeds[0])
    r0_zp = sample_ensemble(ens_smooth, prior_smooth, x_zp)[:, :, 0].mean(dim=1)
    res_zp = run_methods(
        x_zp,
        f_zp,
        e_zp,
        av_real,
        z_real,
        mdl=main_mdl,
        prior_full=prior_full,
        ood_detector=ood_detector,
        seed=7,
        n_is=cfg.n_is,
        s3_cache_dir=cfg.s3_cache_dir,
        cache=f"real_zp{real_tag}",
        hmc_all=False,
        ess_min=ess_min,
    )
    pipe_zp = to_np(build_posts(res_zp, ess_min)[M_PIPE].mean())
    u = usable.values
    d_pipe = pipe_zp[u] - out["mass_pipeline"].values[u]
    log(
        f"Refit with those offsets divided out: p < 0.05 for {100 * (to_np(res_zp['ppc']) < 0.05).mean():.0f}% of galaxies "
        f"(was {100 * p05.mean():.0f}%). Pipeline mass changes by median {np.median(d_pipe):+.3f} dex "
        f"(16th-84th pct {np.percentile(d_pipe, 16):+.3f} to {np.percentile(d_pipe, 84):+.3f}); pipeline minus "
        f"smooth-only NPE becomes median {np.median(pipe_zp[u] - to_np(r0_zp)[u]):+.3f} dex "
        f"(was {np.median(out['mass_pipeline'].values[u] - out['mass_smooth_npe'].values[u]):+.3f})."
    )
    log("These offsets are not applied anywhere else: they could be calibration, or physics the model lacks.")

    # ---- Independent spectroscopy check --------------------------------------
    chk = good[np.isfinite(good["ha_ew_rest_used"])]
    chk_f = good[np.isfinite(good["ha_flux_over_f444w"])]
    rho_real = float("nan")
    if len(chk) >= 10:
        sr = spearmanr(chk["log_burst_ssfr"], chk["ha_ew_rest_used"])
        rho_real = float(sr.statistic)
        log(
            f"\nSpectroscopy check on {len(chk)} galaxies with a usable H-alpha equivalent width: inferred burst "
            f"strength vs measured equivalent width, Spearman rho = {rho_real:+.2f} (p = {sr.pvalue:.1e}). "
            f"On simulated galaxies the same statistic is {sim_rho:+.2f}."
        )
    else:
        log(f"\nSpectroscopy check skipped: only {len(chk)} well-fit galaxies have a usable equivalent width.")
    if len(chk_f) >= 10:
        sf = spearmanr(chk_f["log_burst_ssfr"], chk_f["ha_flux_over_f444w"])
        log(
            f"   On {len(chk_f)} other galaxies, vs H-alpha flux / F444W flux: rho = {sf.statistic:+.2f} "
            f"(p = {sf.pvalue:.1e}); simulated {sim_rho_flux:+.2f}. Slit losses add scatter to this one."
        )
    log(good.drop(columns=[c for c in ["ra", "dec"] if c in good.columns]).head(10).round(3).to_string(index=False))

    plot_real_galaxies(
        out, usable, chk, rho_real, cfg.res_dir / f"fig3_real_galaxies_{cfg.run_tag}.png", show=cfg.show_plots
    )


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    args = parse_args()
    cfg = RunConfig(
        output_dir=args.output_dir,
        quick_test=args.quick_test,
        n_sim=args.n_sim,
        seeds=args.seeds or [],
        device_preference=args.device,
        run_learning_curve=args.run_learning_curve,
        use_dja=not args.no_dja,
        real_catalog_csv=args.catalog_csv,
        exclude_lensed=not args.include_lensed,
        show_plots=args.show_plots,
    )
    cfg.ensure_dirs()
    configure_plotting(show_plots=cfg.show_plots)
    log = RunLogger(cfg.run_log_path)
    device = cfg.resolve_device()
    log(f"Device: {device} | Project directory: {cfg.output_dir} | Run tag: {cfg.run_tag} | Seeds: {cfg.seeds}")

    # ---- 1. Filters, Bagpipes simulations, and dataset assembly --------------
    filter_paths, band_wave_um = prepare_nircam_filters(cfg.filters_dir)
    sim_path = cfg.data_dir / f"shape_sims_{cfg.run_tag}.pt"
    raw, raw_emu = load_or_simulate_shapes(sim_path, filter_paths, cfg.n_sim, cfg.n_emu_extra, log=log)
    ds = assemble_datasets(raw, seed=42)

    idx_train, idx_val, idx_test = ds["idx_train"], ds["idx_val"], ds["idx_test"]
    n_train, n_val, n_test = ds["n_train"], ds["n_val"], ds["n_test"]
    log(f"Train {n_train} | Validation {n_val} | Held-out test {n_test}")
    log(f"Detection keeps {100 * ds['acc_b']:.0f}% of bursty draws and {100 * ds['acc_s']:.0f}% of smooth draws")
    q = ds["mstar"][idx_test].quantile(torch.tensor([0.05, 0.5, 0.95]))
    log(f"Stellar mass of detected test galaxies: median {q[1]:.2f} (5th-95th pct {q[0]:.2f}-{q[2]:.2f})")
    snr = (ds["F_obs"] / ds["sig_obs"])[:, CORE_IDX].median(dim=1).values
    log(
        f"Median per-galaxy S/N in the core bands: {snr.median():.1f} "
        f"(10th-90th pct: {snr.quantile(0.1):.1f}-{snr.quantile(0.9):.1f})"
    )
    log(
        "Outshining excess, median over galaxies (dex): "
        + ", ".join(f"{b.upper()} {v:.2f}" for b, v in zip(BANDS, ds["excess_true"].median(dim=0).values))
    )

    tensor_keys = [
        "theta_full",
        "theta_smooth",
        "x_obs",
        "x_obs_s",
        "F_obs",
        "sig_obs",
        "avail_obs",
        "zgal",
        "mstar",
        "logF_true",
        "ha_true",
        "ha_obs",
        "log_ew_obs",
        "ew_sig",
        "log_ew_true",
        "ha_detected",
    ]
    for k in tensor_keys:
        ds[k] = ds[k].to(device)

    prior_full = BoxUniform(low=torch.tensor(P_LO, device=device), high=torch.tensor(P_HI, device=device))
    prior_smooth = BoxUniform(
        low=torch.tensor(P_LO, device=device)[SMOOTH_IDX],
        high=torch.tensor(P_HI, device=device)[SMOOTH_IDX],
    )

    # ---- 2. Stage 1: NPE ensembles -------------------------------------------
    ens_smooth = [
        train_or_load_npe(
            ds["theta_smooth"][idx_train],
            ds["x_obs_s"][idx_train],
            prior_smooth,
            "npe_smooth",
            s,
            cfg.ckpt_dir,
            cfg.run_tag,
            cfg.npe_max_epochs,
            device,
            log=log,
        )
        for s in cfg.seeds
    ]
    ens_full = [
        train_or_load_npe(
            ds["theta_full"][idx_train],
            ds["x_obs"][idx_train],
            prior_full,
            "npe_burst",
            s,
            cfg.ckpt_dir,
            cfg.run_tag,
            cfg.npe_max_epochs,
            device,
            log=log,
        )
        for s in cfg.seeds
    ]

    set_seed(0)
    n_chk = min(2000, n_val)
    val_chk = slice(n_train, n_train + n_chk)
    c_s = coverage(
        Post(sample_ensemble(ens_smooth, prior_smooth, ds["x_obs_s"][val_chk])[:, :, 0]),
        ds["theta_smooth"][val_chk, 0],
    )
    c_b = coverage(
        Post(sample_ensemble(ens_full, prior_full, ds["x_obs"][val_chk])[:, :, 0]),
        ds["mstar"][val_chk],
    )
    log(f"Smooth-only NPE on smooth galaxies:  68% interval covers truth {100 * c_s:.0f}% of the time")
    log(f"Burst-aware NPE on bursty galaxies:  68% interval covers truth {100 * c_b:.0f}% of the time")
    p_mis = sample_ensemble(ens_smooth, prior_smooth, ds["x_obs"][val_chk])[:, :, 0].mean(dim=1)
    resid_misspec = to_np(p_mis - ds["mstar"][val_chk])
    log(
        f"Smooth-only NPE on bursty galaxies:  mean bias {resid_misspec.mean():+.3f} dex, "
        f"RMSE {np.sqrt((resid_misspec ** 2).mean()):.3f} dex"
    )
    plot_burst_physics_and_bias(
        filter_paths,
        band_wave_um,
        to_np(ds["theta_full"][val_chk, I_LOGF]),
        resid_misspec,
        cfg.res_dir / f"fig1_burst_physics_and_bias_{cfg.run_tag}.png",
        show=cfg.show_plots,
    )

    # ---- 3. Stage 2: MassBurstNet regression ensemble ------------------------
    x_mean = ds["x_obs"][idx_train].mean(0)
    x_std = ds["x_obs"][idx_train].std(0).clamp_min(1e-6)
    stage2_models = [
        train_or_load_stage2(
            s,
            ds["x_obs"],
            ds["mstar"],
            ds["theta_full"],
            idx_val,
            x_mean,
            x_std,
            n_train,
            cfg.ckpt_dir,
            cfg.run_tag,
            cfg.s2_max_epochs,
            device,
            log=log,
        )
        for s in cfg.seeds
    ]
    s2_val = stage2_ensemble(ds["x_obs"][idx_val], stage2_models)
    for key, truth, unit in [
        ("mass", ds["mstar"][idx_val], "mass"),
        ("logf", ds["theta_full"][idx_val, I_LOGF], "log f_burst"),
    ]:
        err = s2_val[f"{key}_mu"] - truth
        r2 = 1.0 - err.pow(2).mean() / truth.var()
        log(
            f"Stage 2 {unit} on validation: RMSE {err.pow(2).mean().sqrt():.3f} dex | R^2 = {r2:.2f} | "
            f"pull std {(err / s2_val[f'{key}_sig']).std():.2f} (1.0 = well-calibrated sigma)"
        )

    # ---- 4. Stage 3: SED emulator, routing cut & test-set benchmark ----------
    th_m, z_m, y_m = all_to(device, *emu_rows(raw))
    th_e, z_e, y_e = all_to(device, *emu_rows(raw_emu))
    emu_val = (th_m[idx_val], z_m[idx_val], y_m[idx_val])
    emulator, emu_sig = train_or_load_emulator(
        "stage3_sed_emulator",
        (
            torch.cat([th_m[idx_train], th_e]),
            torch.cat([z_m[idx_train], z_e]),
            torch.cat([y_m[idx_train], y_e]),
        ),
        emu_val,
        cfg.ckpt_dir,
        cfg.run_tag,
        cfg.emu_max_epochs,
        device,
    )
    with torch.no_grad():
        emu_err = (emulator(th_m[idx_test], z_m[idx_test]) - y_m[idx_test]).abs()
    log(
        f"SED emulator on test split: median |error| {emu_err.median():.4f} dex, "
        f"99th pct {emu_err.flatten().quantile(0.99):.4f} dex. Per-output RMS (added to the likelihood): "
        + ", ".join(f"{b.upper()} {v:.3f}" for b, v in zip(BANDS + ["H-alpha", "[NII]", "continuum"], emu_sig))
    )

    main_mdl = {"npe": ens_full, "s2": stage2_models, "emu": emulator, "emu_sig": emu_sig}
    ood_detector = OODDetector(
        ds["x_obs"][idx_train], ds["x_obs"][n_train : n_train + min(2000, n_val)], x_mean, x_std
    )

    n_route = min(800, n_val)
    rs = slice(n_train, n_train + n_route)
    set_seed(cfg.seeds[0])
    res_v = run_methods(
        ds["x_obs"][rs],
        ds["F_obs"][rs],
        ds["sig_obs"][rs],
        ds["avail_obs"][rs],
        ds["zgal"][rs],
        mdl=main_mdl,
        prior_full=prior_full,
        ood_detector=ood_detector,
        seed=1,
        n_is=cfg.n_is,
        s3_cache_dir=cfg.s3_cache_dir,
        cache=f"val{n_route}",
    )
    hmc_v = Post(res_v["s3"]["theta"][:, :, I_MASS])
    is_v = Post(res_v["isr"]["theta"][:, :, I_MASS], res_v["isr"]["w"])
    s3v, ess_v = res_v["s3"], res_v["isr"]["ess"]
    log(
        f"Stage 3 calibration on {n_route} validation galaxies: bias {(hmc_v.mean() - ds['mstar'][rs]).mean():+.3f} dex, "
        f"68% coverage {100 * coverage(hmc_v, ds['mstar'][rs]):.0f}%, acceptance {100 * s3v['accept'].mean():.0f}%, "
        f"R-hat < {RHAT_TARGET} for {100 * (s3v['rhat_first'] < RHAT_TARGET).float().mean():.0f}% first pass, "
        f"{100 * (s3v['rhat'] < RHAT_TARGET).float().mean():.0f}% after re-running {int(s3v['rerun'].sum())}"
    )
    log(
        f"Fast path on the same galaxies: median ESS {ess_v.median():.0f} of {res_v['isr']['w'].shape[1]} draws; "
        f"bias {(is_v.mean() - ds['mstar'][rs]).mean():+.3f} dex, 68% coverage {100 * coverage(is_v, ds['mstar'][rs]):.0f}%"
    )

    cands = [0.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, float("inf")]
    errs = [rmse_of(torch.where(ess_v >= c, is_v.mean(), hmc_v.mean()), ds["mstar"][rs]) for c in cands]
    tol = 0.0015
    ess_min = min(c for c, e in zip(cands, errs) if e <= min(errs) + tol)
    log("Fast-path cut on validation (a galaxy goes to HMC when its ESS is below the cut):")
    for c, e in zip(cands, errs):
        log(
            f"   ESS cut {c:<6}  {100 * (ess_v < c).float().mean():5.1f}% to HMC  RMSE {e:.4f} dex"
            f"{'   <- chosen' if c == ess_min else ''}"
        )

    # Held-out test set
    te = idx_test
    x_te, f_te, sig_te, av_te, z_te, m_te = (
        ds["x_obs"][te],
        ds["F_obs"][te],
        ds["sig_obs"][te],
        ds["avail_obs"][te],
        ds["zgal"][te],
        ds["mstar"][te],
    )
    set_seed(cfg.seeds[0])
    s0_te = sample_ensemble(ens_smooth, prior_smooth, x_te)
    res_te = run_methods(
        x_te,
        f_te,
        sig_te,
        av_te,
        z_te,
        mdl=main_mdl,
        prior_full=prior_full,
        ood_detector=ood_detector,
        seed=2,
        n_is=cfg.n_is,
        s3_cache_dir=cfg.s3_cache_dir,
        cache=f"test{n_test}",
    )
    s3_te = res_te["s3"]
    w_ha, ess_ha = ha_weights(s3_te["theta"], z_te, ds["ha_obs"][te], main_mdl)
    w_ew, ess_ew = ew_weights(s3_te["theta"], z_te, ds["log_ew_obs"][te], ds["ew_sig"][te], main_mdl)
    posts = {
        M_SMOOTH: Post(s0_te[:, :, 0]),
        **build_posts(res_te, ess_min),
        M_HA: Post(s3_te["theta"][:, :, I_MASS], w_ha),
        M_EW: Post(s3_te["theta"][:, :, I_MASS], w_ew),
    }

    boot = torch.randint(0, n_test, (300, n_test), generator=torch.Generator().manual_seed(0)).to(device)
    records, rmse_boot = [], {}
    for name in METHODS:
        row, rmse_boot[name] = score(posts[name], m_te, boot)
        records.append({"Method": name, **row})
    df_metrics = pd.DataFrame(records)
    df_metrics.to_csv(cfg.res_dir / f"test_metrics_{cfg.run_tag}.csv", index=False)
    log(
        f"\n=== HELD-OUT TEST SET, all {n_test} galaxies, {len(cfg.seeds)}-seed ensembles "
        f"(+/- = bootstrap over test galaxies; 'cover' = how often each interval holds the truth) ==="
    )
    log(df_metrics.round(3).to_string(index=False))

    log("\nPaired differences in RMSE (negative = first method better), with bootstrap 1-sigma:")
    for a, b in [(M_HMC, M_S1), (M_HMC, M_S2), (M_PIPE, M_HMC), (M_FAST, M_HMC), (M_HA, M_HMC), (M_EW, M_HMC)]:
        d = rmse_of(posts[a].mean(), m_te) - rmse_of(posts[b].mean(), m_te)
        log(f"   {a} minus {b}: {d:+.4f} +/- {(rmse_boot[a] - rmse_boot[b]).std():.4f} dex")

    fast_te = res_te["isr"]["ess"] >= ess_min
    log(
        f"\nFast path: {100 * fast_te.float().mean():.0f}% of test galaxies keep the reweighted answer "
        f"(ESS cut {ess_min}; median ESS {res_te['isr']['ess'].median():.0f}), the rest go to HMC"
    )
    if res_te["hmc_fresh"]:
        per_is, per_hmc = 1e3 * res_te["t_is"] / n_test, 1e3 * res_te["t_hmc"] / n_test
        cost = per_is + per_hmc * (1.0 - fast_te.float().mean().item())
        log(
            f"Cost per galaxy: fast path {per_is:.0f} ms, HMC {per_hmc:.0f} ms. The pipeline averages {cost:.0f} ms, "
            f"against {per_hmc:.0f} ms for HMC on every galaxy"
        )
    log(
        f"Stage 3: acceptance {100 * s3_te['accept'].mean():.0f}% | R-hat < {RHAT_TARGET} for "
        f"{100 * (s3_te['rhat_first'] < RHAT_TARGET).float().mean():.0f}% first pass, "
        f"{100 * (s3_te['rhat'] < RHAT_TARGET).float().mean():.0f}% after re-running {int(s3_te['rerun'].sum())} "
        f"(R-hat < 1.05: {100 * (s3_te['rhat'] < 1.05).float().mean():.0f}%)"
    )
    log(
        f"Goodness of fit: posterior-predictive p < 0.01 for {100 * (res_te['ppc'] < 0.01).float().mean():.1f}% "
        f"of test galaxies (the model is right here, so this should be near 1%)"
    )
    log(
        f"H-alpha reweighting: median ESS {ess_ha.median():.0f} of {w_ha.shape[1]} draws; "
        f"{100 * (ess_ha < 20).float().mean():.0f}% of galaxies below 20"
    )
    log(
        f"H-alpha EW reweighting: median ESS {ess_ew.median():.0f} of {w_ew.shape[1]} draws; "
        f"{100 * (ess_ew < 20).float().mean():.0f}% of galaxies below 20. EW measured (line S/N >= {EW_MIN_SN:.0f}) for "
        f"{100 * ds['ha_detected'][te].float().mean():.0f}% of test galaxies; error median "
        f"{ds['ew_sig'][te][ds['ha_detected'][te]].median():.2f} dex"
    )

    bs_te = to_np(burst_ssfr(s3_te["theta"]).mean(dim=1))
    det_te = to_np(ds["ha_detected"][te])
    sim_rho = float(spearmanr(bs_te[det_te], to_np(ds["log_ew_obs"][te])[det_te]).statistic)
    sim_rho_flux = float(
        spearmanr(bs_te[det_te], to_np(ds["ha_obs"][te] / 10.0 ** ds["logF_true"][te][:, I_F444])[det_te]).statistic
    )
    log(
        f"Spectroscopy check, simulated reference (detected lines): inferred burst strength vs measured H-alpha "
        f"equivalent width, Spearman rho = {sim_rho:+.2f}; vs H-alpha flux / F444W flux, rho = {sim_rho_flux:+.2f}"
    )

    lf_te = ds["theta_full"][te, I_LOGF]
    edges = [P_LO[I_LOGF], -2.0, -1.5, -1.0, P_HI[I_LOGF]]
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (lf_te >= a) & (lf_te < b + 1e-6)
        row = {"log f_burst": f"[{a:.1f}, {b:.1f})", "N": int(sel.sum())}
        for name in [M_SMOOTH, M_S1, M_S2, M_HMC, M_PIPE]:
            e = to_np(posts[name].mean()[sel] - m_te[sel])
            short = name.split(":")[0]
            row[f"{short} bias"] = round(float(e.mean()), 3)
            row[f"{short} RMSE"] = round(float(np.sqrt((e ** 2).mean())), 3)
        rows.append(row)
    df_by_burst = pd.DataFrame(rows)
    df_by_burst.to_csv(cfg.res_dir / f"test_metrics_by_burst_{cfg.run_tag}.csv", index=False)
    log("\n=== By burst fraction ===")
    log(df_by_burst.to_string(index=False))

    plot_pipeline_diagnostics(
        posts,
        df_metrics,
        lf_te,
        m_te,
        fast_te,
        s3_te,
        len(cfg.seeds),
        cfg.seeds[0],
        cfg.res_dir / f"fig2_pipeline_diagnostics_{cfg.run_tag}.png",
        show=cfg.show_plots,
    )

    # ---- 5. Unseen-physics stress tests --------------------------------------
    if not args.skip_ood:
        run_ood_stress_tests(
            cfg,
            filter_paths,
            band_wave_um,
            main_mdl,
            prior_full,
            ood_detector,
            ess_min,
            res_te,
            m_te,
            device,
            log,
        )

    # ---- 6. Optional learning curve ------------------------------------------
    if cfg.run_learning_curve:
        run_learning_curve_experiment(
            cfg,
            ds,
            th_m,
            z_m,
            y_m,
            th_e,
            z_e,
            y_e,
            emu_val,
            x_mean,
            x_std,
            prior_full,
            ood_detector,
            ess_min,
            posts,
            x_te,
            f_te,
            sig_te,
            av_te,
            z_te,
            m_te,
            device,
            log,
        )

    # ---- 7. Real JWST galaxies -----------------------------------------------
    if not args.skip_real:
        run_real_galaxy_analysis(
            cfg,
            ds,
            ens_smooth,
            prior_smooth,
            prior_full,
            main_mdl,
            ood_detector,
            ess_min,
            res_te,
            posts,
            f_te,
            sig_te,
            av_te,
            z_te,
            m_te,
            sim_rho,
            sim_rho_flux,
            device,
            log,
        )


if __name__ == "__main__":
    main()