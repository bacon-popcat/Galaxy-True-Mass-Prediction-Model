"""Publication figures: SED/bias, pipeline diagnostics, OOD tests, real JWST, W24 & flowchart."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Polygon, Rectangle

from jwst_mass.config import (
    I_LOGF,
    LC_METHODS,
    LEVELS,
    M_HMC,
    M_PIPE,
    M_S1,
    M_S2,
    M_SMOOTH,
    METHOD_COLORS,
    METHODS,
    N_WARMUP,
    OOD_METHODS,
    P_HI,
    P_LO,
    Z_CENTER,
    Z_RANGE,
)
from jwst_mass.simulator import ShapeSimulator


def _finish(
    fig,
    save_path: Path,
    show: bool = False,
    dpi: int = 200,
    bbox_inches: str | None = None,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches=bbox_inches)
    if show:
        plt.show()
    plt.close(fig)


def plot_burst_physics_and_bias(
    filter_paths: List[str],
    band_wave_um: np.ndarray,
    lf_val: np.ndarray,
    resid_misspec: np.ndarray,
    save_path: Path,
    show: bool = False,
) -> None:
    """Figure 2 in paper: SED brightening from a 10 Myr burst and smooth-only NPE bias."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes[0]
    sim = ShapeSimulator(filter_paths)
    ref_shape = [0.4, 0.5, -3.0, math.log10(0.01), math.log10(0.2), math.log10(0.5), -2.0, 0.0]
    lf_h, ms_h, _ = sim.run(ref_shape, Z_CENTER, False)
    ax.plot(band_wave_um, lf_h - (ms_h - 9.5), "o--", color="black", lw=2, label="Smooth host only")
    for frac, col in zip([0.01, 0.05, 0.20], ["#fdae6b", "#f16913", "#a63603"]):
        s = list(ref_shape)
        s[2] = math.log10(frac)
        lf_t, ms_t, _ = sim.run(s, Z_CENTER, True)
        ax.plot(
            band_wave_um,
            lf_t - (ms_t - 9.5),
            "D-",
            color=col,
            lw=2,
            label=f"{100 * frac:.0f}% of mass in a 10 Myr burst",
        )
    ax.set_xlabel(r"Observed wavelength ($\mu$m)")
    ax.set_ylabel(r"$\log_{10}(F_\nu / \mu\mathrm{Jy})$")
    ax.set_title(r"Same stellar mass ($10^{9.5}\,M_\odot$), z = 6", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)

    ax = axes[1]
    ax.scatter(lf_val, resid_misspec, s=8, alpha=0.25, color="#d62728")
    bins = np.linspace(P_LO[I_LOGF], P_HI[I_LOGF], 11)
    centers = 0.5 * (bins[:-1] + bins[1:])
    run_med = [
        np.median(resid_misspec[(lf_val >= a) & (lf_val < b)])
        for a, b in zip(bins[:-1], bins[1:])
    ]
    ax.plot(centers, run_med, "k-o", lw=2.5, label="Running median")
    ax.axhline(0, color="gray", ls="--")
    ax.set_xlabel(r"True burst mass fraction $\log_{10} f_{\rm burst}$")
    ax.set_ylabel(r"Smooth-only NPE mass $-$ true mass (dex)")
    ax.set_title("Bias from ignoring the burst (validation)", fontsize=15, fontweight="bold")
    ax.set_ylim(-1.0, 1.0)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    _finish(fig, save_path, show=show)


def plot_pipeline_diagnostics(
    posts: dict,
    df_metrics: pd.DataFrame,
    lf_te: torch.Tensor,
    m_te: torch.Tensor,
    fast_te: torch.Tensor,
    s3_te: dict,
    n_seeds: int,
    seed0: int,
    save_path: Path,
    show: bool = False,
) -> None:
    """Figure 3 in paper: bias vs burst fraction, random HMC trace, calibration, and test RMSE."""
    n_test = len(m_te)
    fig, axes = plt.subplots(2, 2, figsize=(18, 13))

    ax = axes[0, 0]
    lf_np, truth_np = lf_te.cpu().numpy(), m_te.cpu().numpy()
    bins = np.linspace(P_LO[I_LOGF], P_HI[I_LOGF], 11)
    centers = 0.5 * (bins[:-1] + bins[1:])
    for name in [M_SMOOTH, M_S1, M_S2, M_HMC, M_PIPE]:
        r = posts[name].mean().cpu().numpy() - truth_np
        med = [np.median(r[(lf_np >= a) & (lf_np < b)]) for a, b in zip(bins[:-1], bins[1:])]
        ax.plot(centers, med, "-o", color=METHOD_COLORS[name], lw=2.5, label=name)
    ax.axhline(0, color="black", ls="--", lw=1.5)
    ax.set_xlabel(r"True burst mass fraction $\log_{10} f_{\rm burst}$")
    ax.set_ylabel("Median (predicted $-$ true) mass (dex)")
    ax.set_title(f"A. Mass bias vs burst strength ({n_test} test galaxies)", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)

    ax = axes[0, 1]
    pool = torch.nonzero(~fast_te).squeeze(1)
    if len(pool) == 0:
        pool = torch.arange(n_test, device=m_te.device)
    gal = int(pool[torch.randint(len(pool), (1,), generator=torch.Generator().manual_seed(seed0))].item())
    tr = s3_te["trace"][gal].cpu().numpy()
    for c in range(tr.shape[0]):
        ax.plot(tr[c], lw=0.9, alpha=0.75)
    ax.axvspan(0, N_WARMUP, color="gray", alpha=0.15, label="Warm-up (discarded)")
    ax.axhline(truth_np[gal], color="black", ls="--", lw=2, label="True mass")
    ax.axhline(
        posts[M_S1].mean()[gal].item(),
        color="#7f7f7f",
        ls="-.",
        lw=2,
        label="Stage 1 mean (chains start here)",
    )
    ax.set_xlabel("HMC iteration (first pass)")
    ax.set_ylabel(r"$\log_{10}(M_\star/M_\odot)$" + f", {tr.shape[0]} chains")
    ax.set_title(
        f"B. Random galaxy sent to HMC (#{gal}): R-hat {s3_te['rhat_first'][gal]:.3f}"
        + (f" -> {s3_te['rhat'][gal]:.3f} after re-run" if s3_te["rerun"][gal] else ""),
        fontsize=15,
        fontweight="bold",
    )
    ax.legend(fontsize=10.5, loc="best")
    ax.grid(True, linestyle=":", alpha=0.5)

    ax = axes[1, 0]
    for name in [M_SMOOTH, M_S1, M_S2, M_HMC, M_PIPE]:
        row = df_metrics[df_metrics["Method"] == name].iloc[0]
        ax.plot(
            [100 * lv for lv in LEVELS],
            [100 * row[f"cover {round(100 * lv)}%"] for lv in LEVELS],
            "-o",
            color=METHOD_COLORS[name],
            lw=2.5,
            label=name,
        )
    ax.plot([40, 100], [40, 100], "k--", lw=1.5)
    ax.set_xlabel("Stated interval width (%)")
    ax.set_ylabel("How often the interval holds the true mass (%)")
    ax.set_title("C. Calibration: on the dashed line is perfect", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)

    ax = axes[1, 1]
    vals, errs_bar = df_metrics["RMSE (dex)"].values, df_metrics["RMSE +/- (dex)"].values
    ax.bar(
        range(len(METHODS)),
        vals,
        yerr=errs_bar,
        capsize=5,
        color=[METHOD_COLORS[m] for m in METHODS],
        edgecolor="black",
    )
    for i in range(len(METHODS)):
        ax.text(
            i,
            vals[i] * 1.03 + 0.004,
            f"{vals[i]:.3f}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels([m.replace(": ", ":\n").replace(" + ", "\n+ ") for m in METHODS], fontsize=9)
    ax.set_ylim(0, vals.max() * 1.25)
    ax.set_ylabel("RMSE (dex)")
    ax.set_title(f"D. Test-set RMSE, {n_seeds}-seed ensembles (bootstrap errors)", fontsize=15, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    _finish(fig, save_path, show=show)


def plot_unseen_physics(df_ood: pd.DataFrame, save_path: Path, show: bool = False) -> None:
    """Figure 4 in paper: RMSE and diagnostic flag rates under unseen physics."""
    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    ax = axes[0]
    width = 0.2
    for j, name in enumerate(OOD_METHODS):
        ax.bar(
            np.arange(len(df_ood)) + (j - 1.5) * width,
            df_ood[f"{name.split(':')[0]} RMSE"],
            width,
            color=METHOD_COLORS[name],
            edgecolor="black",
            label=name,
        )
    ax.set_xticks(range(len(df_ood)))
    ax.set_xticklabels([s.replace(" (", "\n(").replace("_", " ") for s in df_ood["Test set"]], fontsize=11)
    ax.set_ylabel("RMSE (dex)")
    ax.set_title("Accuracy when the physics is wrong", fontsize=15, fontweight="bold")
    ax.legend(fontsize=10.5)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    ax = axes[1]
    ax.bar(
        np.arange(len(df_ood)) - 0.2,
        df_ood["poor fit (p<0.01) %"],
        0.4,
        color="#1f77b4",
        edgecolor="black",
        label="Flagged by Stage 3's fit check",
    )
    ax.bar(
        np.arange(len(df_ood)) + 0.2,
        df_ood["outside range %"],
        0.4,
        color="#7f7f7f",
        edgecolor="black",
        label="Outside the networks' training range",
    )
    ax.set_xticks(range(len(df_ood)))
    ax.set_xticklabels([s.replace(" (", "\n(").replace("_", " ") for s in df_ood["Test set"]], fontsize=11)
    ax.set_ylabel("Galaxies flagged (%)")
    ax.set_title("Does anything warn that the model is wrong?", fontsize=15, fontweight="bold")
    ax.legend(fontsize=10.5)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    _finish(fig, save_path, show=show)


def plot_learning_curve(df_lc: pd.DataFrame, lc_test_n: int, save_path: Path, show: bool = False) -> None:
    """Learning curve across training-set fractions."""
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for name in LC_METHODS:
        d = df_lc[df_lc["Method"] == name]
        ax.errorbar(
            d["Training galaxies"],
            d["RMSE (dex)"],
            yerr=d["RMSE +/- (dex)"],
            fmt="-o",
            lw=2.5,
            capsize=5,
            color=METHOD_COLORS[name],
            label=name,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Training galaxies")
    ax.set_ylabel("RMSE (dex)")
    ax.set_title(f"Learning curve ({lc_test_n} test galaxies)", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.tight_layout()
    _finish(fig, save_path, show=show)


def plot_real_galaxies(
    out: pd.DataFrame,
    usable: pd.Series,
    chk: pd.DataFrame,
    rho_real: float,
    save_path: Path,
    show: bool = False,
) -> None:
    """Figure 5 in paper: real JWST pipeline vs smooth masses, mass shift histogram, and H-alpha EW check."""
    good = out[usable]
    bad = out[~usable]
    if len(good) == 0:
        return

    fig, axes = plt.subplots(1, 3, figsize=(23, 6.5))
    ax = axes[0]
    ax.errorbar(
        good["mass_smooth_npe"],
        good["mass_pipeline"],
        yerr=np.clip(
            [
                good["mass_pipeline"] - good["mass_pipeline_lo"],
                good["mass_pipeline_hi"] - good["mass_pipeline"],
            ],
            0,
            None,
        ),
        fmt="o",
        ms=5,
        lw=0.8,
        alpha=0.6,
        color="#9467bd",
        label="Used in the summary",
    )
    if len(bad):
        ax.scatter(
            bad["mass_smooth_npe"],
            bad["mass_pipeline"],
            marker="x",
            color="#d62728",
            s=40,
            label="Out of range, poor fit or LRD-like",
        )
    lim = [
        float(out[["mass_smooth_npe", "mass_pipeline"]].min().min()) - 0.2,
        float(out[["mass_smooth_npe", "mass_pipeline"]].max().max()) + 0.2,
    ]
    ax.plot(lim, lim, "k--", lw=1.5)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(r"Smooth-only NPE $\log_{10}(M_\star/M_\odot)$")
    ax.set_ylabel(r"Pipeline $\log_{10}(M_\star/M_\odot)$")
    ax.set_title(
        f"{len(out)} real galaxies, {Z_RANGE[0]:.0f} $\\leq$ z $\\leq$ {Z_RANGE[1]:.0f}",
        fontsize=15,
        fontweight="bold",
    )
    ax.legend(fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)

    ax = axes[1]
    for col, label, color in [
        ("mass_stage1", M_S1, METHOD_COLORS[M_S1]),
        ("mass_stage2", M_S2, METHOD_COLORS[M_S2]),
        ("mass_pipeline", M_PIPE, METHOD_COLORS[M_PIPE]),
    ]:
        ax.hist(
            good[col] - good["mass_smooth_npe"],
            bins=25,
            histtype="step",
            lw=2.5,
            color=color,
            label=label,
        )
    ax.axvline(0, color="black", ls="--", lw=1.5)
    ax.set_xlabel("Mass shift relative to the smooth-only NPE (dex)")
    ax.set_ylabel("Galaxies")
    ax.set_title("How much the burst-aware methods move the mass", fontsize=15, fontweight="bold")
    ax.legend(fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.5)

    ax = axes[2]
    if len(chk):
        ax.scatter(chk["log_burst_ssfr"], chk["ha_ew_rest_used"], s=25, alpha=0.6, color="#9467bd")
        ax.set_yscale("log")
    ax.set_xlabel(r"Inferred burst strength $\log_{10}(f_{\rm burst}/t_{\rm burst})$ (per Gyr)")
    ax.set_ylabel(r"Measured H$\alpha$+[NII] equivalent width, rest frame ($\AA$)")
    ax.set_title(f"Photometry vs spectroscopy (Spearman $\\rho$ = {rho_real:+.2f})", fontsize=15, fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)

    plt.tight_layout()
    _finish(fig, save_path, show=show)


def plot_weibel2024_comparison(
    good: pd.DataFrame,
    ew: pd.DataFrame,
    save_path: Path,
    show: bool = False,
) -> None:
    """Figure 6 in paper: comparison against Weibel et al. (2024) Bagpipes masses."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    lim = [
        np.nanpercentile(good["logm_w24"], 1) - 0.3,
        np.nanpercentile(good["logm_w24"], 99) + 0.3,
    ]
    ax[0].scatter(
        good["logm_w24"], good["mass_smooth_npe"], s=12, alpha=0.5, color="#d62728", label="Smooth-only NPE"
    )
    ax[0].scatter(
        good["logm_w24"], good["mass_pipeline"], s=12, alpha=0.5, color="#9467bd", label="Burst-aware pipeline"
    )
    ax[0].plot(lim, lim, "k--", lw=1)
    ax[0].set(
        xlim=lim,
        ylim=lim,
        xlabel=r"Weibel+24 Bagpipes $\log_{10}(M_\star/M_\odot)$",
        ylabel=r"This work $\log_{10}(M_\star/M_\odot)$",
        title=f"{len(good)} galaxies in both samples",
    )
    ax[0].legend()

    if len(ew) >= 10:
        x = np.log10(ew["ha_ew_rest_used"])
        ax[1].scatter(x, ew["d_smooth"], s=16, alpha=0.6, color="#d62728", label="Smooth-only - W24")
        ax[1].scatter(x, ew["d_pipe"], s=16, alpha=0.6, color="#9467bd", label="Burst-aware - W24")
        for col_name, col in [("d_smooth", "#d62728"), ("d_pipe", "#9467bd")]:
            b = pd.qcut(x, min(5, max(1, len(ew) // 10)), duplicates="drop")
            g = ew.groupby(b, observed=True)[col_name].median()
            ax[1].plot([iv.mid for iv in g.index], g.values, "-o", color=col, lw=2)
        ax[1].axhline(0, color="k", ls="--", lw=1)
        ax[1].set(
            xlabel=r"Measured H$\alpha$+[NII] EW, rest frame, $\log_{10}(\AA)$",
            ylabel="Mass difference (dex)",
            title="Difference vs spectroscopic burst indicator",
        )
        ax[1].legend()

    plt.tight_layout()
    _finish(fig, save_path, show=show)


def plot_pipeline_flowchart(save_path: Path, show: bool = False) -> None:
    """Figure 1 in paper: architectural overview of the three-stage burst-aware pipeline."""
    plt.rcParams.update({"font.family": "serif"})
    fig, ax = plt.subplots(figsize=(14.5, 4.0))
    ax.set_xlim(0.0, 16.5)
    ax.set_ylim(0.4, 4.6)
    ax.axis("off")

    def draw_box(cx, cy, w, h, title, body, fill="#ffffff", lw=1.1):
        rect = Rectangle((cx - w / 2, cy - h / 2), w, h, facecolor=fill, edgecolor="#000000", linewidth=lw)
        ax.add_patch(rect)
        ax.text(cx, cy + h * 0.25, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#000000")
        ax.text(cx, cy - h * 0.14, body, ha="center", va="center", fontsize=9.3, color="#111111", linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.25,head_length=0.35",
                color="#000000",
                lw=1.1,
                shrinkA=0,
                shrinkB=0,
            ),
        )

    draw_box(
        1.3, 2.5, 2.2, 1.7,
        "JWST Inputs",
        "8-band NIRCam fluxes\nSpectroscopic redshift\n(z = 5 to 7)",
        fill="#f5f5f5",
    )
    draw_box(4.3, 3.6, 2.5, 1.35, "Stage 1: NPE Flow", "5-seed normalizing flow\n1,000 candidate proposals")
    draw_box(4.3, 1.4, 2.5, 1.35, "Stage 2: MassBurstNet", "5-seed regression MLP\nDirect mass & burst estimate")

    ax.plot([2.4, 2.72], [2.5, 2.5], color="#000000", lw=1.1)
    ax.plot([2.72, 2.72], [1.4, 3.6], color="#000000", lw=1.1)
    arrow(2.72, 3.6, 3.05, 3.6)
    arrow(2.72, 1.4, 3.05, 1.4)

    draw_box(
        7.5, 2.5, 2.6, 1.7,
        "Stage 3: SED Emulator",
        "3-layer MLP emulator\nImportance-sampling\nlikelihood weights",
    )

    ax.plot([5.55, 5.88], [3.6, 3.6], color="#000000", lw=1.1)
    ax.plot([5.55, 5.88], [1.4, 1.4], color="#000000", lw=1.1)
    ax.plot([5.88, 5.88], [1.4, 3.6], color="#000000", lw=1.1)
    arrow(5.88, 2.5, 6.2, 2.5)

    dx, dy, dw, dh = 10.1, 2.5, 1.5, 1.25
    diamond = Polygon(
        [(dx, dy + dh / 2), (dx + dw / 2, dy), (dx, dy - dh / 2), (dx - dw / 2, dy)],
        closed=True,
        facecolor="#f5f5f5",
        edgecolor="#000000",
        linewidth=1.1,
    )
    ax.add_patch(diamond)
    ax.text(dx, dy, "ESS >= 20?", ha="center", va="center", fontsize=9.5, fontweight="bold")
    arrow(8.8, 2.5, 9.35, 2.5)

    draw_box(12.3, 3.6, 2.1, 1.3, "Fast Path", "Keep weighted draws\n(fast posterior)")
    draw_box(12.3, 1.4, 2.1, 1.3, "4-Chain HMC", "PyTorch HMC sampler\n(600 posterior draws)")

    ax.plot([10.1, 10.1], [3.125, 3.6], color="#000000", lw=1.1)
    arrow(10.1, 3.6, 11.25, 3.6)
    ax.text(10.55, 3.75, "Yes", fontsize=9, ha="center")

    ax.plot([10.1, 10.1], [1.875, 1.4], color="#000000", lw=1.1)
    arrow(10.1, 1.4, 11.25, 1.4)
    ax.text(10.55, 1.1, "No", fontsize=9, ha="center")

    draw_box(
        15.1, 2.5, 2.3, 1.9,
        "Post-Processing",
        "H-alpha EW reweighting\nFilter out OOD, poor fits,\nand Little Red Dots\n-> Clean Catalog",
        fill="#f5f5f5",
    )

    ax.plot([13.35, 13.65], [3.6, 3.6], color="#000000", lw=1.1)
    ax.plot([13.35, 13.65], [1.4, 1.4], color="#000000", lw=1.1)
    ax.plot([13.65, 13.65], [1.4, 3.6], color="#000000", lw=1.1)
    arrow(13.65, 2.5, 13.95, 2.5)

    plt.tight_layout()
    _finish(fig, save_path, show=show, dpi=300, bbox_inches="tight")