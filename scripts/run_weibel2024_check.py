#!/usr/bin/env python3
"""Outside check: compare burst-aware pipeline masses against Weibel et al. (2024) Bagpipes catalogs."""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import ascii as astropy_ascii
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

# Allow running directly as `python scripts/run_weibel2024_check.py` from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jwst_mass.plotting import plot_weibel2024_comparison
from jwst_mass.utils import configure_plotting, robust_sd

ZENODO_API_URL = "https://zenodo.org/api/records/13166668"
USER_AGENT = "jwst-burst-aware-mass/0.9.0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-match pipeline real-galaxy masses with Weibel et al. (2024) from Zenodo."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"), help="Project output directory.")
    parser.add_argument("--run-tag", type=str, default="v9_N50000", help="Pipeline run tag (default: v9_N50000).")
    parser.add_argument(
        "--results-csv",
        type=Path,
        default=None,
        help="Explicit path to real_galaxy_masses_<RUN_TAG>.csv (overrides --run-tag lookup).",
    )
    parser.add_argument("--match-arcsec", type=float, default=0.3, help="Sky cross-match radius in arcsec.")
    parser.add_argument(
        "--dz-max",
        type=float,
        default=0.05,
        help="Max allowed |z_W24 - z_spec| / (1 + z_spec) redshift disagreement.",
    )
    parser.add_argument("--show-plots", action="store_true", help="Display the figure interactively.")
    return parser.parse_args()


def _xyz(ra: pd.Series, dec: pd.Series) -> np.ndarray:
    ra_r, dec_r = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(dec_r) * np.cos(ra_r), np.cos(dec_r) * np.sin(ra_r), np.sin(dec_r)]


def _read_cat(path: Path) -> pd.DataFrame:
    table = astropy_ascii.read(path, guess=True, fast_reader=True)
    df = table.to_pandas()
    df.columns = [c.lower() for c in df.columns]
    df["w24_field"] = path.name.split("_")[0]
    return df


def download_weibel2024_catalogs(w24_dir: Path) -> pd.DataFrame:
    """Fetch Weibel et al. (2024) .cat files from Zenodo (cached locally) and concatenate them."""
    w24_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(ZENODO_API_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req) as resp:
        rec = json.load(resp)
    cat_files = [f for f in rec["files"] if f["key"].endswith(".cat") and "_ckc_" in f["key"]]
    for f in cat_files:
        dest = w24_dir / f["key"]
        if not dest.exists():
            print(f"Downloading {f['key']} ({f['size'] / 1e6:.0f} MB) ...")
            file_req = urllib.request.Request(f["links"]["self"], headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(file_req) as src, open(dest, "wb") as dst:
                dst.write(src.read())
    return pd.concat([_read_cat(w24_dir / f["key"]) for f in cat_files], ignore_index=True)


def main() -> None:
    args = parse_args()
    configure_plotting(show_plots=args.show_plots)

    project_dir = args.output_dir.resolve()
    res_dir = project_dir / "results"
    w24_dir = project_dir / "data" / "weibel2024"
    res_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Download & parse Weibel+24 catalogs ------------------------------
    w24 = download_weibel2024_catalogs(w24_dir)
    pick = lambda pats: next((c for p in pats for c in w24.columns if re.fullmatch(p, c)), None)
    c_mass = pick([r"stellar_mass_50", r".*stellar_mass.*_50", r"stellar_mass", r"log_?m_?star.*50"])
    c_z = pick([r"redshift_50", r".*redshift.*_50", r"z_phot_eazy"])
    c_meazy = pick([r"m_star_eazy"])
    print(
        f"W24: {len(w24)} objects in {w24['w24_field'].nunique()} fields; "
        f"columns used: mass = {c_mass}, redshift = {c_z}, EAZY mass = {c_meazy}"
    )
    if c_mass is None:
        raise RuntimeError(f"No stellar-mass column found in W24 catalogs. Columns: {w24.columns.tolist()}")

    w24["logm_w24"] = w24[c_mass].astype(float)
    if w24["logm_w24"].median() > 100:
        w24["logm_w24"] = np.log10(w24["logm_w24"].where(w24["logm_w24"] > 0))
    if c_meazy:
        v = w24[c_meazy].astype(float)
        w24["logm_eazy_w24"] = np.log10(v.where(v > 0)) if v.median() > 100 else v
    if "use_phot" in w24.columns:
        w24 = w24[w24["use_phot"].astype(float) == 1]

    # ---- 2. Match to our real-galaxy catalog ---------------------------------
    run_tag = args.run_tag
    if args.results_csv is not None:
        ours_path = args.results_csv.resolve()
    else:
        ours_path = res_dir / f"real_galaxy_masses_{run_tag}.csv"
        if not ours_path.exists():
            fallback = res_dir / "real_galaxy_masses_v9_N15000.csv"
            if fallback.exists():
                ours_path = fallback
                run_tag = "v9_N15000"
    if not ours_path.exists():
        raise FileNotFoundError(
            f"Could not find pipeline results at {ours_path}. "
            "Run scripts/run_pipeline.py first or pass --results-csv."
        )

    print(f"Using our results from {ours_path.name}")
    ours = pd.read_csv(ours_path)
    summary = ours["inside_training_range"] & ~ours["poor_fit"] & ~ours["lrd_like_colours"]
    ours = ours[summary & np.isfinite(ours["ra"]) & np.isfinite(ours["dec"])].reset_index(drop=True)

    ok = np.isfinite(w24["ra"]) & np.isfinite(w24["dec"]) & np.isfinite(w24["logm_w24"])
    w24 = w24[ok].reset_index(drop=True)
    dist, j = cKDTree(_xyz(w24["ra"], w24["dec"])).query(_xyz(ours["ra"], ours["dec"]))
    sep = np.degrees(2 * np.arcsin(np.clip(dist / 2, 0, 1))) * 3600

    matched_mask = sep < args.match_arcsec
    m = ours[matched_mask].reset_index(drop=True).copy()
    mw = w24.iloc[j[matched_mask]].reset_index(drop=True)
    m["sep_arcsec"] = sep[matched_mask]
    m["logm_w24"] = mw["logm_w24"].values
    m["w24_field"] = mw["w24_field"].values
    m["z_w24"] = mw[c_z].astype(float).values if c_z else np.nan
    if "logm_eazy_w24" in mw:
        m["logm_eazy_w24"] = mw["logm_eazy_w24"].values
    m["dz"] = (m["z_w24"] - m["z_spec"]).abs() / (1.0 + m["z_spec"])
    good = m[(m["dz"] < args.dz_max) & np.isfinite(m["logm_w24"])].copy()

    print(
        f'\nMatched {len(m)} of {len(ours)} summary galaxies within {args.match_arcsec}"; '
        f"{len(good)} also have a W24 redshift within {args.dz_max}(1+z) of the spectroscopic one "
        f"(W24 fit at photometric redshifts, so wrong-redshift masses are dropped). By field: "
        + ", ".join(f"{k} {v}" for k, v in good["w24_field"].value_counts().items())
    )

    # ---- 3. Compare masses ---------------------------------------------------
    rsd = lambda v: robust_sd(v, min_count=1)
    cols = [
        ("mass_smooth_npe", "Smooth-only NPE (this work)"),
        ("mass_pipeline", "Burst-aware pipeline (this work)"),
        ("mass_pipeline_with_ew", "Pipeline + H-alpha EW (this work)"),
    ]
    print("\nMass minus W24 Bagpipes mass (delayed-tau SFH):")
    for c, label in cols:
        if c in good.columns:
            d = good[c] - good["logm_w24"]
            print(f"   {label:36s} median {d.median():+.3f} dex, robust scatter {rsd(d):.3f} dex")
    if "logm_eazy_w24" in good.columns:
        d = good["logm_eazy_w24"] - good["logm_w24"]
        print(
            f"   {'W24 EAZY mass (their catalog)':36s} "
            f"median {d.median():+.3f} dex, robust scatter {rsd(d):.3f} dex"
        )

    good["d_smooth"] = good["mass_smooth_npe"] - good["logm_w24"]
    good["d_pipe"] = good["mass_pipeline"] - good["logm_w24"]
    good["d_corr"] = good["mass_pipeline"] - good["mass_smooth_npe"]

    ew = good[np.isfinite(good["ha_ew_rest_used"])].copy()
    print(
        f"\nDoes a smooth-history mass rise with H-alpha strength? ({len(ew)} matched galaxies with a usable "
        f"equivalent width; none of these masses used it)"
    )
    for c, label in [("d_smooth", "our smooth-only - W24"), ("d_pipe", "our burst-aware - W24")]:
        if len(ew) >= 10:
            r = spearmanr(np.log10(ew["ha_ew_rest_used"]), ew[c])
            print(f"   {label:28s} vs log EW: Spearman rho {r.statistic:+.2f} (p = {r.pvalue:.1e})")
    if len(ew) >= 15:
        ew["ew_bin"] = pd.qcut(ew["ha_ew_rest_used"], 3)
        tab = ew.groupby("ew_bin", observed=True).agg(
            n=("d_smooth", "size"),
            ew_rest_median=("ha_ew_rest_used", "median"),
            smooth_minus_w24=("d_smooth", "median"),
            burst_aware_minus_w24=("d_pipe", "median"),
            correction=("d_corr", "median"),
        )
        print(tab.round(3).to_string())

    if len(good) >= 10:
        r = spearmanr(good["log_burst_ssfr"], good["logm_w24"] - good["mass_pipeline"])
        print(
            f"\nW24 minus burst-aware mass vs our inferred burst strength (all {len(good)}): rho {r.statistic:+.2f} "
            f"(p = {r.pvalue:.1e}). Positive = W24's smooth fits give more mass where we infer stronger bursts."
        )
    for lo, hi in [(5.0, 6.0), (6.0, 7.0)]:
        s = good[(good["z_spec"] >= lo) & (good["z_spec"] < hi)]
        if len(s) >= 10:
            print(
                f"   z {lo}-{hi}: n {len(s)}, smooth - W24 {s['d_smooth'].median():+.3f}, "
                f"burst-aware - W24 {s['d_pipe'].median():+.3f} dex"
            )

    out_csv = res_dir / f"outside_check_w24_{run_tag}.csv"
    out_png = res_dir / f"outside_check_w24_{run_tag}.png"
    good.to_csv(out_csv, index=False)
    plot_weibel2024_comparison(good, ew, out_png, show=args.show_plots)
    print(f"\nSaved matched table to {out_csv} and figure to {out_png}")


if __name__ == "__main__":
    main()