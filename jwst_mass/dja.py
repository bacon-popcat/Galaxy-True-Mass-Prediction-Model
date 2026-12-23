"""DAWN JWST Archive (DJA) v4.4 download, selection cuts, and real-catalog preprocessing."""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from jwst_mass.config import (
    BAND_JITTER,
    BANDS,
    CORE_BANDS,
    DEPTH_RANGE,
    DETECT_MIN_BANDS,
    DETECT_SNR,
    ERR_COLS,
    EW_FLOOR_DEX,
    EW_MIN_SN,
    EW_REST_RANGE,
    EW_UNKNOWN_MIN_REST,
    EW_UNKNOWN_SIG_DEX,
    EXTRA_BANDS,
    EXTRA_IDX,
    F090W_ZMAX,
    I_F090,
    I_F444,
    LN10,
    SIG_REF,
    Z_RANGE,
)
from jwst_mass.simulator import to_features

DJA_URLS = [
    "https://zenodo.org/records/15472354/files/dja_msaexp_emission_lines_v4.4.csv.gz?download=1",
    "https://s3.amazonaws.com/msaexp-nirspec/extractions/dja_msaexp_emission_lines_v4.4.csv.gz",
]
LENSED_ROOTS = r"^(?:abell|macs|rxj|smacs|snh0pe|spt0615|stark|uncover|whl|glimpse)"


def fetch_dja_table(data_dir: Path, log=print) -> Path:
    """Download the DJA NIRSpec Merged Table v4.4 (~130 MB) into `data_dir` if not already present."""
    dja_local = data_dir / "dja_msaexp_emission_lines_v4.4.csv.gz"
    if dja_local.exists():
        return dja_local
    last_err = None
    for url in DJA_URLS:
        if Path(str(url)).exists():
            return Path(str(url))
        try:
            log(f"Downloading {str(url).split('?')[0]} (about 130 MB, this can take a few minutes) ...")
            urllib.request.urlretrieve(url, dja_local)
            return dja_local
        except Exception as err:
            last_err = err
            log(f"  could not download it: {type(err).__name__}: {err}")
            if dja_local.exists():
                dja_local.unlink()
    raise RuntimeError("Could not download the DJA table from any source") from last_err


def build_dja_catalog(
    out_path: Path,
    data_dir: Path,
    max_match_arcsec: float = 0.3,
    exclude_lensed: bool = True,
    log=print,
) -> Path:
    """Filter the DJA table to grade-3 z = 5-7 galaxies with all six core NIRCam bands."""
    table = fetch_dja_table(data_dir, log=log)
    header = list(pd.read_csv(table, nrows=0, compression="gzip").columns)

    ha_flux = next((c for c in header if re.fullmatch(r"line_h(a|alpha)(_?nii)?", c, re.I)), None)
    ha_err = f"{ha_flux}_err" if ha_flux and f"{ha_flux}_err" in header else None
    ha_ew = next((c for c in header if re.fullmatch(r"(eqw|ew)(_?50)?_h(a|alpha)(_?nii)?", c, re.I)), None)
    ha_ew_err = next(
        (c for c in header if ha_ew and re.fullmatch(re.escape(ha_ew) + r"_?err", c, re.I)), None
    )
    ew_line = re.sub(r"^(eqw|ew)(_?50)?_", "line_", ha_ew, flags=re.I) if ha_ew else None
    ew_line = ew_line if ew_line in header else None
    ew_line_err = f"{ew_line}_err" if ew_line and f"{ew_line}_err" in header else None

    log(
        f"H-alpha columns found: flux = {ha_flux}, error = {ha_err}, equivalent width = {ha_ew} "
        f"(its error: {ha_ew_err}; its line flux: {ew_line}, error {ew_line_err})"
    )
    if ha_flux is None and ha_ew is None:
        log(
            "  none recognised; columns mentioning 'ha': "
            + ", ".join(c for c in header if re.search(r"(^|_)ha(_|$)", c))[:400]
        )

    f_cols = [f"phot_{b}_tot_1" for b in BANDS]
    e_cols = [f"phot_{b}_etot_1" for b in BANDS]
    core_f = [f"phot_{b}_tot_1" for b in CORE_BANDS]
    core_e = [f"phot_{b}_etot_1" for b in CORE_BANDS]
    cols = (
        ["objid", "root", "ra", "dec", "grade", "z_best", "phot_dr", "file_phot", "id_phot", "z_phot", "phot_mass"]
        + f_cols
        + e_cols
        + list(dict.fromkeys(c for c in (ha_flux, ha_err, ha_ew, ha_ew_err, ew_line, ew_line_err) if c))
    )
    tab = pd.read_csv(table, usecols=cols, compression="gzip", low_memory=False)

    steps = [
        ("spectra in the table", pd.Series(True, index=tab.index)),
        ("robust redshift (grade 3)", tab["grade"] == 3),
        (f"{Z_RANGE[0]} <= z <= {Z_RANGE[1]}", tab["z_best"].between(*Z_RANGE)),
        (f"photometric match within {max_match_arcsec} arcsec", tab["phot_dr"] <= max_match_arcsec),
        (
            "all six core bands measured",
            np.isfinite(tab[core_f + core_e]).all(axis=1) & (tab[core_e] > 0).all(axis=1),
        ),
    ]
    if exclude_lensed:
        steps.append(
            ("not in a lensing-cluster field", ~tab["root"].astype(str).str.contains(LENSED_ROOTS, regex=True))
        )

    keep = pd.Series(True, index=tab.index)
    for label, mask in steps:
        keep &= mask.fillna(False)
        log(f"  {int(keep.sum()):>6d}  {label}")

    sel = tab[keep].drop_duplicates(subset=["file_phot", "id_phot"]).drop_duplicates(subset="objid")
    log(f"  {len(sel):>6d}  unique galaxies")

    out = pd.DataFrame(
        {
            "id": "dja_" + sel["objid"].astype(int).astype(str),
            "z_spec": sel["z_best"],
            "ra": sel["ra"],
            "dec": sel["dec"],
            "field": sel["root"],
        }
    )
    for b, fc, ec in zip(BANDS, f_cols, e_cols):
        out[b], out[f"e_{b}"] = sel[fc].values, sel[ec].values
    for name, col in [
        ("ha_flux", ha_flux),
        ("ha_err", ha_err),
        ("ha_ew", ha_ew),
        ("ha_ew_err", ha_ew_err),
        ("ha_ew_line_flux", ew_line),
        ("ha_ew_line_err", ew_line_err),
    ]:
        out[name] = sel[col].values if col else np.nan
    out["z_phot"] = sel["z_phot"].values
    pm = sel["phot_mass"].values.astype(float)
    out["log_mass_eazy"] = np.where(pm > 0, np.log10(np.where(pm > 0, pm, 1.0)), np.nan)
    out.to_csv(out_path, index=False)
    return out_path


def load_real_catalog(catalog_csv: Path, device: str, log=print) -> dict:
    """Validate and preprocess a real JWST photometric/spectroscopic catalog into model tensors."""
    cat = pd.read_csv(catalog_csv)
    need_cols = ["id", "z_spec"] + CORE_BANDS + [f"e_{b}" for b in CORE_BANDS]
    missing_cols = [c for c in need_cols if c not in cat.columns]
    if missing_cols:
        raise ValueError(f"Catalog is missing columns: {missing_cols}")

    optional_cols = (
        EXTRA_BANDS
        + [f"e_{b}" for b in EXTRA_BANDS]
        + ["ha_flux", "ha_err", "ha_ew", "ha_ew_err", "ha_ew_line_flux", "ha_ew_line_err"]
    )
    for c in optional_cols:
        if c not in cat.columns:
            cat[c] = np.nan

    core_cols = CORE_BANDS + [f"e_{b}" for b in CORE_BANDS]
    ok = (
        cat["z_spec"].between(*Z_RANGE)
        & np.isfinite(cat[core_cols]).all(axis=1)
        & (cat[[f"e_{b}" for b in CORE_BANDS]] > 0).all(axis=1)
    )
    n_complete = int(ok.sum())
    snr_core = cat[CORE_BANDS].values / cat[[f"e_{b}" for b in CORE_BANDS]].values
    ok &= (snr_core >= DETECT_SNR).sum(axis=1) >= DETECT_MIN_BANDS
    log(
        f"{n_complete} of {len(cat)} catalog rows have {Z_RANGE[0]} <= z <= {Z_RANGE[1]} and all six core bands; "
        f"{int(ok.sum())} also pass the detection cut used in the simulations"
    )
    cat = cat[ok].reset_index(drop=True)

    fv = cat[BANDS].values.astype(float)
    ev = cat[ERR_COLS].values.astype(float)
    av_np = np.isfinite(fv) & np.isfinite(ev) & (ev > 0)
    av_np[:, I_F090] &= cat["z_spec"].values <= F090W_ZMAX

    f_real = torch.tensor(np.where(av_np, fv, 0.0), dtype=torch.float32, device=device)
    e_real = torch.tensor(np.where(av_np, ev, SIG_REF), dtype=torch.float32, device=device)
    av_real = torch.tensor(av_np, device=device)
    z_real = torch.tensor(cat["z_spec"].values, dtype=torch.float32, device=device)
    x_real = to_features(f_real, e_real, av_real, z_real)

    log(
        "Extra bands present: "
        + ", ".join(f"{b.upper()} {100 * av_np[:, i].mean():.0f}%" for b, i in zip(EXTRA_BANDS, EXTRA_IDX))
    )
    depth_real = -2.5 * np.log10(5.0 * ev[av_np] / 3631e6)
    d_lo, d_hi = DEPTH_RANGE[0] - BAND_JITTER, DEPTH_RANGE[1] + BAND_JITTER
    frac_out = float(np.mean((depth_real < d_lo) | (depth_real > d_hi)))
    log(
        f"Catalog 5-sigma depths: median {np.median(depth_real):.1f} AB; "
        f"{100 * frac_out:.0f}% of measurements outside the simulated {d_lo:.1f}-{d_hi:.1f} AB"
    )
    if frac_out > 0.1:
        log(
            "WARNING: many measurements are outside the simulated depth range. Widen DEPTH_RANGE "
            "in config.py and re-run before trusting the masses below."
        )

    # Little Red Dot colour cuts
    with np.errstate(divide="ignore", invalid="ignore"):
        c_277_444 = 2.5 * np.log10(cat["f444w"].values / cat["f277w"].values)
        c_150_200 = 2.5 * np.log10(cat["f200w"].values / cat["f150w"].values)
    lrd_like = (c_277_444 > 1.0) & (c_150_200 < 0.5)

    # H-alpha + [NII] equivalent width quality cuts
    ew_meas = cat["ha_ew"].values.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ha_sn = cat["ha_flux"].values.astype(float) / cat["ha_err"].values.astype(float)
        ew_rest = ew_meas / (1.0 + cat["z_spec"].values)
        col_f = lambda c: cat[c].values.astype(float)
        ew_sn = col_f("ha_ew") / col_f("ha_ew_err")
        ew_sn = np.where(np.isfinite(ew_sn), ew_sn, col_f("ha_ew_line_flux") / col_f("ha_ew_line_err"))
        ew_sn = np.where(np.isfinite(ew_sn), ew_sn, ha_sn)
        known = np.isfinite(ew_sn)
        in_range = np.isfinite(ew_meas) & (ew_rest > EW_REST_RANGE[0]) & (ew_rest < EW_REST_RANGE[1])
        use_ew = in_range & np.where(known, ew_sn >= EW_MIN_SN, ew_rest >= EW_UNKNOWN_MIN_REST)
        log_ew_np = np.where(use_ew, np.log10(np.where(use_ew, ew_meas, 1.0)), np.nan)
        meas_sig = np.where(
            known, 1.0 / (LN10 * np.where(known & (ew_sn > 0), ew_sn, 1.0)), EW_UNKNOWN_SIG_DEX
        )
        ew_sig_np = np.sqrt(meas_sig ** 2 + EW_FLOOR_DEX ** 2)

        flux_ratio = cat["ha_flux"].values.astype(float) / np.where(av_np[:, I_F444], fv[:, I_F444], np.nan)
    flux_ok = ~use_ew & np.isfinite(flux_ratio) & (flux_ratio > 0) & np.isfinite(ha_sn) & (ha_sn >= EW_MIN_SN)

    return {
        "cat": cat,
        "Fv": fv,
        "Ev": ev,
        "av_np": av_np,
        "F_real": f_real,
        "E_real": e_real,
        "av_real": av_real,
        "z_real": z_real,
        "x_real": x_real,
        "lrd_like": lrd_like,
        "c_277_444": c_277_444,
        "c_150_200": c_150_200,
        "ew_meas": ew_meas,
        "ew_rest": ew_rest,
        "known_ew_sn": known,
        "use_ew": use_ew,
        "log_ew_np": log_ew_np,
        "ew_sig_np": ew_sig_np,
        "flux_ratio": flux_ratio,
        "flux_ok": flux_ok,
    }