"""Physical constants, prior bounds, noise parameters, and run directory configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import torch

# ---- JWST NIRCam bands (in wavelength order) ---------------------------------
BANDS: List[str] = ["f090w", "f115w", "f150w", "f200w", "f277w", "f356w", "f410m", "f444w"]
EXTRA_BANDS: List[str] = ["f090w", "f410m"]
CORE_BANDS: List[str] = [b for b in BANDS if b not in EXTRA_BANDS]
ERR_COLS: List[str] = [f"e_{b}" for b in BANDS]
RESID_COLS: List[str] = [f"resid_{b}" for b in BANDS]

N_BANDS: int = len(BANDS)
EXTRA_IDX: List[int] = [BANDS.index(b) for b in EXTRA_BANDS]
CORE_IDX: List[int] = [BANDS.index(b) for b in CORE_BANDS]
I_F444: int = BANDS.index("f444w")
I_F090: int = BANDS.index("f090w")

F090W_ZMAX: float = 5.5       # Above this z, F090W holds the Lyman-alpha break and is masked
P_MISSING_EXTRA: float = 0.3  # Chance each extra band is absent for a simulated galaxy

# ---- Physical model parameters & prior bounds --------------------------------
PARAMS: List[str] = [
    "log_mass",    # surviving stellar mass log10(M*/M_sun); power-law prior inside box
    "age",         # host age (Gyr)
    "Av",          # Salim dust attenuation (mag)
    "log_fburst",  # log10 burst mass fraction
    "log_tburst",  # log10 burst duration (Gyr)
    "log_Z",       # log10 metallicity (Z/Z_sun), shared by host and burst
    "log_tau",     # log10 host e-folding timescale (Gyr)
    "log_U",       # nebular ionization parameter
    "dust_delta",  # Salim dust-law slope deviation relative to Calzetti
]
P_LO: List[float] = [
    7.0,
    0.05,
    0.0,
    -3.0,
    math.log10(0.003),
    math.log10(0.05),
    math.log10(0.1),
    -3.5,
    -0.6,
]
P_HI: List[float] = [
    11.5,
    0.70,
    2.5,
    -0.5,
    math.log10(0.05),
    math.log10(1.0),
    math.log10(3.0),
    -1.5,
    0.3,
]
SMOOTH_IDX: List[int] = [0, 1, 2, 5, 6, 7, 8]  # smooth-only model excludes burst parameters
N_PAR: int = len(PARAMS)
I_MASS: int = 0
I_LOGF: int = 3
I_LOGTB: int = 4

Z_RANGE: Tuple[float, float] = (5.0, 7.0)
Z_CENTER: float = 6.0
Z_HALF: float = 1.0
T_BC: float = 0.01           # Birth-cloud lifetime (Gyr), fixed
MASS_SLOPE: float = 0.8      # Mass function: dN/dlogM ~ M^-MASS_SLOPE
DETECT_SNR: float = 5.0      # Detection cut: >= DETECT_MIN_BANDS core bands at >= DETECT_SNR
DETECT_MIN_BANDS: int = 2

# ---- Noise model (linear flux, micro-Jy) & spectroscopy settings -------------
DEPTH_RANGE: Tuple[float, float] = (27.0, 30.0)
BAND_JITTER: float = 0.5
SYS_FRAC: float = 0.10       # 10% calibration floor
DEPTH_REF: float = 28.5      # Sets network input flux scaling only
SIG_REF: float = 3631e6 * 10.0 ** (-0.4 * DEPTH_REF) / 5.0
LN10: float = math.log(10.0)

HA_FRAC_ERR: float = 0.15
HA_SIG_FLOOR: float = 0.3    # 1e-18 erg/s/cm^2
EW_FLOOR_DEX: float = 0.10
EW_REST_RANGE: Tuple[float, float] = (5.0, 5000.0)
EW_MIN_SN: float = 3.0
EW_UNKNOWN_SIG_DEX: float = 0.20
EW_UNKNOWN_MIN_REST: float = 20.0
ERR_SCALE_RANGE: Tuple[float, float] = (1.0, 3.0)

# ---- Inference, routing & evaluation constants -------------------------------
NPE_HIDDEN: int = 64
NPE_TRANSFORMS: int = 5
RHAT_TARGET: float = 1.01
N_WARMUP: int = 200
LEVELS: List[float] = [0.50, 0.68, 0.90, 0.95]

# ---- Method display labels & plot palette ------------------------------------
M_SMOOTH = "Smooth-only NPE"
M_S1 = "Stage 1: burst-aware NPE"
M_S2 = "Stage 2: regression"
M_FAST = "Fast path: reweighted Stage 1"
M_HMC = "Stage 3: HMC, every galaxy"
M_PIPE = "Pipeline: fast path + HMC"
M_HA = "Stage 3 + H-alpha flux"
M_EW = "Stage 3 + H-alpha EW"

METHODS: List[str] = [M_SMOOTH, M_S1, M_S2, M_FAST, M_HMC, M_PIPE, M_HA, M_EW]
OOD_METHODS: List[str] = [M_S1, M_S2, M_HMC, M_PIPE]
LC_METHODS: List[str] = [M_S1, M_S2, M_HMC]

METHOD_COLORS = dict(
    zip(
        METHODS,
        ["#d62728", "#7f7f7f", "#2ca02c", "#ff7f0e", "#1f77b4", "#9467bd", "#17becf", "#bcbd22"],
    )
)

# ---- Unseen-physics stress-test variants -------------------------------------
BAGPIPES_VARIANTS = ("two_bursts", "birth_cloud_dust")
OOD_VARIANTS = {
    "two_bursts": "a second, older burst (50-150 Myr ago, inside the host's age; +25% of the mass formed)",
    "birth_cloud_dust": "stars younger than 10 Myr three times more attenuated",
    "agn_power_law": "a red AGN continuum (wavelength^2) adding 30-100% to the F444W flux",
    "agn_steep": "a steeper AGN continuum (wavelength^3) adding 30-100% to the F444W flux",
}


@dataclass
class RunConfig:
    """Mutable run-level settings and filesystem layout."""

    output_dir: Path = Path("./outputs")
    quick_test: bool = False
    n_sim: int | None = None
    seeds: List[int] = field(default_factory=list)
    device_preference: str = "auto"
    run_learning_curve: bool = False
    use_dja: bool = True
    real_catalog_csv: Path | None = None
    exclude_lensed: bool = True
    max_match_arcsec: float = 0.3
    show_plots: bool = False

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir).resolve()
        if self.n_sim is None:
            self.n_sim = 3000 if self.quick_test else 50000
        if not self.seeds:
            self.seeds = [42] if self.quick_test else [42, 101, 2026, 7, 1234]
        if self.real_catalog_csv is not None:
            self.real_catalog_csv = Path(self.real_catalog_csv).resolve()

    @property
    def run_tag(self) -> str:
        return f"v9_N{self.n_sim}"

    @property
    def n_emu_extra(self) -> int:
        return 2 * int(self.n_sim)

    @property
    def npe_max_epochs(self) -> int:
        return 40 if self.quick_test else 300

    @property
    def s2_max_epochs(self) -> int:
        return 40 if self.quick_test else 300

    @property
    def emu_max_epochs(self) -> int:
        return 60 if self.quick_test else 600

    @property
    def n_is(self) -> int:
        return 400 if self.quick_test else 1000

    @property
    def n_ood(self) -> int:
        return 200 if self.quick_test else 600

    @property
    def lc_fractions(self) -> List[float]:
        return [0.25, 0.5] if self.quick_test else [0.125, 0.25, 0.5]

    @property
    def lc_test_max(self) -> int:
        return 200 if self.quick_test else 600

    @property
    def data_dir(self) -> Path:
        return self.output_dir / "data"

    @property
    def ckpt_dir(self) -> Path:
        return self.output_dir / "checkpoints"

    @property
    def res_dir(self) -> Path:
        return self.output_dir / "results"

    @property
    def filters_dir(self) -> Path:
        return self.output_dir / "filters"

    @property
    def s3_cache_dir(self) -> Path:
        return self.data_dir / f"stage3_cache_{self.run_tag}"

    @property
    def run_log_path(self) -> Path:
        return self.res_dir / f"run_log_{self.run_tag}.txt"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.ckpt_dir, self.res_dir, self.filters_dir, self.s3_cache_dir):
            d.mkdir(parents=True, exist_ok=True)

    def resolve_device(self) -> str:
        if self.device_preference == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device_preference