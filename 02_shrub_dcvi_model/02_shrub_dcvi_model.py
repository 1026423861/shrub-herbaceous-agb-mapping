
































from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from matplotlib import font_manager
from matplotlib.patches import Patch
from scipy.sparse import csr_matrix
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

__version__ = "1.0.0"


def positive_int(value: str) -> int:

    parsed = int(value)
    if parsed < 2:
        raise argparse.ArgumentTypeError("value must be >= 2")
    return parsed


def positive_float(value: str) -> float:

    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the shrub DCVI analysis with nested cross-validation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data"),
        help="A CSV file or a directory recursively containing one CSV per shrub.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for tables, figures, logs, and reproducibility metadata.",
    )
    parser.add_argument("--outer-folds", type=positive_int, default=5)
    parser.add_argument("--inner-folds", type=positive_int, default=5)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--dpi", type=positive_int, default=600)
    parser.add_argument("--pixel-size-m", type=positive_float, default=0.05)
    parser.add_argument(
        "--max-agb",
        type=positive_float,
        default=None,
        help=(
            "Optional, pre-specified upper AGB exclusion limit. "
            "Omit to retain all positive AGB values."
        ),
    )
    parser.add_argument("--top-plots", type=int, default=5)
    parser.add_argument("--no-plots", action="store_true", help="Write tables only.")
    parser.add_argument(
        "--skip-input-hash",
        action="store_true",
        help="Skip SHA-256 hashing of input files when datasets are very large.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    args = parser.parse_args()
    if args.top_plots < 0:
        parser.error("--top-plots must be >= 0")
    return args


ARGS = parse_args()


K_OUTER = ARGS.outer_folds
K_INNER = ARGS.inner_folds
SEED = ARGS.seed
SHUFFLE_KF = True
CV_TAG = f"{K_OUTER}fold_nested"

ALPHA_MIN, ALPHA_MAX = 0.0, 2.0
BETA_MIN, BETA_MAX = -0.5, 0.5
COARSE_ALPHA_STEP = 0.20
COARSE_BETA_STEP = 0.10
FINE_RADIUS_A = 0.10
FINE_RADIUS_B = 0.05
FINE_ALPHA_STEP = 0.02
FINE_BETA_STEP = 0.01

PLOT_FIGURES = not ARGS.no_plots
TOPN_PLOTS = ARGS.top_plots
Y_FOCUS = None
AGB_MAX_ALLOW = ARGS.max_agb

INPUT_DIR = str(ARGS.input_dir.expanduser().resolve())
OUT_ROOT = str(ARGS.output_dir.expanduser().resolve())
os.makedirs(OUT_ROOT, exist_ok=True)


PREFERRED_FONT_FAMILY = "Times New Roman"


def resolve_font_family() -> str:

    windows_font_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for filename in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
        font_path = windows_font_dir / filename
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
    for family in (PREFERRED_FONT_FAMILY, "Liberation Serif", "DejaVu Serif"):
        try:
            font_manager.findfont(
                font_manager.FontProperties(family=family),
                fallback_to_default=False,
            )
            return family
        except ValueError:
            continue
    return "DejaVu Serif"


FONT_FAMILY = resolve_font_family()
BASE_FONT_SIZE = 15
AXIS_LABEL_FONT_SIZE = 18
RANK_AXIS_LABEL_FONT_SIZE = 22
BEST_VI_AXIS_LABEL_FONT_SIZE = 22
TITLE_FONT_SIZE = 18
SUBPLOT_TITLE_FONT_SIZE = 16
LEGEND_FONT_SIZE = 14
TICK_FONT_SIZE = 15
METRIC_TEXT_FONT_SIZE = 13
BAR_LABEL_FONT_SIZE = 12
BAR_LABEL_FONT_WEIGHT = "bold"
AXIS_LABEL_FONT_WEIGHT = "bold"
TITLE_FONT_WEIGHT = "bold"
TICK_LABEL_FONT_WEIGHT = "bold"
FIG_DPI = ARGS.dpi

RANK_BAR_FIGSIZE = (12, 6)
COMPARE_BAR_FIGSIZE = (18, 6.8)
SCATTER_FIGSIZE = (6.5, 6.5)
RESIDUAL_FIGSIZE = (10, 4.5)
METRIC_RANK_FIGSIZE = (16, 13)
MODEL_METRIC_FIGSIZE = (14, 10)
BEST_VI_POROSITY_FIGSIZE = (10.4, 9.0)

TOPN_SCATTER_POINT_SIZE = 44
MAIN_SCATTER_POINT_SIZE = 64
SCATTER_ALPHA = 0.88
SCATTER_EDGE_COLOR = "black"
SCATTER_EDGE_WIDTH = 0.8
REF_LINE_COLOR = "#D32F2F"
REF_LINE_STYLE = "--"
REF_LINE_WIDTH = 1.4
TREND_LINE_COLOR = "#111111"
TREND_LINE_STYLE = "-"
TREND_LINE_WIDTH = 1.8
R2_YTICK_STEP = 0.02
COMPARE_LEGEND_HEADROOM = 0.035
BEST_VI_LEGEND_TOP = 0.955

GRID_LINESTYLE = "--"
GRID_ALPHA = 0.35
GRID_LINEWIDTH = 0.8
X_TICK_ROTATION = 0
METRIC_X_TICK_ROTATION = 25
POROSITY_X_TICK_ROTATION = 0
BAR_LABEL_OFFSET_RATIO = 0.015
SINGLE_BAR_WIDTH = 0.72
GROUPED_BAR_WIDTH = 0.22
POROSITY_BAR_WIDTH = 0.62
ERROR_BAR_WIDTH = 0.34
GROUPED_BAR_LABEL_FONT_SIZE = 11
GROUPED_BAR_LABEL_BBOX_ALPHA = 0.5
X_AXIS_LABEL_PAD = 2
Y_AXIS_LABEL_PAD = 4
POROSITY_X_LABEL_PAD = 0

MODEL_NAME_BASE = "CVMVI"
MODEL_LABEL_BASE = r"CVM$_{\mathrm{VI}}$"
MODEL_NAME_UPGRADE = "DCVI"
MODEL_LABEL_UPGRADE = r"DC$_{\mathrm{VI}}$"
MODEL_NAME_TRAD = "Structure-spectral product model"
MODEL_NAME_CAH = "Canopy-height parametric model"

X_LABEL_VI = "Vegetation index"
X_LABEL_MODEL = "Model"
X_LABEL_POROSITY = "Porosity threshold"
X_LABEL_AGB = "Measured shrub AGB (g/m²)"
Y_LABEL_OOF = "OOF-predicted AGB (g/m²)"
X_LABEL_SAMPLE_ID = "Sample ID (FID order)"
Y_LABEL_RESIDUAL = "Residual (Measured - OOF predicted, g/m²)"
Y_LABEL_BASE = r"CVM$_{\mathrm{VI}}$ predicted AGB (g/m²)"
Y_LABEL_UPGRADE = r"DC$_{\mathrm{VI}}$ predicted AGB (g/m²)"
Y_LABEL_TRAD = "Structure-spectral product model predicted AGB (g/m²)"
Y_LABEL_CAH = "Canopy-height parametric model predicted AGB (g/m²)"

COLOR_BASE = "#4C78A8"
COLOR_UPGRADE = "#C07A5A"
COLOR_TRAD = "#6F8F72"
COLOR_CAH = "#6C8E91"
COLOR_METRIC_R2 = "#5B7FA6"
COLOR_METRIC_RMSE = "#B98346"
COLOR_METRIC_MAE = "#789B6D"
COLOR_METRIC_R2_BEST = "#2F5B84"
COLOR_METRIC_RMSE_BEST = "#8E6130"
COLOR_METRIC_MAE_BEST = "#4F7350"
COLOR_RESIDUAL_LINE = "#66727D"
COLOR_ZERO_LINE = "#2E3440"
RESIDUAL_LINE_WIDTH = 1.2
ZERO_LINE_WIDTH = 1.0

METRIC_SPECS = (
    ("OOF_R2", "R²", False, COLOR_METRIC_R2, COLOR_METRIC_R2_BEST),
    ("OOF_RMSE", "RMSE", True, COLOR_METRIC_RMSE, COLOR_METRIC_RMSE_BEST),
    ("OOF_MAE", "MAE", True, COLOR_METRIC_MAE, COLOR_METRIC_MAE_BEST),
)

matplotlib.rcParams.update(
    {
        "font.family": FONT_FAMILY,
        "font.serif": [FONT_FAMILY, "DejaVu Serif"],
        "axes.unicode_minus": False,
        "font.size": BASE_FONT_SIZE,
        "font.weight": TICK_LABEL_FONT_WEIGHT,
        "axes.labelsize": AXIS_LABEL_FONT_SIZE,
        "axes.labelweight": AXIS_LABEL_FONT_WEIGHT,
        "axes.titlesize": TITLE_FONT_SIZE,
        "axes.titleweight": TITLE_FONT_WEIGHT,
        "xtick.labelsize": TICK_FONT_SIZE,
        "ytick.labelsize": TICK_FONT_SIZE,
        "legend.fontsize": LEGEND_FONT_SIZE,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT_FAMILY,
        "mathtext.it": f"{FONT_FAMILY}:italic",
        "mathtext.bf": f"{FONT_FAMILY}:bold",
        "mathtext.default": "rm",
    }
)


def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_input_name(path: Path) -> str:

    input_path = Path(INPUT_DIR)
    if input_path.is_dir():
        try:
            return path.resolve().relative_to(input_path).as_posix()
        except ValueError:
            pass
    return path.name


def write_run_metadata(input_files: list[str]) -> None:

    input_records = []
    combined_digest = hashlib.sha256()
    for raw_path in input_files:
        path = Path(raw_path)
        record = {
            "relative_path": relative_input_name(path),
            "size_bytes": path.stat().st_size,
        }
        if not ARGS.skip_input_hash:
            record["sha256"] = sha256_file(path)
            combined_digest.update(record["relative_path"].encode("utf-8"))
            combined_digest.update(record["sha256"].encode("ascii"))
        input_records.append(record)

    metadata = {
        "script": Path(__file__).name,
        "script_version": __version__,
        "script_sha256": sha256_file(Path(__file__)),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "configuration": {
            "outer_folds": K_OUTER,
            "inner_folds": K_INNER,
            "seed": SEED,
            "pixel_size_m": ARGS.pixel_size_m,
            "max_agb": AGB_MAX_ALLOW,
            "plots": PLOT_FIGURES,
            "figure_dpi": FIG_DPI,
            "alpha_range": [ALPHA_MIN, ALPHA_MAX],
            "beta_range": [BETA_MIN, BETA_MAX],
            "coarse_alpha_step": COARSE_ALPHA_STEP,
            "coarse_beta_step": COARSE_BETA_STEP,
            "fine_alpha_step": FINE_ALPHA_STEP,
            "fine_beta_step": FINE_BETA_STEP,
        },
        "software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "input": {
            "file_count": len(input_records),
            "combined_sha256": (
                None if ARGS.skip_input_hash else combined_digest.hexdigest()
            ),
            "files": input_records,
        },
        "interpretation_note": (
            "Alpha and beta are tuned within each outer training fold. Candidate-wise VI and "
            "porosity rankings use the same outer OOF predictions and are exploratory; selecting "
            "the maximum candidate and reporting it as independently confirmed would be optimistic."
        ),
    }
    metadata_path = Path(OUT_ROOT) / "run_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )



def safe_pos(x):
    x = np.asarray(x, float)
    x[~np.isfinite(x)] = np.nan
    x = np.where(x <= 0, 1e-4, x)
    return x


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() < 2:
        return {"OOF_R2": np.nan, "OOF_RMSE": np.nan, "OOF_MAE": np.nan}
    return {
        "OOF_R2": float(r2_score(y_true[m], y_pred[m])),
        "OOF_RMSE": float(np.sqrt(mean_squared_error(y_true[m], y_pred[m]))),
        "OOF_MAE": float(mean_absolute_error(y_true[m], y_pred[m])),
    }


def _norm_cols(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    return df, lower


def _pick_col(lower_map, *cands):
    for cand in cands:
        k = cand.lower().strip()
        if k in lower_map:
            return lower_map[k]
    return None


def scenario_sort_key(name):
    text = str(name).strip()
    lower = text.lower()
    if lower == "porosity":
        return (0, -1.0, text)
    if lower.startswith("por_"):
        suf = lower.split("_", 1)[1]
        try:
            return (1, float(suf), text)
        except ValueError:
            return (2, suf, text)
    return (3, lower, text)


def scenario_display_label(name):
    text = str(name).strip()
    lower = text.lower()
    if lower == "porosity":
        return "Raw porosity"
    if lower.startswith("por_"):
        suffix = text.split("_", 1)[1]
        try:
            threshold_percent = float(suffix)
        except ValueError:
            return text
        return f"{100.0 - threshold_percent:g}%"
    return text



print("Reading input CSV files ...")
skipped, cache = [], []
PIXEL_AREA_CONST = ARGS.pixel_size_m**2
if os.path.isdir(INPUT_DIR):
    file_list = sorted(
        glob.glob(os.path.join(INPUT_DIR, "**", "*.csv"), recursive=True)
    )
elif os.path.isfile(INPUT_DIR) and INPUT_DIR.lower().endswith(".csv"):
    file_list = [INPUT_DIR]
else:
    raise SystemExit(
        f"Invalid input path: {INPUT_DIR}\n"
        "Use --input-dir to specify a CSV file or a directory containing CSV files."
    )
if not file_list:
    raise SystemExit(f"No CSV files were found under: {INPUT_DIR}")
write_run_metadata(file_list)

POR_VARIANT_KEYS = set()
for path in file_list:
    try:
        raw = pd.read_csv(path)
        if raw.empty:
            skipped.append((os.path.basename(path), "empty"))
            continue
        df, lower = _norm_cols(raw)
        h_col = _pick_col(lower, "H", "chm", "height", "Height(m)", "h_m")
        if h_col is None:
            skipped.append((os.path.basename(path), "missing H"))
            continue
        agb_col = _pick_col(lower, "AGB", "biomass", "groundtruth", "y")
        if agb_col is None:
            skipped.append((os.path.basename(path), "missing AGB"))
            continue
        agb_values = pd.to_numeric(df[agb_col], errors="coerce").dropna()
        if agb_values.empty:
            skipped.append((os.path.basename(path), "missing numeric AGB"))
            continue
        file_agb = float(agb_values.median())
        agb_tolerance = max(1e-9, abs(file_agb) * 1e-9)
        if float(agb_values.max() - agb_values.min()) > agb_tolerance:
            skipped.append(
                (os.path.basename(path), "AGB is not constant within the sample file")
            )
            continue
        if not np.isfinite(file_agb) or file_agb <= 0:
            skipped.append((os.path.basename(path), "invalid AGB"))
            continue
        if AGB_MAX_ALLOW is not None and file_agb > AGB_MAX_ALLOW:
            skipped.append((os.path.basename(path), "AGB above pre-specified maximum"))
            continue
        por_col = _pick_col(lower, "Porosity", "P")
        file_por = 0.0
        if por_col is not None:
            file_por = float(
                pd.to_numeric(df[por_col], errors="coerce").dropna().median()
            )
            if not np.isfinite(file_por):
                file_por = 0.0
        por_variants = {}
        for c in df.columns:
            cl = c.lower().strip()
            if cl.startswith("por_"):
                arr = pd.to_numeric(df[c], errors="coerce").dropna()
                if len(arr):
                    por_variants[cl] = float(arr.median())
                    POR_VARIANT_KEYS.add(cl)
        A_col = _pick_col(lower, "A", "area", "pixel_area", "pix_area")
        if A_col is None:
            A_arr = np.full(len(df), PIXEL_AREA_CONST, float)
        else:
            A_arr = pd.to_numeric(df[A_col], errors="coerce").values.astype(float)
            if not np.any(np.isfinite(A_arr)):
                A_arr = np.full(len(df), PIXEL_AREA_CONST, float)
        H_arr = pd.to_numeric(df[h_col], errors="coerce").values.astype(float)
        if not np.any(np.isfinite(H_arr)):
            skipped.append((os.path.basename(path), "invalid H"))
            continue
        bands, ok = {}, True
        for i in range(1, 11):
            bcol = _pick_col(lower, f"b{i}", f"band{i}")
            if bcol is None:
                ok = False
                break
            bi = pd.to_numeric(df[bcol], errors="coerce").values.astype(float)
            if not np.any(np.isfinite(bi)):
                ok = False
                break
            bands[f"b{i}"] = bi
        if not ok:
            skipped.append((os.path.basename(path), "missing bands"))
            continue
        entry = {
            "path": path,
            "AGB": file_agb,
            "Porosity": file_por,
            "A": A_arr,
            "H": H_arr,
        }
        entry.update({k: float(v) for k, v in por_variants.items()})
        entry.update(bands)
        cache.append(entry)
    except Exception as e:
        skipped.append((os.path.basename(path), f"read_error:{e}"))

print(f"Valid shrub samples: {len(cache)}")
if skipped:
    pd.DataFrame(skipped, columns=["file", "reason"]).to_csv(
        os.path.join(OUT_ROOT, "skipped_report.csv"), index=False, encoding="utf-8-sig"
    )
if not cache:
    raise SystemExit("No valid samples remained after input validation.")
POR_VARIANT_KEYS = sorted(POR_VARIANT_KEYS)



def build_pix_table():
    rows, sample_records, FID = [], [], 0
    for item in cache:
        if AGB_MAX_ALLOW is not None and float(item["AGB"]) > AGB_MAX_ALLOW:
            continue
        FID += 1
        df = pd.DataFrame({f"b{i}": item[f"b{i}"] for i in range(1, 11)})
        df["chm"] = item["H"].astype(float)
        df["A"] = item["A"].astype(float)
        df["AGB"] = float(item["AGB"])
        df["Porosity"] = float(item.get("Porosity", 0.0))
        for k in POR_VARIANT_KEYS:
            df[k] = float(item.get(k, np.nan))
        df["FID"] = FID
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(
            subset=[
                c for c in df.columns if c.startswith("b") or c in ["chm", "A", "AGB"]
            ],
            inplace=True,
        )
        if not df.empty:
            rows.append(df)
            sample_records.append(
                {
                    "FID": FID,
                    "Sample_ID": relative_input_name(Path(item["path"])),
                    "AGB_g_m2": float(item["AGB"]),
                    "Pixel_count": int(len(df)),
                }
            )
    pixel_table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return pixel_table, pd.DataFrame(sample_records)


pix, sample_manifest = build_pix_table()
if pix.empty:
    raise SystemExit("No valid pixels remained after input validation.")
print(f"Valid FIDs: {pix['FID'].nunique()}; valid pixels: {len(pix)}")
sample_manifest.to_csv(
    os.path.join(OUT_ROOT, "sample_manifest.csv"),
    index=False,
    encoding="utf-8-sig",
)

b = {f"b{i}": pix[f"b{i}"].values.astype(float) for i in range(1, 11)}
eps = 1e-6


def compute_vis_all():
    VI = OrderedDict()
    nir, red, green = b["b10"], b["b7"], b["b4"]
    re685, re710 = b["b8"], b["b9"]
    VI["NDRE710"] = (nir - re710) / (nir + re710 + eps)
    VI["NDRE685"] = (nir - re685) / (nir + re685 + eps)
    VI["CIre685"] = nir / (re685 + eps) - 1.0
    VI["MCARI"] = ((re710 - red) - 0.2 * (re710 - green)) * (re710 / (red + eps))
    VI["MSAVI"] = (
        2 * nir + 1 - np.sqrt((2 * nir + 1) ** 2 - 8 * (nir - red) + eps)
    ) / 2.0
    VI["OSAVI"] = (nir - red) / (nir + red + 0.16 + eps)
    VI["NDVI"] = (nir - red) / (nir + red + eps)
    VI["GNDVI"] = (nir - green) / (nir + green + eps)
    n_ = 1.5 * (1.2 * (nir - green) - 2.5 * (red - green))
    d_ = np.sqrt(
        (2 * nir + 1) ** 2 - (6 * nir - 5 * np.sqrt(np.clip(red, 0, None))) - 0.5 + eps
    )
    VI["MTVI2"] = n_ / (d_ + eps)
    VI["SAVI"] = 1.5 * (nir - red) / (nir + red + 0.5 + eps)
    return {k: safe_pos(v) for k, v in VI.items()}


vis_cache = compute_vis_all()
formula_map = OrderedDict(
    [
        ("NDRE710", "(NIR-RE710)/(NIR+RE710)"),
        ("NDRE685", "(NIR-RE685)/(NIR+RE685)"),
        ("CIre685", "NIR/RE685 - 1"),
        ("MCARI", "((RE710-Red) - 0.2*(RE710-Green)) * (RE710/Red)"),
        ("MSAVI", "(2*NIR+1 - sqrt((2*NIR+1)^2 - 8*(NIR-Red)))/2"),
        ("OSAVI", "(NIR-Red)/(NIR+Red+0.16)"),
        ("NDVI", "(NIR-Red)/(NIR+Red)"),
        ("GNDVI", "(NIR-Green)/(NIR+Green)"),
        (
            "MTVI2",
            "1.5*(1.2*(NIR-Green)-2.5*(Red-Green))/sqrt((2*NIR+1)^2-(6*NIR-5*sqrt(Red))-0.5)",
        ),
        ("SAVI", "1.5*(NIR-Red)/(NIR+Red+0.5)"),
    ]
)
pd.DataFrame(
    {
        "VI_Name": list(formula_map.keys()),
        "Formula": list(formula_map.values()),
        "Bands(note)": [
            "NIR=b10(850), Red=b7(650), Green=b4(550), RE685=b8(685), RE710=b9(710)"
        ]
        * len(formula_map),
    }
).to_csv(os.path.join(OUT_ROOT, "VI_Formulae.csv"), index=False, encoding="utf-8-sig")


H = pix["chm"].values.astype(float)
A = pix["A"].values.astype(float)
AGB = pix["AGB"].values.astype(float)
FID = pix["FID"].values.astype(int)
AH = (A * H).astype(float)

unique_fids = np.array(sorted(np.unique(FID)))
n_fid_total = len(unique_fids)
fid_to_idx = {int(f): i for i, f in enumerate(unique_fids)}
pix_fid_idx = np.array([fid_to_idx[int(f)] for f in FID], dtype=np.int64)

smallest_outer_train = n_fid_total - int(np.ceil(n_fid_total / K_OUTER))
if n_fid_total < K_OUTER:
    raise SystemExit(
        f"Outer CV requires at least {K_OUTER} samples; "
        f"only {n_fid_total} valid samples were found."
    )
if smallest_outer_train < K_INNER:
    raise SystemExit(
        "The requested inner-fold count is too large for the outer training folds: "
        f"smallest outer training set={smallest_outer_train}, inner folds={K_INNER}."
    )


y_fid = np.zeros(n_fid_total, float)
for f in unique_fids:
    y_fid[fid_to_idx[int(f)]] = float(pix.loc[pix["FID"] == f, "AGB"].iloc[0])


n_pix = len(FID)
AGG_MAT = csr_matrix(
    (np.ones(n_pix, float), (pix_fid_idx, np.arange(n_pix))), shape=(n_fid_total, n_pix)
)

outer_kf = KFold(n_splits=K_OUTER, shuffle=SHUFFLE_KF, random_state=SEED)
OUTER_SPLITS = [
    (np.asarray(tr), np.asarray(te))
    for tr, te in outer_kf.split(np.arange(n_fid_total))
]
print(f"Created a shared {K_OUTER}-fold outer split at the FID level.")

outer_fold_by_fid = np.full(n_fid_total, -1, dtype=int)
for fold_number, (_, test_indices) in enumerate(OUTER_SPLITS, start=1):
    outer_fold_by_fid[test_indices] = fold_number
fold_assignments = sample_manifest.copy()
fold_assignments["Outer_fold"] = [
    int(outer_fold_by_fid[fid_to_idx[int(fid)]]) for fid in fold_assignments["FID"]
]
fold_assignments.to_csv(
    os.path.join(OUT_ROOT, "outer_cv_fold_assignments.csv"),
    index=False,
    encoding="utf-8-sig",
)



def per_fid_sum_single(VI_pix, a, b_, C_pix):

    k_arr = a * C_pix + b_
    contrib = AH * np.power(VI_pix, k_arr, dtype=float)
    contrib[~np.isfinite(contrib)] = 0.0
    return AGG_MAT @ contrib


def per_fid_sum_batch(VI_pix, ab_pairs, C_pix):

    a_col = ab_pairs[:, 0:1]
    b_col = ab_pairs[:, 1:2]

    k_mat = a_col * C_pix[None, :] + b_col

    logVI = np.log(VI_pix)
    contrib_K = AH[None, :] * np.exp(k_mat * logVI[None, :])
    contrib_K[~np.isfinite(contrib_K)] = 0.0

    return AGG_MAT @ contrib_K.T



def lin_fit_pred(x_tr, y_tr, x_te):

    mu_x = x_tr.mean()
    mu_y = y_tr.mean()
    dx = x_tr - mu_x
    vx = float(np.dot(dx, dx))
    if vx <= 0:
        return np.full(len(x_te), mu_y), 0.0, float(mu_y)
    slope = float(np.dot(dx, y_tr - mu_y) / vx)
    intercept = float(mu_y - slope * mu_x)
    return slope * x_te + intercept, slope, intercept


def linreg_fit_full(x, y):
    mu_x = x.mean()
    mu_y = y.mean()
    dx = x - mu_x
    vx = float(np.dot(dx, dx))
    if vx <= 0:
        return 0.0, float(mu_y), 0.0
    slope = float(np.dot(dx, y - mu_y) / vx)
    intercept = float(mu_y - slope * mu_x)
    yhat = slope * x + intercept
    r2 = float(r2_score(y, yhat))
    return slope, intercept, r2


def outer_cv_oof_from_xfid(x_fid, valid_mask=None):

    if valid_mask is None:
        valid_mask = (x_fid > 0) & np.isfinite(x_fid) & np.isfinite(y_fid)
    oof = np.full(n_fid_total, np.nan)
    for tr_idx, te_idx in OUTER_SPLITS:
        tr_idx_v = tr_idx[valid_mask[tr_idx]]
        te_idx_v = te_idx[valid_mask[te_idx]]
        if len(tr_idx_v) < 2 or len(te_idx_v) < 1:
            continue
        pred, _, _ = lin_fit_pred(x_fid[tr_idx_v], y_fid[tr_idx_v], x_fid[te_idx_v])
        oof[te_idx_v] = pred
    return oof


def inner_cv_r2_for_xfid(x_fid, tr_idx, inner_seed):

    valid = (x_fid > 0) & np.isfinite(x_fid) & np.isfinite(y_fid)
    tr_idx_v = tr_idx[valid[tr_idx]]
    n_v = len(tr_idx_v)
    if n_v < K_INNER + 1:
        return -np.inf
    inn_kf = KFold(n_splits=min(K_INNER, n_v), shuffle=True, random_state=inner_seed)
    preds, ys = [], []
    for inn_tr_i, inn_te_i in inn_kf.split(tr_idx_v):
        i_tr = tr_idx_v[inn_tr_i]
        i_te = tr_idx_v[inn_te_i]
        if len(i_tr) < 2 or len(i_te) < 1:
            return -np.inf
        pred, _, _ = lin_fit_pred(x_fid[i_tr], y_fid[i_tr], x_fid[i_te])
        preds.extend(pred.tolist())
        ys.extend(y_fid[i_te].tolist())
    if len(ys) < 3:
        return -np.inf
    return float(r2_score(ys, preds))


def candidate_inner_scores(x_fid):

    return [
        inner_cv_r2_for_xfid(x_fid, tr_idx, inner_seed=SEED + 100 * (fold_index + 1))
        for fold_index, (tr_idx, _) in enumerate(OUTER_SPLITS)
    ]



print("\nModel 1: CVMVI (k=1) ...")
rows_base = []
best_for_plot_base = {}
base_candidate_oof = {}
base_candidate_inner = {}
for name, VI in vis_cache.items():
    x_fid = AGG_MAT @ (AH * VI)
    oof = outer_cv_oof_from_xfid(x_fid)
    valid = ~np.isnan(oof)
    if valid.sum() < 3:
        continue
    met = calc_metrics(y_fid[valid], oof[valid])
    slope, intercept, r2_full = linreg_fit_full(x_fid[x_fid > 0], y_fid[x_fid > 0])
    rows_base.append(
        {
            "VI_Name": name,
            **met,
            "Linear_slope": slope,
            "Linear_intercept": intercept,
            "Linear_FullFit_R2": r2_full,
            "Formula": formula_map.get(name, ""),
        }
    )
    best_for_plot_base[name] = {
        "fids": unique_fids[valid],
        "y": y_fid[valid],
        "oof": oof[valid],
        **met,
    }
    base_candidate_oof[name] = oof.copy()
    base_candidate_inner[name] = candidate_inner_scores(x_fid)
df_base = pd.DataFrame(rows_base).sort_values("OOF_R2", ascending=False)
base_out_dir = os.path.join(OUT_ROOT, "BASE_TRAD")
os.makedirs(base_out_dir, exist_ok=True)
df_base.to_csv(
    os.path.join(base_out_dir, f"VI_Ranking_Base_{CV_TAG}.csv"),
    index=False,
    encoding="utf-8-sig",
)


print("Model 2: CA * Hmax * mean(VI) ...")
CA = (
    pd.DataFrame({"FID": FID, "A": A})
    .groupby("FID", as_index=False)["A"]
    .sum()
    .rename(columns={"A": "CA"})
)
HMAX = (
    pd.DataFrame({"FID": FID, "H": H})
    .groupby("FID", as_index=False)["H"]
    .max()
    .rename(columns={"H": "H_max"})
)
AGB_FID = (
    pd.DataFrame({"FID": FID, "AGB": AGB})
    .groupby("FID", as_index=False)["AGB"]
    .median()
)
agg_tbl = CA.merge(HMAX, on="FID").merge(AGB_FID, on="FID")
for name, VI in vis_cache.items():
    vm = pd.DataFrame({"FID": FID, "v": VI}).groupby("FID", as_index=False)["v"].mean()
    agg_tbl = agg_tbl.merge(
        vm.rename(columns={"v": f"{name}_mean"}), on="FID", how="left"
    )
agg_tbl.to_csv(
    os.path.join(base_out_dir, "PerFID_AH_VI_Table.csv"),
    index=False,
    encoding="utf-8-sig",
)


agg_tbl = agg_tbl.set_index("FID").reindex(unique_fids).reset_index()

rows_trad = []
best_for_plot_trad = {}
trad_candidate_oof = {}
trad_candidate_inner = {}
for name in vis_cache.keys():
    col = f"{name}_mean"
    tmp = agg_tbl[["FID", "AGB", "CA", "H_max", col]].dropna()
    if tmp.empty or tmp["FID"].nunique() < 3:
        continue

    x_fid = np.full(n_fid_total, np.nan)
    for _, rr in tmp.iterrows():
        x_fid[fid_to_idx[int(rr["FID"])]] = (
            float(rr["CA"]) * float(rr["H_max"]) * float(rr[col])
        )
    valid = (x_fid > 0) & np.isfinite(x_fid)
    oof = outer_cv_oof_from_xfid(x_fid, valid_mask=valid)
    m = (~np.isnan(oof)) & valid
    if m.sum() < 3:
        continue
    met = calc_metrics(y_fid[m], oof[m])
    slope, intercept, r2_full = linreg_fit_full(x_fid[valid], y_fid[valid])
    rows_trad.append(
        {
            "VI_Name": name,
            **met,
            "Linear_slope": slope,
            "Linear_intercept": intercept,
            "Linear_FullFit_R2": r2_full,
            "Formula": f"Pred = CA × H_max × mean({name})",
        }
    )
    best_for_plot_trad[name] = {
        "fids": unique_fids[m],
        "y": y_fid[m],
        "oof": oof[m],
        **met,
    }
    trad_candidate_oof[name] = oof.copy()
    trad_candidate_inner[name] = candidate_inner_scores(x_fid)
df_trad = pd.DataFrame(rows_trad).sort_values("OOF_R2", ascending=False)
df_trad.to_csv(
    os.path.join(base_out_dir, f"VI_Ranking_Trad_CAHVI_{CV_TAG}.csv"),
    index=False,
    encoding="utf-8-sig",
)


print("Model 3: CA * Hmax ...")
tmp_cah = agg_tbl[["FID", "AGB", "CA", "H_max"]].dropna()
cah_model = None
cah_oof_full = None
if not tmp_cah.empty and tmp_cah["FID"].nunique() >= 3:
    x_fid = np.full(n_fid_total, np.nan)
    for _, rr in tmp_cah.iterrows():
        x_fid[fid_to_idx[int(rr["FID"])]] = float(rr["CA"]) * float(rr["H_max"])
    valid = (x_fid > 0) & np.isfinite(x_fid)
    oof = outer_cv_oof_from_xfid(x_fid, valid_mask=valid)
    cah_oof_full = oof.copy()
    m = (~np.isnan(oof)) & valid
    cah_model = {
        "fids": unique_fids[m],
        "y": y_fid[m],
        "oof": oof[m],
        **calc_metrics(y_fid[m], oof[m]),
    }
    print(
        f"  CAH OOF R2={cah_model['OOF_R2']:.4f} "
        f"RMSE={cah_model['OOF_RMSE']:.3f} "
        f"MAE={cah_model['OOF_MAE']:.3f}"
    )



def coarse_grid():
    a_g = np.arange(ALPHA_MIN, ALPHA_MAX + 1e-9, COARSE_ALPHA_STEP)
    b_g = np.arange(BETA_MIN, BETA_MAX + 1e-9, COARSE_BETA_STEP)
    pairs = np.array([(a, b) for a in a_g for b in b_g], float)
    return pairs


def fine_grid_around(a0, b0):
    am = clamp(a0 - FINE_RADIUS_A, ALPHA_MIN, ALPHA_MAX)
    aM = clamp(a0 + FINE_RADIUS_A, ALPHA_MIN, ALPHA_MAX)
    bm = clamp(b0 - FINE_RADIUS_B, BETA_MIN, BETA_MAX)
    bM = clamp(b0 + FINE_RADIUS_B, BETA_MIN, BETA_MAX)
    a_g = np.arange(am, aM + 1e-12, FINE_ALPHA_STEP)
    b_g = np.arange(bm, bM + 1e-12, FINE_BETA_STEP)
    return np.array([(a, b) for a in a_g for b in b_g], float)


def search_best_ab_fast(VI_pix, C_pix, tr_idx_global, inner_seed):

    coarse_pairs = coarse_grid()
    X_coarse = per_fid_sum_batch(VI_pix, coarse_pairs, C_pix)
    K_c = X_coarse.shape[1]
    best_a, best_b, best_s, best_x = None, None, -np.inf, None
    for j in range(K_c):
        x_fid = X_coarse[:, j]
        s = inner_cv_r2_for_xfid(x_fid, tr_idx_global, inner_seed)
        if s > best_s:
            best_s = s
            best_a = float(coarse_pairs[j, 0])
            best_b = float(coarse_pairs[j, 1])
            best_x = x_fid
    if best_a is None:
        return None

    fine_pairs = fine_grid_around(best_a, best_b)
    if len(fine_pairs) > 0:
        X_fine = per_fid_sum_batch(VI_pix, fine_pairs, C_pix)
        for j in range(X_fine.shape[1]):
            x_fid = X_fine[:, j]
            s = inner_cv_r2_for_xfid(x_fid, tr_idx_global, inner_seed)
            if s > best_s + 1e-9:
                best_s = s
                best_a = float(fine_pairs[j, 0])
                best_b = float(fine_pairs[j, 1])
                best_x = x_fid
    return best_a, best_b, best_s, best_x


def nested_cv_dcvi(VI_pix, C_pix):
    oof = np.full(n_fid_total, np.nan)
    fold_details = []
    for fi, (tr_idx, te_idx) in enumerate(OUTER_SPLITS):
        res = search_best_ab_fast(
            VI_pix, C_pix, tr_idx, inner_seed=SEED + 100 * (fi + 1)
        )
        if res is None:
            continue
        a, bb, inner_r2, x_fid = res
        fold_details.append(
            {
                "Outer_fold": fi + 1,
                "alpha": a,
                "beta": bb,
                "Inner_OOF_R2": inner_r2,
            }
        )
        valid = (x_fid > 0) & np.isfinite(x_fid) & np.isfinite(y_fid)
        tr_v = tr_idx[valid[tr_idx]]
        te_v = te_idx[valid[te_idx]]
        if len(tr_v) < 2 or len(te_v) < 1:
            continue
        pred, _, _ = lin_fit_pred(x_fid[tr_v], y_fid[tr_v], x_fid[te_v])
        oof[te_v] = pred
    return oof, fold_details


def select_final_ab(VI_pix, C_pix):
    return search_best_ab_fast(
        VI_pix, C_pix, np.arange(n_fid_total), inner_seed=SEED + 999
    )



SCENARIOS = OrderedDict((k, k) for k in POR_VARIANT_KEYS)
if not SCENARIOS:
    raise SystemExit("No por_XX threshold columns were found.")
print("\nDCVI porosity scenarios:", list(SCENARIOS.keys()))

all_upgraded_results = []
best_for_plot_up_by_scen = {}
df_up_by_scen = {}
dcvi_candidate_oof = {}
dcvi_fold_selection_rows = []

for por_col_name in SCENARIOS:
    if por_col_name not in pix.columns:
        continue
    print(f"\n==== Scenario {por_col_name} ====")
    t0 = time.perf_counter()
    out_dir = os.path.join(OUT_ROOT, f"POR_{por_col_name}")
    os.makedirs(out_dir, exist_ok=True)
    P_arr = pix[por_col_name].values.astype(float)
    invalid_porosity = (~np.isfinite(P_arr)) | (P_arr < 0.0) | (P_arr > 1.0)
    P_arr[invalid_porosity] = np.nan
    valid_scenario_fids = np.unique(FID[np.isfinite(P_arr)])
    if len(valid_scenario_fids) < K_OUTER:
        print(
            f"  Skipped: only {len(valid_scenario_fids)} samples have porosity values in [0, 1]."
        )
        continue
    C_pix = 1.0 - P_arr

    rows_up = []
    best_for_plot_up = {}
    for name, VI in vis_cache.items():
        oof, fold_details = nested_cv_dcvi(VI, C_pix)
        m = ~np.isnan(oof)
        if m.sum() < 3:
            print(f"  VI={name}: invalid candidate")
            continue
        met = calc_metrics(y_fid[m], oof[m])
        fr = select_final_ab(VI, C_pix)
        a_f, b_f, _, x_fid_final = fr if fr else (np.nan, np.nan, np.nan, None)
        if x_fid_final is not None:
            valid_full = (x_fid_final > 0) & np.isfinite(x_fid_final)
            slope, intercept, r2_full = linreg_fit_full(
                x_fid_final[valid_full], y_fid[valid_full]
            )
        else:
            slope, intercept, r2_full = np.nan, np.nan, np.nan
        rows_up.append(
            {
                "VI_Name": name,
                "best_alpha": a_f,
                "best_beta": b_f,
                **met,
                "Linear_slope": slope,
                "Linear_intercept": intercept,
                "Linear_FullFit_R2": r2_full,
                "Fold_Params": ";".join(
                    f"fold={d['Outer_fold']}:(a={d['alpha']:.3f},b={d['beta']:.3f})"
                    for d in fold_details
                ),
                "Formula": formula_map.get(name, ""),
            }
        )
        best_for_plot_up[name] = {
            "fids": unique_fids[m],
            "y": y_fid[m],
            "oof": oof[m],
            **met,
            "alpha": a_f,
            "beta": b_f,
        }
        dcvi_candidate_oof[(por_col_name, name)] = oof.copy()
        for detail in fold_details:
            dcvi_fold_selection_rows.append(
                {
                    "Porosity_Scenario": por_col_name,
                    "VI_Name": name,
                    **detail,
                }
            )
        print(
            f"  VI={name} R2={met['OOF_R2']:.3f} "
            f"RMSE={met['OOF_RMSE']:.2f} (a={a_f:.3f}, b={b_f:.3f})"
        )

    df_up = pd.DataFrame(rows_up).sort_values("OOF_R2", ascending=False)
    df_up.to_csv(
        os.path.join(out_dir, f"VI_Ranking_Upgraded_{CV_TAG}_{por_col_name}.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    df_up_by_scen[por_col_name] = df_up
    best_for_plot_up_by_scen[por_col_name] = best_for_plot_up
    all_upgraded_results.append(
        df_up.assign(
            Porosity_Scenario=por_col_name,
            Porosity_Label=scenario_display_label(por_col_name),
        ).copy()
    )


    df_b2 = df_base.set_index("VI_Name")
    df_u2 = df_up.set_index("VI_Name")
    df_t2 = df_trad.set_index("VI_Name")
    common = sorted(set(df_b2.index) & set(df_u2.index) & set(df_t2.index))
    comb = pd.DataFrame(index=common)
    for src, pref in [(df_b2, "Base"), (df_u2, "Upgraded"), (df_t2, "Trad")]:
        for mm in ["OOF_R2", "OOF_RMSE", "OOF_MAE"]:
            comb[f"{pref}_{mm}"] = src.loc[common, mm]
    comb["Delta_Up-Base"] = comb["Upgraded_OOF_R2"] - comb["Base_OOF_R2"]
    comb["Delta_Trad-Base"] = comb["Trad_OOF_R2"] - comb["Base_OOF_R2"]
    comb["Up_alpha"] = df_u2.loc[common, "best_alpha"]
    comb["Up_beta"] = df_u2.loc[common, "best_beta"]
    comb = comb.sort_values(
        ["Upgraded_OOF_R2", "Base_OOF_R2", "Trad_OOF_R2"], ascending=False
    )
    comb.reset_index(names="VI_Name").to_csv(
        os.path.join(out_dir, f"VI_Ranking_Combined_{CV_TAG}_{por_col_name}.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    print(f"  Scenario {por_col_name} completed in {time.perf_counter() - t0:.1f}s")



def select_vi_pipeline(candidate_oof, candidate_inner, model_name):

    selected_oof = np.full(n_fid_total, np.nan)
    choices = []
    for fold_index, (_, test_indices) in enumerate(OUTER_SPLITS):
        candidates = [
            (float(scores[fold_index]), vi_name)
            for vi_name, scores in candidate_inner.items()
            if fold_index < len(scores) and np.isfinite(scores[fold_index])
        ]
        if not candidates:
            continue
        inner_r2, selected_vi = sorted(
            candidates, key=lambda item: (-item[0], item[1])
        )[0]
        selected_oof[test_indices] = candidate_oof[selected_vi][test_indices]
        choices.append(
            {
                "Model": model_name,
                "Outer_fold": fold_index + 1,
                "Selected_VI": selected_vi,
                "Selected_Porosity": "not applicable",
                "alpha": np.nan,
                "beta": np.nan,
                "Inner_OOF_R2": inner_r2,
            }
        )
    return selected_oof, choices


base_pipeline_oof, base_pipeline_choices = select_vi_pipeline(
    base_candidate_oof,
    base_candidate_inner,
    MODEL_NAME_BASE,
)
trad_pipeline_oof, trad_pipeline_choices = select_vi_pipeline(
    trad_candidate_oof,
    trad_candidate_inner,
    MODEL_NAME_TRAD,
)

dcvi_pipeline_oof = np.full(n_fid_total, np.nan)
dcvi_pipeline_choices = []
dcvi_selection_df = pd.DataFrame(dcvi_fold_selection_rows)
dcvi_selection_df.to_csv(
    os.path.join(OUT_ROOT, "dcvi_inner_selection_scores_all_candidates.csv"),
    index=False,
    encoding="utf-8-sig",
)
for fold_number, (_, test_indices) in enumerate(OUTER_SPLITS, start=1):
    fold_candidates = dcvi_selection_df[
        (dcvi_selection_df["Outer_fold"] == fold_number)
        & np.isfinite(dcvi_selection_df["Inner_OOF_R2"])
    ].copy()
    if fold_candidates.empty:
        continue
    fold_candidates["Scenario_Sort_Key"] = fold_candidates["Porosity_Scenario"].apply(
        scenario_sort_key
    )
    selected = fold_candidates.sort_values(
        ["Inner_OOF_R2", "Scenario_Sort_Key", "VI_Name"],
        ascending=[False, True, True],
    ).iloc[0]
    candidate_key = (selected["Porosity_Scenario"], selected["VI_Name"])
    dcvi_pipeline_oof[test_indices] = dcvi_candidate_oof[candidate_key][test_indices]
    dcvi_pipeline_choices.append(
        {
            "Model": MODEL_NAME_UPGRADE,
            "Outer_fold": fold_number,
            "Selected_VI": selected["VI_Name"],
            "Selected_Porosity": selected["Porosity_Scenario"],
            "alpha": selected["alpha"],
            "beta": selected["beta"],
            "Inner_OOF_R2": selected["Inner_OOF_R2"],
        }
    )

all_pipeline_choices = pd.DataFrame(
    dcvi_pipeline_choices + base_pipeline_choices + trad_pipeline_choices
)
all_pipeline_choices.to_csv(
    os.path.join(OUT_ROOT, "primary_outer_fold_model_choices.csv"),
    index=False,
    encoding="utf-8-sig",
)

pipeline_oof_by_model = OrderedDict(
    [
        (MODEL_NAME_UPGRADE, dcvi_pipeline_oof),
        (MODEL_NAME_BASE, base_pipeline_oof),
        (MODEL_NAME_TRAD, trad_pipeline_oof),
    ]
)
if cah_oof_full is not None:
    pipeline_oof_by_model[MODEL_NAME_CAH] = cah_oof_full

primary_metric_rows = []
primary_prediction_rows = []
primary_fold_metric_rows = []
sample_id_by_fid = sample_manifest.set_index("FID")["Sample_ID"].to_dict()
for model_name, model_oof in pipeline_oof_by_model.items():
    valid = np.isfinite(model_oof) & np.isfinite(y_fid)
    metrics = calc_metrics(y_fid[valid], model_oof[valid])
    model_fold_rows = []
    for fold_number in range(1, K_OUTER + 1):
        fold_mask = valid & (outer_fold_by_fid == fold_number)
        fold_metrics = calc_metrics(y_fid[fold_mask], model_oof[fold_mask])
        fold_row = {
            "Model": model_name,
            "Outer_fold": fold_number,
            "N": int(fold_mask.sum()),
            **fold_metrics,
        }
        model_fold_rows.append(fold_row)
        primary_fold_metric_rows.append(fold_row)
    model_fold_df = pd.DataFrame(model_fold_rows)
    metric_row = {
        "Model": model_name,
        "N": int(valid.sum()),
        **metrics,
    }
    for metric_name in ("OOF_R2", "OOF_RMSE", "OOF_MAE"):
        metric_row[f"{metric_name}_FoldMean"] = float(model_fold_df[metric_name].mean())
        metric_row[f"{metric_name}_FoldSD"] = float(
            model_fold_df[metric_name].std(ddof=1)
        )
    primary_metric_rows.append(metric_row)
    for fid, observed, predicted, fold_number in zip(
        unique_fids[valid],
        y_fid[valid],
        model_oof[valid],
        outer_fold_by_fid[valid],
    ):
        primary_prediction_rows.append(
            {
                "Model": model_name,
                "FID": int(fid),
                "Sample_ID": sample_id_by_fid.get(int(fid), str(fid)),
                "Outer_fold": int(fold_number),
                "Observed_AGB_g_m2": float(observed),
                "OOF_Predicted_AGB_g_m2": float(predicted),
                "Residual_g_m2": float(observed - predicted),
            }
        )

primary_metrics_df = pd.DataFrame(primary_metric_rows)
primary_metrics_df.to_csv(
    os.path.join(OUT_ROOT, "PRIMARY_nested_pipeline_metrics.csv"),
    index=False,
    encoding="utf-8-sig",
)
pd.DataFrame(primary_prediction_rows).to_csv(
    os.path.join(OUT_ROOT, "PRIMARY_nested_pipeline_oof_predictions.csv"),
    index=False,
    encoding="utf-8-sig",
)
pd.DataFrame(primary_fold_metric_rows).to_csv(
    os.path.join(OUT_ROOT, "PRIMARY_outer_fold_metrics.csv"),
    index=False,
    encoding="utf-8-sig",
)




all_up_df_sorted = None
global_best_vi = None
if all_upgraded_results:
    all_up = pd.concat(all_upgraded_results, ignore_index=True)
    all_up["Scenario_Sort_Key"] = all_up["Porosity_Scenario"].apply(scenario_sort_key)
    all_up_df_sorted = all_up.sort_values(
        ["Scenario_Sort_Key", "OOF_R2"], ascending=[True, False]
    )
    all_up_df_sorted.drop(columns=["Scenario_Sort_Key"]).to_csv(
        os.path.join(OUT_ROOT, "ALL_Upgraded_VI_Porosity_Metrics.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    best_rows = []
    for vi, grp in all_up.groupby("VI_Name"):
        r2 = grp.sort_values("OOF_R2", ascending=False).iloc[0]
        rm = grp.sort_values("OOF_RMSE").iloc[0]
        ma = grp.sort_values("OOF_MAE").iloc[0]
        best_rows.append(
            {
                "VI_Name": vi,
                "Best_Por_R2": r2["Porosity_Scenario"],
                "Best_R2": r2["OOF_R2"],
                "alpha@R2": r2["best_alpha"],
                "beta@R2": r2["best_beta"],
                "Best_Por_RMSE": rm["Porosity_Scenario"],
                "Best_RMSE": rm["OOF_RMSE"],
                "Best_Por_MAE": ma["Porosity_Scenario"],
                "Best_MAE": ma["OOF_MAE"],
            }
        )
    pd.DataFrame(best_rows).sort_values("Best_R2", ascending=False).to_csv(
        os.path.join(OUT_ROOT, "VI_Best_Porosity_By_Metric.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    gbest = all_up.sort_values("OOF_R2", ascending=False).iloc[0]
    global_best_vi = gbest["VI_Name"]
    print(
        f"\nExploratory best VI: {global_best_vi}  R2={gbest['OOF_R2']:.4f}  "
        f"@{gbest['Porosity_Scenario']}  "
        f"(alpha={gbest['best_alpha']:.3f}, beta={gbest['best_beta']:.3f})"
    )



def style_axis_text(
    ax,
    xlabel=None,
    ylabel=None,
    title=None,
    xlabel_pad=None,
    ylabel_pad=None,
    xlabel_fontsize=None,
    ylabel_fontsize=None,
):
    xlabel_pad = X_AXIS_LABEL_PAD if xlabel_pad is None else xlabel_pad
    ylabel_pad = Y_AXIS_LABEL_PAD if ylabel_pad is None else ylabel_pad
    xlabel_fontsize = (
        AXIS_LABEL_FONT_SIZE if xlabel_fontsize is None else xlabel_fontsize
    )
    ylabel_fontsize = (
        AXIS_LABEL_FONT_SIZE if ylabel_fontsize is None else ylabel_fontsize
    )
    if xlabel is not None:
        ax.set_xlabel(
            xlabel,
            fontsize=xlabel_fontsize,
            fontweight=AXIS_LABEL_FONT_WEIGHT,
            fontfamily=FONT_FAMILY,
            labelpad=xlabel_pad,
        )
    if ylabel is not None:
        ax.set_ylabel(
            ylabel,
            fontsize=ylabel_fontsize,
            fontweight=AXIS_LABEL_FONT_WEIGHT,
            fontfamily=FONT_FAMILY,
            labelpad=ylabel_pad,
        )
    if title:
        ax.set_title(
            title,
            fontsize=TITLE_FONT_SIZE,
            fontweight=TITLE_FONT_WEIGHT,
            fontfamily=FONT_FAMILY,
        )
    for tick in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        tick.set_fontfamily(FONT_FAMILY)
        tick.set_fontweight(TICK_LABEL_FONT_WEIGHT)
        tick.set_fontsize(TICK_FONT_SIZE)


def style_legend(legend):
    if legend is None:
        return
    for t in legend.get_texts():
        t.set_fontfamily(FONT_FAMILY)
        t.set_fontweight(TICK_LABEL_FONT_WEIGHT)


def add_bar_labels(
    ax,
    bars,
    y_low,
    y_high,
    decimals=3,
    fontsize=None,
    offset_multiplier=1.0,
    bbox_alpha=None,
    x_shift=0.0,
):
    offset = max((y_high - y_low) * BAR_LABEL_OFFSET_RATIO * offset_multiplier, 0.0015)
    fontsize = BAR_LABEL_FONT_SIZE if fontsize is None else fontsize
    for bar in bars:
        x = bar.get_x() + bar.get_width() / 2.0 + x_shift
        y = bar.get_height()
        bbox = (
            None
            if bbox_alpha is None
            else dict(
                boxstyle="round,pad=0.14", fc="white", ec="none", alpha=bbox_alpha
            )
        )
        ax.text(
            x,
            y + offset,
            f"{y:.{decimals}f}",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight=BAR_LABEL_FONT_WEIGHT,
            fontfamily=FONT_FAMILY,
            bbox=bbox,
        )


def _ylim_r2(series, y_focus=None, min_span=0.08, pad=0.02):
    if y_focus is not None:
        return max(0, y_focus[0]), min(1, y_focus[1])
    v = (
        np.asarray(series.dropna().values, float)
        if hasattr(series, "dropna")
        else np.asarray(series, float)
    )
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return 0, 1
    lo, hi = float(v.min()), float(v.max())
    span = max(hi - lo + 2 * pad, min_span)
    c = 0.5 * (hi + lo)
    lo = max(0, c - span / 2)
    hi = min(1, c + span / 2)
    if hi - lo < min_span:
        e = (min_span - (hi - lo)) / 2
        lo = max(0, lo - e)
        hi = min(1, hi + e)
    return lo, hi


def _ylim_pos(series, pad_ratio=0.08):
    v = np.asarray(
        series.dropna().values if hasattr(series, "dropna") else series, float
    )
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return 0, 1
    vmin, vmax = float(v.min()), float(v.max())
    span = vmax - vmin
    pad = max(span * pad_ratio, max(abs(vmax), 1.0) * 0.04)
    return max(0, vmin - pad * 0.35), vmax + pad


def plot_r2_bar(series, title, outfile, color, y_focus=None):
    s = series.sort_values(ascending=False)
    ylo, yhi = _ylim_r2(s, y_focus=y_focus)
    fig, ax = plt.subplots(figsize=RANK_BAR_FIGSIZE)
    bars = ax.bar(
        range(len(s)), s.values, color=color, width=SINGLE_BAR_WIDTH, edgecolor="none"
    )
    ax.set_xticks(range(len(s)))
    ax.set_xticklabels(
        s.index,
        rotation=X_TICK_ROTATION,
        ha="center" if X_TICK_ROTATION == 0 else "right",
    )
    ax.grid(
        axis="y", linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH
    )
    ax.set_ylim(ylo, yhi)
    ax.set_yticks(np.arange(np.floor(ylo * 100) / 100, yhi + 1e-4, R2_YTICK_STEP))
    style_axis_text(
        ax,
        xlabel=X_LABEL_VI,
        ylabel="R²",
        title=title,
        xlabel_fontsize=RANK_AXIS_LABEL_FONT_SIZE,
        ylabel_fontsize=RANK_AXIS_LABEL_FONT_SIZE,
    )
    add_bar_labels(ax, bars, ylo, yhi)
    plt.tight_layout()
    fig.savefig(outfile, dpi=FIG_DPI)
    plt.close(fig)


def plot_compare_bars_3(df_comb, title, outfile, y_focus=None):
    s_up = df_comb["Upgraded_OOF_R2"]
    s_b = df_comb["Base_OOF_R2"]
    s_t = df_comb["Trad_OOF_R2"]
    ylo, yhi = _ylim_r2(pd.concat([s_up, s_b, s_t]), y_focus=y_focus)
    idx = np.arange(len(df_comb))
    w = GROUPED_BAR_WIDTH
    fig, ax = plt.subplots(figsize=COMPARE_BAR_FIGSIZE)
    b1 = ax.bar(
        idx - w, s_up.values, width=w, label=MODEL_LABEL_UPGRADE, color=COLOR_UPGRADE
    )
    b2 = ax.bar(idx, s_b.values, width=w, label=MODEL_LABEL_BASE, color=COLOR_BASE)
    b3 = ax.bar(idx + w, s_t.values, width=w, label=MODEL_NAME_TRAD, color=COLOR_TRAD)
    ax.set_xticks(idx)
    ax.set_xticklabels(df_comb.index)
    ax.grid(
        axis="y", linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH
    )
    yhi_plot = min(1.0, yhi + COMPARE_LEGEND_HEADROOM)
    ax.set_ylim(ylo, yhi_plot)
    ax.set_yticks(np.arange(np.floor(ylo * 100) / 100, yhi_plot + 1e-4, R2_YTICK_STEP))
    style_axis_text(
        ax,
        xlabel=X_LABEL_VI,
        ylabel="R²",
        title=title,
        xlabel_fontsize=RANK_AXIS_LABEL_FONT_SIZE,
        ylabel_fontsize=RANK_AXIS_LABEL_FONT_SIZE,
    )
    add_bar_labels(
        ax,
        b1,
        ylo,
        yhi_plot,
        fontsize=GROUPED_BAR_LABEL_FONT_SIZE,
        offset_multiplier=1.2,
        bbox_alpha=GROUPED_BAR_LABEL_BBOX_ALPHA,
        x_shift=-0.018,
    )
    add_bar_labels(
        ax,
        b2,
        ylo,
        yhi_plot,
        fontsize=GROUPED_BAR_LABEL_FONT_SIZE,
        offset_multiplier=1.2,
        bbox_alpha=GROUPED_BAR_LABEL_BBOX_ALPHA,
    )
    add_bar_labels(
        ax,
        b3,
        ylo,
        yhi_plot,
        fontsize=GROUPED_BAR_LABEL_FONT_SIZE,
        offset_multiplier=1.2,
        bbox_alpha=GROUPED_BAR_LABEL_BBOX_ALPHA,
        x_shift=0.018,
    )
    lg = ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.992, 0.995),
        ncol=3,
        columnspacing=1.8,
        handletextpad=0.8,
        framealpha=0.95,
    )
    style_legend(lg)
    plt.tight_layout()
    fig.savefig(outfile, dpi=FIG_DPI)
    plt.close(fig)


def plot_metric_rankings(df_rank, title, outfile):
    if df_rank.empty:
        return
    fig, axes = plt.subplots(3, 1, figsize=METRIC_RANK_FIGSIZE)
    for ax, (mc, ml, lower_better, color, best_color) in zip(axes, METRIC_SPECS):
        ranked = df_rank[["VI_Name", mc]].sort_values(mc, ascending=lower_better)
        x = np.arange(len(ranked))
        bars = ax.bar(
            x, ranked[mc].values, color=color, width=SINGLE_BAR_WIDTH, edgecolor="none"
        )
        if len(bars):
            bars[0].set_color(best_color)
        ylo, yhi = (
            _ylim_r2(ranked[mc], y_focus=Y_FOCUS)
            if mc == "OOF_R2"
            else _ylim_pos(ranked[mc])
        )
        ax.set_ylim(ylo, yhi)
        ax.set_xticks(x)
        ax.set_xticklabels(
            ranked["VI_Name"],
            rotation=METRIC_X_TICK_ROTATION,
            ha="right" if METRIC_X_TICK_ROTATION else "center",
        )
        ax.grid(
            axis="y",
            linestyle=GRID_LINESTYLE,
            alpha=GRID_ALPHA,
            linewidth=GRID_LINEWIDTH,
        )
        better_text = "Lower is better" if lower_better else "Higher is better"
        ax.set_title(
            f"{ml} ({better_text}; Best: {ranked.iloc[0]['VI_Name']})",
            fontsize=SUBPLOT_TITLE_FONT_SIZE,
            fontweight=TITLE_FONT_WEIGHT,
            fontfamily=FONT_FAMILY,
        )
        style_axis_text(ax, xlabel=X_LABEL_VI, ylabel=ml)
        add_bar_labels(ax, bars, ylo, yhi)
    if title:
        fig.suptitle(
            title,
            fontsize=TITLE_FONT_SIZE,
            fontweight=TITLE_FONT_WEIGHT,
            fontfamily=FONT_FAMILY,
        )
        plt.tight_layout(rect=(0, 0, 1, 0.97))
    else:
        plt.tight_layout()
    fig.savefig(outfile, dpi=FIG_DPI)
    plt.close(fig)


def plot_model_metric_summary(metrics_df, title, outfile):
    if metrics_df.empty:
        return
    fig, axes = plt.subplots(3, 1, figsize=MODEL_METRIC_FIGSIZE)
    for ax, (mc, ml, lower_better, _, best_color) in zip(axes, METRIC_SPECS):
        ranked = metrics_df.sort_values(mc, ascending=lower_better).reset_index(
            drop=True
        )
        x = np.arange(len(ranked))
        bars = ax.bar(
            x,
            ranked[mc].values,
            color=ranked["Color"].values,
            width=SINGLE_BAR_WIDTH,
            edgecolor="none",
        )
        if len(bars):
            bars[0].set_edgecolor(best_color)
            bars[0].set_linewidth(1.4)
        ylo, yhi = _ylim_r2(ranked[mc]) if mc == "OOF_R2" else _ylim_pos(ranked[mc])
        ax.set_ylim(ylo, yhi)
        ax.set_xticks(x)
        ax.set_xticklabels(ranked["Model"])
        ax.grid(
            axis="y",
            linestyle=GRID_LINESTYLE,
            alpha=GRID_ALPHA,
            linewidth=GRID_LINEWIDTH,
        )
        style_axis_text(ax, xlabel=X_LABEL_MODEL, ylabel=ml)
        ax.set_title(
            f"{ml} ({'Lower is better' if lower_better else 'Higher is better'})",
            fontsize=SUBPLOT_TITLE_FONT_SIZE,
            fontweight=TITLE_FONT_WEIGHT,
            fontfamily=FONT_FAMILY,
        )
        add_bar_labels(ax, bars, ylo, yhi)
    if title:
        fig.suptitle(
            title,
            fontsize=TITLE_FONT_SIZE,
            fontweight=TITLE_FONT_WEIGHT,
            fontfamily=FONT_FAMILY,
        )
        plt.tight_layout(rect=(0, 0, 1, 0.97))
    else:
        plt.tight_layout()
    fig.savefig(outfile, dpi=FIG_DPI)
    plt.close(fig)


def plot_best_vi_across_porosity(df_vi, title, outfile):
    if df_vi.empty:
        return
    fig = plt.figure(figsize=BEST_VI_POROSITY_FIGSIZE)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.12], hspace=0.28)
    ax_r2 = fig.add_subplot(gs[0, :])
    ax_rmse = fig.add_subplot(gs[1, 0])
    ax_mae = ax_rmse.twinx()
    x = np.arange(len(df_vi))
    labels = df_vi["Porosity_Label"].tolist()
    r2_v = df_vi["OOF_R2"].values
    rmse_v = df_vi["OOF_RMSE"].values
    mae_v = df_vi["OOF_MAE"].values
    bars_r2 = ax_r2.bar(
        x, r2_v, color=COLOR_METRIC_R2, width=POROSITY_BAR_WIDTH, edgecolor="none"
    )
    bars_r2[int(np.argmax(r2_v))].set_color(COLOR_METRIC_R2_BEST)
    ylo, yhi = _ylim_r2(df_vi["OOF_R2"], min_span=0.035, pad=0.006)
    ax_r2.set_ylim(ylo, yhi)
    ax_r2.set_xticks(x)
    ax_r2.set_xticklabels(
        labels,
        rotation=POROSITY_X_TICK_ROTATION,
        ha="right" if POROSITY_X_TICK_ROTATION else "center",
    )
    ax_r2.grid(
        axis="y", linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH
    )
    ax_r2.set_yticks(np.arange(np.floor(ylo * 100) / 100, yhi + 1e-4, R2_YTICK_STEP))
    style_axis_text(
        ax_r2,
        ylabel="R²",
        xlabel_fontsize=BEST_VI_AXIS_LABEL_FONT_SIZE,
        ylabel_fontsize=BEST_VI_AXIS_LABEL_FONT_SIZE,
    )
    add_bar_labels(ax_r2, bars_r2, ylo, yhi)

    err_w = ERROR_BAR_WIDTH
    b_rmse = ax_rmse.bar(
        x - err_w / 2,
        rmse_v,
        width=err_w,
        color=COLOR_METRIC_RMSE,
        edgecolor="none",
        label="RMSE",
    )
    b_mae = ax_mae.bar(
        x + err_w / 2,
        mae_v,
        width=err_w,
        color=COLOR_METRIC_MAE,
        edgecolor="none",
        label="MAE",
    )
    b_rmse[int(np.argmin(rmse_v))].set_color(COLOR_METRIC_RMSE_BEST)
    b_mae[int(np.argmin(mae_v))].set_color(COLOR_METRIC_MAE_BEST)
    rylo, ryhi = _ylim_pos(df_vi["OOF_RMSE"], pad_ratio=0.04)
    mylo, myhi = _ylim_pos(df_vi["OOF_MAE"], pad_ratio=0.04)
    ax_rmse.set_ylim(rylo, ryhi)
    ax_mae.set_ylim(mylo, myhi)
    ax_rmse.set_xticks(x)
    ax_rmse.set_xticklabels(labels)
    ax_mae.tick_params(
        axis="x", which="both", bottom=False, top=False, labelbottom=False
    )
    ax_rmse.grid(
        axis="y", linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH
    )
    style_axis_text(
        ax_rmse,
        xlabel=X_LABEL_POROSITY,
        ylabel="RMSE (g/m²)",
        xlabel_pad=POROSITY_X_LABEL_PAD,
        xlabel_fontsize=BEST_VI_AXIS_LABEL_FONT_SIZE,
        ylabel_fontsize=BEST_VI_AXIS_LABEL_FONT_SIZE,
    )
    style_axis_text(
        ax_mae, ylabel="MAE (g/m²)", ylabel_fontsize=BEST_VI_AXIS_LABEL_FONT_SIZE
    )
    add_bar_labels(
        ax_rmse,
        b_rmse,
        rylo,
        ryhi,
        decimals=0,
        fontsize=GROUPED_BAR_LABEL_FONT_SIZE,
        x_shift=-0.018,
    )
    add_bar_labels(
        ax_mae,
        b_mae,
        mylo,
        myhi,
        decimals=0,
        fontsize=GROUPED_BAR_LABEL_FONT_SIZE,
        x_shift=0.018,
    )
    lg = ax_rmse.legend(
        handles=[
            Patch(facecolor=COLOR_METRIC_RMSE, label="RMSE"),
            Patch(facecolor=COLOR_METRIC_MAE, label="MAE"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        ncol=2,
        framealpha=0.95,
    )
    style_legend(lg)
    if title:
        fig.suptitle(
            title,
            fontsize=TITLE_FONT_SIZE,
            fontweight=TITLE_FONT_WEIGHT,
            fontfamily=FONT_FAMILY,
        )
    plt.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(outfile, dpi=FIG_DPI)
    plt.close(fig)


def scatter_residual(y_true, y_pred, prefix, out_dir, color, metrics=None):
    fig, ax = plt.subplots(figsize=SCATTER_FIGSIZE)
    mn = float(min(np.min(y_true), np.min(y_pred)))
    mx = float(max(np.max(y_true), np.max(y_pred)))
    ax.plot(
        [mn, mx],
        [mn, mx],
        REF_LINE_STYLE,
        lw=REF_LINE_WIDTH,
        color=REF_LINE_COLOR,
        zorder=1,
    )
    ax.scatter(
        y_true,
        y_pred,
        s=TOPN_SCATTER_POINT_SIZE,
        alpha=SCATTER_ALPHA,
        edgecolors=SCATTER_EDGE_COLOR,
        linewidths=SCATTER_EDGE_WIDTH,
        c=color,
        zorder=2,
    )
    if len(y_true) >= 2:
        sl, ic = np.polyfit(y_true, y_pred, 1)
        xf = np.linspace(mn, mx, 200)
        ax.plot(
            xf,
            sl * xf + ic,
            TREND_LINE_STYLE,
            lw=TREND_LINE_WIDTH,
            color=TREND_LINE_COLOR,
            zorder=3,
        )
    if metrics is None:
        metrics = calc_metrics(y_true, y_pred)
    metric_text = (
        f"R² = {metrics['OOF_R2']:.3f}\n"
        f"RMSE = {metrics['OOF_RMSE']:.3f}\n"
        f"MAE = {metrics['OOF_MAE']:.3f}"
    )
    ax.text(
        0.02,
        0.98,
        metric_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=METRIC_TEXT_FONT_SIZE,
        fontfamily=FONT_FAMILY,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", alpha=0.85),
    )
    style_axis_text(ax, xlabel=X_LABEL_AGB, ylabel=Y_LABEL_OOF)
    ax.grid(True, linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"oof_scatter_{prefix}.png"), dpi=FIG_DPI)
    plt.close(fig)

    res = y_true - y_pred
    fig, ax = plt.subplots(figsize=RESIDUAL_FIGSIZE)
    ax.plot(
        range(1, len(res) + 1),
        res,
        marker="o",
        linewidth=RESIDUAL_LINE_WIDTH,
        color=COLOR_RESIDUAL_LINE,
    )
    ax.axhline(0, color=COLOR_ZERO_LINE, linestyle="--", linewidth=ZERO_LINE_WIDTH)
    style_axis_text(ax, xlabel=X_LABEL_SAMPLE_ID, ylabel=Y_LABEL_RESIDUAL)
    ax.grid(True, linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"oof_residuals_{prefix}.png"), dpi=FIG_DPI)
    plt.close(fig)


def scatter_main(y_true, y_pred, y_label, color, prefix, out_dir, metrics=None):
    fig, ax = plt.subplots(figsize=SCATTER_FIGSIZE)
    mn = float(min(np.min(y_true), np.min(y_pred)))
    mx = float(max(np.max(y_true), np.max(y_pred)))
    ax.plot(
        [mn, mx],
        [mn, mx],
        REF_LINE_STYLE,
        lw=REF_LINE_WIDTH,
        color=REF_LINE_COLOR,
        zorder=1,
    )
    ax.scatter(
        y_true,
        y_pred,
        s=MAIN_SCATTER_POINT_SIZE,
        alpha=SCATTER_ALPHA,
        edgecolors=SCATTER_EDGE_COLOR,
        linewidths=SCATTER_EDGE_WIDTH,
        c=color,
        zorder=2,
    )
    if len(y_true) >= 2:
        sl, ic = np.polyfit(y_true, y_pred, 1)
        xf = np.linspace(mn, mx, 200)
        ax.plot(
            xf,
            sl * xf + ic,
            TREND_LINE_STYLE,
            lw=TREND_LINE_WIDTH,
            color=TREND_LINE_COLOR,
            zorder=3,
        )
    if metrics is None:
        metrics = calc_metrics(y_true, y_pred)
    metric_text = (
        f"R² = {metrics['OOF_R2']:.3f}\n"
        f"RMSE = {metrics['OOF_RMSE']:.3f}\n"
        f"MAE = {metrics['OOF_MAE']:.3f}"
    )
    ax.text(
        0.02,
        0.98,
        metric_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=METRIC_TEXT_FONT_SIZE,
        fontfamily=FONT_FAMILY,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", alpha=0.85),
    )
    style_axis_text(ax, xlabel=X_LABEL_AGB, ylabel=y_label)
    ax.grid(True, linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"MAIN_scatter_{prefix}.png"), dpi=FIG_DPI)
    plt.close(fig)



if PLOT_FIGURES:
    primary_plot_df = primary_metrics_df.copy()
    primary_colors = {
        MODEL_NAME_UPGRADE: COLOR_UPGRADE,
        MODEL_NAME_BASE: COLOR_BASE,
        MODEL_NAME_TRAD: COLOR_TRAD,
        MODEL_NAME_CAH: COLOR_CAH,
    }
    primary_plot_df["Color"] = primary_plot_df["Model"].map(primary_colors)
    plot_model_metric_summary(
        primary_plot_df,
        "",
        os.path.join(OUT_ROOT, "PRIMARY_nested_pipeline_metric_comparison.png"),
    )
    primary_axis_labels = {
        MODEL_NAME_UPGRADE: Y_LABEL_UPGRADE,
        MODEL_NAME_BASE: Y_LABEL_BASE,
        MODEL_NAME_TRAD: Y_LABEL_TRAD,
        MODEL_NAME_CAH: Y_LABEL_CAH,
    }
    for model_name, model_oof in pipeline_oof_by_model.items():
        valid = np.isfinite(model_oof) & np.isfinite(y_fid)
        if valid.sum() < 3:
            continue
        model_metrics = calc_metrics(y_fid[valid], model_oof[valid])
        scatter_main(
            y_fid[valid],
            model_oof[valid],
            primary_axis_labels[model_name],
            primary_colors[model_name],
            f"PRIMARY_{model_name.replace(' ', '_')}_{CV_TAG}",
            OUT_ROOT,
            model_metrics,
        )

    plot_r2_bar(
        df_base.set_index("VI_Name")["OOF_R2"],
        "",
        os.path.join(base_out_dir, f"r2_rank_bar_base_{CV_TAG}.png"),
        COLOR_BASE,
        y_focus=Y_FOCUS,
    )
    plot_metric_rankings(
        df_base, "", os.path.join(base_out_dir, f"metric_rank_base_{CV_TAG}.png")
    )
    plot_r2_bar(
        df_trad.set_index("VI_Name")["OOF_R2"],
        "",
        os.path.join(base_out_dir, f"r2_rank_bar_trad_{CV_TAG}.png"),
        COLOR_TRAD,
        y_focus=Y_FOCUS,
    )
    plot_metric_rankings(
        df_trad, "", os.path.join(base_out_dir, f"metric_rank_trad_{CV_TAG}.png")
    )

    for vi in df_base.head(TOPN_PLOTS)["VI_Name"]:
        d = best_for_plot_base[vi]
        scatter_residual(
            d["y"], d["oof"], f"base_k1_{vi}_{CV_TAG}", base_out_dir, COLOR_BASE, d
        )
    for vi in df_trad.head(TOPN_PLOTS)["VI_Name"]:
        d = best_for_plot_trad[vi]
        scatter_residual(
            d["y"], d["oof"], f"trad_CAHVI_{vi}_{CV_TAG}", base_out_dir, COLOR_TRAD, d
        )

    for scen, best_up in best_for_plot_up_by_scen.items():
        out_dir = os.path.join(OUT_ROOT, f"POR_{scen}")
        df_up = df_up_by_scen[scen]
        plot_r2_bar(
            df_up.set_index("VI_Name")["OOF_R2"],
            "",
            os.path.join(out_dir, f"r2_rank_bar_upgraded_{CV_TAG}_{scen}.png"),
            COLOR_UPGRADE,
            y_focus=Y_FOCUS,
        )
        plot_metric_rankings(
            df_up,
            "",
            os.path.join(out_dir, f"metric_rank_upgraded_{CV_TAG}_{scen}.png"),
        )

        comb_csv = os.path.join(out_dir, f"VI_Ranking_Combined_{CV_TAG}_{scen}.csv")
        comb_df = pd.read_csv(comb_csv).set_index("VI_Name")
        plot_compare_bars_3(
            comb_df,
            "",
            os.path.join(out_dir, f"r2_rank_bar_COMBINED_ALL_{CV_TAG}_{scen}.png"),
            y_focus=Y_FOCUS,
        )

        for vi in df_up.head(TOPN_PLOTS)["VI_Name"]:
            d = best_up[vi]
            scatter_residual(
                d["y"],
                d["oof"],
                f"upgraded_{vi}_{CV_TAG}_{scen}",
                out_dir,
                COLOR_UPGRADE,
                d,
            )


        if len(comb_df) > 0:
            best_vi = comb_df.index[0]
            if best_vi in best_up:
                d_up = best_up[best_vi]
                scatter_main(
                    d_up["y"],
                    d_up["oof"],
                    Y_LABEL_UPGRADE,
                    COLOR_UPGRADE,
                    f"UPGRADE_{best_vi}_{scen}",
                    out_dir,
                    d_up,
                )
            if best_vi in best_for_plot_base:
                d_b = best_for_plot_base[best_vi]
                scatter_main(
                    d_b["y"],
                    d_b["oof"],
                    Y_LABEL_BASE,
                    COLOR_BASE,
                    f"CVMVI_{best_vi}_{scen}",
                    out_dir,
                    d_b,
                )
            if best_vi in best_for_plot_trad:
                d_t = best_for_plot_trad[best_vi]
                scatter_main(
                    d_t["y"],
                    d_t["oof"],
                    Y_LABEL_TRAD,
                    COLOR_TRAD,
                    f"CAHVI_{best_vi}_{scen}",
                    out_dir,
                    d_t,
                )
            if cah_model is not None:
                scatter_main(
                    cah_model["y"],
                    cah_model["oof"],
                    Y_LABEL_CAH,
                    COLOR_CAH,
                    f"CAH_ONLY_{scen}",
                    out_dir,
                    cah_model,
                )

            mm_rows = []
            if best_vi in best_up:
                mm_rows.append(
                    {
                        "Model": MODEL_LABEL_UPGRADE,
                        "Color": COLOR_UPGRADE,
                        **{
                            k: best_up[best_vi][k]
                            for k in ["OOF_R2", "OOF_RMSE", "OOF_MAE"]
                        },
                    }
                )
            if best_vi in best_for_plot_base:
                mm_rows.append(
                    {
                        "Model": MODEL_LABEL_BASE,
                        "Color": COLOR_BASE,
                        **{
                            k: best_for_plot_base[best_vi][k]
                            for k in ["OOF_R2", "OOF_RMSE", "OOF_MAE"]
                        },
                    }
                )
            if best_vi in best_for_plot_trad:
                mm_rows.append(
                    {
                        "Model": MODEL_NAME_TRAD,
                        "Color": COLOR_TRAD,
                        **{
                            k: best_for_plot_trad[best_vi][k]
                            for k in ["OOF_R2", "OOF_RMSE", "OOF_MAE"]
                        },
                    }
                )
            if cah_model is not None:
                mm_rows.append(
                    {
                        "Model": MODEL_NAME_CAH,
                        "Color": COLOR_CAH,
                        **{k: cah_model[k] for k in ["OOF_R2", "OOF_RMSE", "OOF_MAE"]},
                    }
                )
            mm_df = pd.DataFrame(mm_rows)
            mm_df.drop(columns=["Color"]).to_csv(
                os.path.join(out_dir, f"model_metric_summary_{best_vi}_{scen}.csv"),
                index=False,
                encoding="utf-8-sig",
            )
            plot_model_metric_summary(
                mm_df,
                f"Model metric summary (Best VI: {best_vi})",
                os.path.join(out_dir, f"model_metric_summary_{best_vi}_{scen}.png"),
            )


    if all_up_df_sorted is not None and global_best_vi is not None:
        sub = all_up_df_sorted[all_up_df_sorted["VI_Name"] == global_best_vi].copy()
        sub["Scenario_Sort_Key"] = sub["Porosity_Scenario"].apply(scenario_sort_key)
        sub = sub.sort_values("Scenario_Sort_Key", kind="mergesort")
        sub.drop(columns="Scenario_Sort_Key", errors="ignore").to_csv(
            os.path.join(OUT_ROOT, f"Best_VI_Across_Porosity_{global_best_vi}.csv"),
            index=False,
            encoding="utf-8-sig",
        )
        plot_best_vi_across_porosity(
            sub,
            "",
            os.path.join(OUT_ROOT, f"Best_VI_Across_Porosity_{global_best_vi}.png"),
        )

print("\nCompleted. Outputs:", OUT_ROOT)
