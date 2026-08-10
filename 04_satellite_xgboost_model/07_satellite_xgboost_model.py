





















from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, version

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from dataclasses import dataclass
from pathlib import Path
from tempfile import gettempdir
from typing import Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap

from matplotlib.cm import ScalarMappable
from matplotlib.colors import (
    LinearSegmentedColormap,
    ListedColormap,
    BoundaryNorm,
    Normalize,
)
from matplotlib.patches import Rectangle
from matplotlib.ticker import ScalarFormatter, MaxNLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import gaussian_filter1d

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor


ASCII_TMP = str(Path(gettempdir()) / "agb_xgb_joblib")
os.makedirs(ASCII_TMP, exist_ok=True)
os.environ.update(
    {
        "JOBLIB_TEMP_FOLDER": ASCII_TMP,
        "TMPDIR": ASCII_TMP,
        "TEMP": ASCII_TMP,
        "TMP": ASCII_TMP,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "font.size": 11,
        "axes.labelsize": 14,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "axes.unicode_minus": False,
    }
)


DEFAULT_DATA_DIR = Path(
    os.environ.get(
        "XGB_DATA_DIR",
        "data",
    )
)
DATASET_FILENAMES = {
    "July": "July.xlsx",
    "August": "August.xlsx",
    "September": "September.xlsx",
    "All": "All.xlsx",
}
DATASETS = {
    name: DEFAULT_DATA_DIR / filename for name, filename in DATASET_FILENAMES.items()
}


OUTPUT_ROOT = Path(
    os.environ.get(
        "XGB_OUTPUT_DIR",
        "outputs",
    )
)
FIGURES_DIRNAME = "figures"
TARGET_COLUMN: str | None = None

RANDOM_STATE = 42
OUTER_FOLDS = 5
INNER_FOLDS = 5
MAX_SHAP_DEP_PLOTS = 8




DATASET_RANDOM_STATES: Dict[str, int] = {
    name: RANDOM_STATE for name in DATASET_FILENAMES
}












N_TRIALS_UNIFIED = int(os.environ.get("XGB_N_TRIALS", "100"))

UNIFIED_SEARCH_SPACE = {

    "n_estimators": ("int", 500, 1200),

    "max_depth": ("int", 3, 5),

    "learning_rate": ("float", 0.02, 0.06, "log"),

    "subsample": ("float", 0.70, 0.90),
    "colsample_bytree": ("float", 0.60, 0.85),
    "colsample_bylevel": ("float", 0.60, 0.90),



    "min_child_weight": ("float", 8.0, 45.0),
    "gamma": ("float", 1.0, 7.0),
    "reg_alpha": ("float", 0.05, 3.0, "log"),
    "reg_lambda": ("float", 5.0, 70.0, "log"),
}

TUNING_PROFILES: Dict[str, Dict[str, object]] = {
    "July": {
        "inner_folds": 5,
        "n_trials": N_TRIALS_UNIFIED,
        "search_space": UNIFIED_SEARCH_SPACE,
    },
    "August": {
        "inner_folds": 5,
        "n_trials": N_TRIALS_UNIFIED,
        "search_space": UNIFIED_SEARCH_SPACE,
    },
    "September": {
        "inner_folds": 5,
        "n_trials": N_TRIALS_UNIFIED,
        "search_space": UNIFIED_SEARCH_SPACE,
    },
    "All": {
        "inner_folds": 5,
        "n_trials": N_TRIALS_UNIFIED,
        "search_space": UNIFIED_SEARCH_SPACE,
    },
}






XGB_TREE_METHOD = "hist"
XGB_N_JOBS = -1
XGB_PREFERRED_DEVICE = "cpu"


SHAP_TOP_FEATURES = 15
GROUP_REMAINING_FEATURES = True
SHAP_MAX_DISPLAY = SHAP_TOP_FEATURES + (1 if GROUP_REMAINING_FEATURES else 0)
SHAP_BACKGROUND_SIZE = 800


SHAP_DEP_COLOR_MODE = "self"
COLOR_CLIP_PERCENTILES = (5, 95)


ADD_SMOOTH_LINE = True
SMOOTH_FRAC = 0.25
DEPENDENCE_POINT_ALPHA = 0.68


PARITY_FIGSIZE = (7.0, 7.0)
OUTPUT_DPI = 600
PARITY_DPI = OUTPUT_DPI
PARITY_AXIS_MIN = 0
HEXBIN_GRID_SIZE = 42
DEPENDENCE_FIGSIZE = (8.0, 4.5)
SHAP_FIGSIZE = PARITY_FIGSIZE


HEXBIN_COLORBAR_CONFIG = {
    "July": {
        "train_bounds": [1, 11, 26, 56, 121],
        "train_labels": ["1-10", "11-25", "26-55", "56-120", ">120"],
        "test_bounds": [1, 6, 11, 21, 36],
        "test_labels": ["1-5", "6-10", "11-20", "21-35", ">35"],
    },
    "August": {
        "train_bounds": [1, 11, 31, 71, 151],
        "train_labels": ["1-10", "11-30", "31-70", "71-150", ">150"],
        "test_bounds": [1, 6, 11, 21, 36],
        "test_labels": ["1-5", "6-10", "11-20", "21-35", ">35"],
    },
    "September": {
        "train_bounds": [1, 11, 26, 61, 121],
        "train_labels": ["1-10", "11-25", "26-60", "61-120", ">120"],
        "test_bounds": [1, 6, 11, 21, 41],
        "test_labels": ["1-5", "6-10", "11-20", "21-40", ">40"],
    },
    "All": {
        "train_bounds": [1, 21, 61, 151, 351],
        "train_labels": ["1-20", "21-60", "61-150", "151-350", ">350"],
        "test_bounds": [1, 11, 31, 61, 101],
        "test_labels": ["1-10", "11-30", "31-60", "61-100", ">100"],
    },
}


PARITY_XLABEL = "UAV developed total AGB (g/m$^2$)"
PARITY_YLABEL = "Satellite developed total AGB (g/m$^2$)"
PARITY_CBAR_LABEL = "Count"

SHAP_XLABEL = "SHAP value (impact on model output)"
SHAP_CBAR_LABEL = "Feature value"

DEPENDENCE_CBAR_LABEL = "Feature value"


COMMON_FRAME_LEFT = 0.16
COMMON_FRAME_RIGHT = 0.90
COMMON_FRAME_BOTTOM = 0.20
COMMON_FRAME_TOP = 0.94

RIGHT_INNER_BLANK_RATIO = 0.10

SCATTER_LEFT = COMMON_FRAME_LEFT
SCATTER_RIGHT = COMMON_FRAME_RIGHT
SCATTER_BOTTOM = COMMON_FRAME_BOTTOM
SCATTER_TOP = COMMON_FRAME_TOP

SCATTER_AXIS_LABEL_SIZE = 15
SCATTER_TICK_SIZE = 13
SCATTER_METRIC_SIZE = 11

SCATTER_CBAR_WIDTH = "12%"
SCATTER_CBAR_HEIGHT = "34%"
SCATTER_CBAR_LOC = "lower right"
SCATTER_CBAR_BORDERPAD = 0.9
SCATTER_CBAR_TITLE_SIZE = 9
SCATTER_CBAR_TICK_SIZE = 8

SCATTER_CBAR_BAR_LEFT = 0.06
SCATTER_CBAR_BAR_WIDTH = 0.36
SCATTER_CBAR_TEXT_X = 0.52
SCATTER_CBAR_BORDER_COLOR = "#666666"
SCATTER_CBAR_BORDER_WIDTH = 0.7


SHAP_FIG_WIDTH = 13.2
SHAP_LEFT = 0.18
SHAP_RIGHT = SHAP_LEFT + (COMMON_FRAME_RIGHT - COMMON_FRAME_LEFT)
SHAP_BOTTOM = COMMON_FRAME_BOTTOM
SHAP_TOP = COMMON_FRAME_TOP
SHAP_YTICK_SIZE = 12
SHAP_XLABEL_SIZE = 15
SHAP_XTICK_SIZE = 12

SHAP_BAR_COLOR_LEVEL = 0.40
SHAP_BAR_ALPHA = 0.45

SHAP_OTHER_LABEL = "Others"

SHAP_CBAR_BOTTOM = 0.075
SHAP_CBAR_TEXT_WIDTH_RATIO = 0.13
SHAP_CBAR_GAP_RATIO = 0.020
SHAP_CBAR_BAR_WIDTH_RATIO = 0.22
SHAP_CBAR_HEIGHT = 0.008
SHAP_CBAR_LABEL_SIZE = 10
SHAP_CBAR_TICK_SIZE = 10
SHAP_CBAR_LOWHIGH_PAD = 0.008


DEPENDENCE_AXIS_LABEL_SIZE = 14
DEPENDENCE_TICK_SIZE = 12
DEPENDENCE_BOTTOM = 0.20
DEPENDENCE_CBAR_BOTTOM = 0.075
DEPENDENCE_CBAR_TEXT_WIDTH_RATIO = 0.13
DEPENDENCE_CBAR_GAP_RATIO = 0.020
DEPENDENCE_CBAR_BAR_WIDTH_RATIO = 0.22
DEPENDENCE_CBAR_HEIGHT = 0.008
DEPENDENCE_CBAR_LABEL_SIZE = 10
DEPENDENCE_CBAR_TICK_SIZE = 10
DEPENDENCE_CBAR_LOWHIGH_PAD = 0.008


SHAP_POINT_SIZE = 8.85
DEPENDENCE_POINT_SIZE = 12.0
DEPENDENCE_POINT_EDGE_WIDTH = 0.0
DEPENDENCE_LINE_WIDTH = 1.8
DEPENDENCE_LINE_ALPHA = 0.78
DEPENDENCE_ZERO_LINE = True
DEPENDENCE_RUG_ON_TOP = False


STYLE_MAP = {
    "July": {
        "hexbin_colors": [
            "#F1F4F1",
            "#DCE6E0",
            "#BCD0C4",
            "#92B09F",
            "#628474",
            "#3C5F51",
        ],
        "shap_colors": ["#FFD84D", "#14532D"],
        "dep_colors": ["#FFD84D", "#14532D"],
        "line_color": "#14532D",
    },
    "August": {
        "hexbin_colors": [
            "#F6F2EB",
            "#E5D7C3",
            "#CFB898",
            "#AE916E",
            "#84674B",
            "#5D4736",
        ],
        "shap_colors": ["#FFD84D", "#9A3412"],
        "dep_colors": ["#FFD84D", "#9A3412"],
        "line_color": "#7C2D12",
    },
    "September": {
        "hexbin_colors": [
            "#F3F0F7",
            "#DED5E8",
            "#C2B6D3",
            "#9E90B7",
            "#75658D",
            "#544567",
        ],
        "shap_colors": ["#FFD84D", "#7E22CE"],
        "dep_colors": ["#FFD84D", "#7E22CE"],
        "line_color": "#6B21A8",
    },
    "All": {
        "hexbin_colors": [
            "#EEF3F7",
            "#D8E1EA",
            "#B3C2D0",
            "#869CB0",
            "#5C7790",
            "#3B526A",
        ],
        "shap_colors": ["#67E8F9", "#123A8C"],
        "dep_colors": ["#67E8F9", "#123A8C"],
        "line_color": "#123A8C",
    },
}


@dataclass
class SplitData:
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


@dataclass
class ValidationOutcome:
    best_params: Dict[str, float]
    final_params: Dict[str, float]
    train_in_sample_pred: np.ndarray
    train_oof_pred: np.ndarray
    test_pred: np.ndarray
    train_in_sample_metrics: Dict[str, float]
    train_oof_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    inner_cv_rmse_mean: float
    inner_cv_rmse_std: float
    inner_cv_gap_mean: float
    split_seed: int


_XGB_RUNTIME_PROFILE: Dict[str, object] | None = None


def make_cmap(colors: List[str], name: str) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(name, colors, N=256)


def make_two_tone_cmap(colors: List[str], name: str) -> LinearSegmentedColormap:
    if len(colors) < 2:
        raise ValueError(f"{name} ???? 2 ???")
    return LinearSegmentedColormap.from_list(name, [colors[0], colors[-1]], N=256)


def make_discrete_cmap(
    base_cmap: LinearSegmentedColormap, n: int = 5
) -> ListedColormap:
    vals = np.linspace(0.20, 1.00, n)
    return ListedColormap([base_cmap(v) for v in vals])


def slugify_name(name: str) -> str:
    safe = name.lower()
    for old, new in [(" ", "_"), ("-", "_"), ("/", "_"), ("\\", "_"), (".", "_")]:
        safe = safe.replace(old, new)
    while "__" in safe:
        safe = safe.replace("__", "_")
    return safe.strip("_")


def get_software_versions() -> Dict[str, str]:
    package_map = {
        "numpy": "numpy",
        "pandas": "pandas",
        "scikit-learn": "scikit-learn",
        "xgboost": "xgboost",
        "optuna": "optuna",
        "shap": "shap",
        "matplotlib": "matplotlib",
        "joblib": "joblib",
        "scipy": "scipy",
        "openpyxl": "openpyxl",
    }
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for output_name, distribution_name in package_map.items():
        try:
            versions[output_name] = version(distribution_name)
        except PackageNotFoundError:
            versions[output_name] = "not installed"
    return versions


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reserve_right_inner_blank(ax, blank_ratio: float = RIGHT_INNER_BLANK_RATIO) -> None:
    x0, x1 = ax.get_xlim()
    span = float(x1 - x0)
    if not np.isfinite(span) or span <= 0:
        return
    pad = span * blank_ratio / max(1e-6, 1.0 - blank_ratio)
    ax.set_xlim(x0, x1 + pad)


def make_stratify_bins(y: pd.Series, n_bins: int = 10) -> pd.Series:
    n_unique = y.nunique()
    effective_bins = max(2, min(n_bins, n_unique))
    bins = pd.qcut(y, q=effective_bins, duplicates="drop")
    return bins.astype(str)


def get_stratified_kfold_indices(
    x: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    random_state: int,
    n_bins: int = 10,
):
    bins = make_stratify_bins(y, n_bins=n_bins)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return skf.split(x, bins)


def load_dataset(
    data_path: Path,
    target_column: str | None = None,
) -> Tuple[pd.DataFrame, pd.Series, str]:
    df = pd.read_excel(data_path)
    if df.empty or df.shape[1] < 2:
        raise ValueError(
            f"{data_path} must contain at least one target column and one feature column"
        )
    df.columns = [str(column).strip() for column in df.columns]
    if pd.Index(df.columns).duplicated().any():
        raise ValueError(f"{data_path} contains duplicate column names")

    if target_column is None:
        target_name = df.columns[0]
    else:
        target_name = str(target_column).strip()
        if target_name not in df.columns:
            raise ValueError(
                f"Target column {target_name!r} was not found in {data_path}"
            )
    feature_columns = [col for col in df.columns if col != target_name]

    data = df[[target_name] + feature_columns].dropna().reset_index(drop=True)
    try:
        data = data.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{data_path} contains non-numeric target or feature values"
        ) from exc
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError(f"{data_path} contains infinite values")
    if len(data) < max(OUTER_FOLDS, INNER_FOLDS) * 10:
        raise ValueError(
            f"{data_path} has too few complete rows for the requested nested CV"
        )
    x = data[feature_columns].copy()
    y = data[target_name].copy()

    return x, y, target_name


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    rpd = float(np.std(y_true, ddof=1) / rmse) if rmse > 0 else np.nan
    return {"R2": r2, "RMSE": rmse, "MAE": mae, "RPD": rpd}


def build_model(params: Dict[str, float], random_state: int) -> XGBRegressor:
    runtime_profile = get_xgb_runtime_profile()
    return XGBRegressor(
        objective="reg:squarederror",
        tree_method=runtime_profile["tree_method"],
        device=runtime_profile["device"],
        random_state=random_state,
        n_jobs=runtime_profile["n_jobs"],
        early_stopping_rounds=50,
        **params,
    )


def build_deployment_model(
    params: Dict[str, float],
    random_state: int,
) -> XGBRegressor:
    runtime_profile = get_xgb_runtime_profile()
    deploy_params = dict(params)

    return XGBRegressor(
        objective="reg:squarederror",
        tree_method=runtime_profile["tree_method"],
        device=runtime_profile["device"],
        random_state=random_state,
        n_jobs=runtime_profile["n_jobs"],
        **deploy_params,
    )


def get_xgb_runtime_profile() -> Dict[str, object]:
    global _XGB_RUNTIME_PROFILE
    if _XGB_RUNTIME_PROFILE is not None:
        return _XGB_RUNTIME_PROFILE

    base_profile = {
        "tree_method": XGB_TREE_METHOD,
        "n_jobs": XGB_N_JOBS,
    }

    if str(XGB_PREFERRED_DEVICE).lower() != "cuda":
        _XGB_RUNTIME_PROFILE = {
            **base_profile,
            "device": "cpu",
            "label": "CPU",
        }
        return _XGB_RUNTIME_PROFILE

    try:
        x_probe = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=float)
        y_probe = np.array([0.0, 1.0, 2.0, 3.0], dtype=float)
        probe_model = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=2,
            max_depth=1,
            tree_method=XGB_TREE_METHOD,
            device="cuda",
            n_jobs=XGB_N_JOBS,
        )
        probe_model.fit(x_probe, y_probe, verbose=False)
        _XGB_RUNTIME_PROFILE = {
            **base_profile,
            "device": "cuda",
            "label": "CUDA",
        }
    except Exception as exc:
        print(f"[XGBoost] CUDA is unavailable; falling back to CPU: {exc}")
        _XGB_RUNTIME_PROFILE = {
            **base_profile,
            "device": "cpu",
            "label": "CPU",
        }

    return _XGB_RUNTIME_PROFILE


def get_tuning_profile(dataset_name: str) -> Dict[str, object]:
    if dataset_name not in TUNING_PROFILES:
        raise KeyError(f"TUNING_PROFILES has no configuration for {dataset_name}")
    return TUNING_PROFILES[dataset_name]


def sample_search_space(
    trial: optuna.Trial,
    search_space: Dict[str, tuple],
) -> Dict[str, float]:
    params: Dict[str, float] = {}
    for name, spec in search_space.items():
        kind = spec[0]
        if kind == "int":
            lo, hi = int(spec[1]), int(spec[2])
            params[name] = trial.suggest_int(name, lo, hi)
        elif kind == "float":
            lo, hi = float(spec[1]), float(spec[2])
            log = len(spec) >= 4 and spec[3] == "log"
            params[name] = trial.suggest_float(name, lo, hi, log=log)
        else:
            raise ValueError(f"Unknown parameter type {kind} for {name}")
    return params


def fit_with_early_stopping(
    model: XGBRegressor,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_valid: pd.DataFrame | None = None,
    y_valid: pd.Series | None = None,
) -> XGBRegressor:
    if x_valid is not None and y_valid is not None:
        model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False)
    else:
        model.fit(x_train, y_train, verbose=False)
    return model


def set_model_predict_device(model: XGBRegressor, device: str = "cpu") -> XGBRegressor:
    try:
        model.set_params(device=device)
    except Exception:
        pass

    try:
        model.get_booster().set_param({"device": device})
    except Exception:
        pass

    return model


def predict_with_model(model: XGBRegressor, x_data) -> np.ndarray:
    set_model_predict_device(model, device="cpu")
    return np.asarray(model.predict(x_data))


def get_dependence_interaction_index(feature: str):
    mode = SHAP_DEP_COLOR_MODE.lower()
    if mode == "self":
        return feature
    if mode == "auto":
        return "auto"
    if mode == "none":
        return None
    return feature


def _set_plain_x_only(ax):
    xfmt = ScalarFormatter(useOffset=False, useMathText=False)
    xfmt.set_scientific(False)
    ax.xaxis.set_major_formatter(xfmt)


def _set_plain_xy(ax):
    xfmt = ScalarFormatter(useOffset=False, useMathText=False)
    yfmt = ScalarFormatter(useOffset=False, useMathText=False)
    xfmt.set_scientific(False)
    yfmt.set_scientific(False)
    ax.xaxis.set_major_formatter(xfmt)
    ax.yaxis.set_major_formatter(yfmt)


def _get_robust_color_limits(values, lower=5, upper=95):
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 1.0

    vmin, vmax = np.percentile(arr, [lower, upper])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin = float(np.nanmin(arr))
        vmax = float(np.nanmax(arr))

    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        return 0.0, 1.0
    return float(vmin), float(vmax)


def _compute_smooth_dependence_line(x, y, smooth_frac=0.25, max_knots=200):
    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 8:
        return None, None

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    uniq_x = np.unique(x)
    if len(uniq_x) < 6:
        return None, None

    n = len(x)
    n_bins = int(np.clip(np.sqrt(n), 25, 80))
    edges = np.linspace(np.min(x), np.max(x), n_bins + 1)

    xb = []
    yb = []
    for i in range(n_bins):
        if i < n_bins - 1:
            m = (x >= edges[i]) & (x < edges[i + 1])
        else:
            m = (x >= edges[i]) & (x <= edges[i + 1])

        if np.sum(m) >= 3:
            xb.append(np.mean(x[m]))
            yb.append(np.mean(y[m]))

    xb = np.asarray(xb)
    yb = np.asarray(yb)

    if len(xb) < 6:
        return None, None

    ord2 = np.argsort(xb)
    xb = xb[ord2]
    yb = yb[ord2]

    _, unique_idx = np.unique(xb, return_index=True)
    xb = xb[unique_idx]
    yb = yb[unique_idx]

    if len(xb) < 6:
        return None, None

    try:
        s_factor = max(
            1e-8, len(xb) * np.var(yb) * float(np.clip(smooth_frac, 0.08, 0.6))
        )
        spline = UnivariateSpline(xb, yb, s=s_factor, k=3)
        x_dense = np.linspace(xb.min(), xb.max(), min(max_knots, 300))
        y_dense = spline(x_dense)

        sigma = max(1.0, len(x_dense) * smooth_frac * 0.03)
        y_dense = gaussian_filter1d(y_dense, sigma=sigma)
        return x_dense, y_dense
    except Exception:
        try:
            x_dense = np.linspace(xb.min(), xb.max(), min(max_knots, 300))
            y_dense = np.interp(x_dense, xb, yb)
            sigma = max(1.0, len(x_dense) * smooth_frac * 0.03)
            y_dense = gaussian_filter1d(y_dense, sigma=sigma)
            return x_dense, y_dense
        except Exception:
            return None, None


def tune_hyperparameters(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int,
    random_state: int,
    n_splits: int,
    search_space: Dict[str, tuple],
) -> optuna.Study:









    def objective(trial: optuna.Trial) -> float:
        params = sample_search_space(trial, search_space)

        fold_rmse = []
        fold_gap = []
        fold_train_r2 = []
        fold_valid_r2 = []
        fold_effective_n_estimators = []

        for tr_idx, va_idx in get_stratified_kfold_indices(
            x_train,
            y_train,
            n_splits=n_splits,
            random_state=random_state,
        ):
            x_tr = x_train.iloc[tr_idx].reset_index(drop=True)
            y_tr = y_train.iloc[tr_idx].reset_index(drop=True)
            x_va = x_train.iloc[va_idx].reset_index(drop=True)
            y_va = y_train.iloc[va_idx].reset_index(drop=True)

            model = build_model(params, random_state=random_state)
            model = fit_with_early_stopping(model, x_tr, y_tr, x_va, y_va)
            best_iteration = getattr(model, "best_iteration", None)
            effective_n_estimators = (
                int(best_iteration) + 1
                if best_iteration is not None
                else int(params["n_estimators"])
            )

            pred_tr = predict_with_model(model, x_tr)
            pred_va = predict_with_model(model, x_va)

            train_r2 = float(r2_score(y_tr, pred_tr))
            valid_r2 = float(r2_score(y_va, pred_va))
            valid_rmse = float(np.sqrt(mean_squared_error(y_va, pred_va)))
            gap = max(0.0, train_r2 - valid_r2)

            fold_rmse.append(valid_rmse)
            fold_gap.append(gap)
            fold_train_r2.append(train_r2)
            fold_valid_r2.append(valid_r2)
            fold_effective_n_estimators.append(effective_n_estimators)

        mean_rmse = float(np.mean(fold_rmse))
        std_rmse = float(np.std(fold_rmse, ddof=1)) if len(fold_rmse) > 1 else 0.0
        mean_gap = float(np.mean(fold_gap))
        mean_train_r2 = float(np.mean(fold_train_r2))
        mean_valid_r2 = float(np.mean(fold_valid_r2))

        objective_score = mean_rmse

        trial.set_user_attr("cv_rmse_mean", mean_rmse)
        trial.set_user_attr("cv_rmse_std", std_rmse)
        trial.set_user_attr("cv_r2_gap_mean", mean_gap)
        trial.set_user_attr("cv_train_r2_mean", mean_train_r2)
        trial.set_user_attr("cv_valid_r2_mean", mean_valid_r2)
        trial.set_user_attr(
            "effective_n_estimators_median",
            int(round(float(np.median(fold_effective_n_estimators)))),
        )
        trial.set_user_attr("objective_score", objective_score)

        return objective_score

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    return study


def generate_oof_predictions(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    best_params: Dict[str, float],
    random_state: int,
    n_splits: int,
) -> np.ndarray:
    oof_pred = np.full(len(y_train), np.nan, dtype=float)

    for tr_idx, va_idx in get_stratified_kfold_indices(
        x_train, y_train, n_splits=n_splits, random_state=random_state
    ):
        x_tr = x_train.iloc[tr_idx].reset_index(drop=True)
        y_tr = y_train.iloc[tr_idx].reset_index(drop=True)
        x_va = x_train.iloc[va_idx].reset_index(drop=True)
        y_va = y_train.iloc[va_idx].reset_index(drop=True)

        model = build_model(best_params, random_state=random_state)
        model = fit_with_early_stopping(model, x_tr, y_tr, x_va, y_va)
        oof_pred[va_idx] = predict_with_model(model, x_va)

    return oof_pred


def save_hexbin_scatter_plot(
    y_true: pd.Series,
    y_pred: np.ndarray,
    dataset_name: str,
    title: str,
    metrics: Dict[str, float],
    output_path: Path,
    hexbin_cmap: LinearSegmentedColormap,
    discrete_bounds: List[int],
    custom_bin_labels: List[str] | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=PARITY_FIGSIZE, dpi=OUTPUT_DPI)

    ax.set_position(
        [
            SCATTER_LEFT,
            SCATTER_BOTTOM,
            SCATTER_RIGHT - SCATTER_LEFT,
            SCATTER_TOP - SCATTER_BOTTOM,
        ]
    )
    ax.set_facecolor("white")

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    y_pred = np.maximum(
        y_pred, 0.0
    )

    lo = PARITY_AXIS_MIN
    hi = float(np.nanmax([np.max(y_true), np.max(y_pred)]))
    hi = max(hi, 1.0)
    hi = np.ceil((hi + 10) / 10) * 10

    hb = ax.hexbin(
        y_true,
        y_pred,
        gridsize=HEXBIN_GRID_SIZE,
        mincnt=1,
        extent=[lo, hi, lo, hi],
        linewidths=0.0,
        edgecolors="none",
        cmap=hexbin_cmap,
    )

    counts = hb.get_array()
    max_count = int(counts.max()) if counts.size else discrete_bounds[-1]
    upper = max(discrete_bounds[-1], max_count) + 1
    bounds = discrete_bounds + [upper]

    discrete_cmap = make_discrete_cmap(hexbin_cmap, n=len(bounds) - 1)
    norm = BoundaryNorm(bounds, discrete_cmap.N, clip=True)
    hb.set_cmap(discrete_cmap)
    hb.set_norm(norm)

    cax = inset_axes(
        ax,
        width=SCATTER_CBAR_WIDTH,
        height=SCATTER_CBAR_HEIGHT,
        loc=SCATTER_CBAR_LOC,
        borderpad=SCATTER_CBAR_BORDERPAD,
    )
    cax.set_facecolor((1.0, 1.0, 1.0, 0.78))
    tick_labels = []
    for i in range(len(bounds) - 1):
        a = bounds[i]
        b = bounds[i + 1]
        if custom_bin_labels is not None:
            tick_labels.append(custom_bin_labels[i])
        elif i < len(bounds) - 2:
            tick_labels.append(f"{a}-{b-1}")
        else:
            tick_labels.append(f">={a}")
    cax.set_xlim(0.0, 1.0)
    cax.set_ylim(0.0, len(tick_labels) + 0.65)
    cax.axis("off")
    cax.text(
        0.50,
        len(tick_labels) + 0.28,
        PARITY_CBAR_LABEL,
        ha="center",
        va="center",
        fontsize=SCATTER_CBAR_TITLE_SIZE,
        fontweight="bold",
    )
    for idx, label in enumerate(tick_labels):
        rect = Rectangle(
            (SCATTER_CBAR_BAR_LEFT, idx),
            SCATTER_CBAR_BAR_WIDTH,
            1.0,
            facecolor=discrete_cmap.colors[idx],
            edgecolor="none",
        )
        cax.add_patch(rect)
        cax.text(
            SCATTER_CBAR_TEXT_X,
            idx + 0.5,
            label,
            ha="left",
            va="center",
            fontsize=SCATTER_CBAR_TICK_SIZE,
            fontweight="bold",
        )
    cax.plot(
        [
            SCATTER_CBAR_BAR_LEFT,
            SCATTER_CBAR_BAR_LEFT + SCATTER_CBAR_BAR_WIDTH,
            SCATTER_CBAR_BAR_LEFT + SCATTER_CBAR_BAR_WIDTH,
            SCATTER_CBAR_BAR_LEFT,
            SCATTER_CBAR_BAR_LEFT,
        ],
        [0.0, 0.0, len(tick_labels), len(tick_labels), 0.0],
        color=SCATTER_CBAR_BORDER_COLOR,
        linewidth=SCATTER_CBAR_BORDER_WIDTH,
        solid_capstyle="butt",
        solid_joinstyle="miter",
        antialiased=False,
    )

    ax.plot(
        [lo, hi], [lo, hi], linestyle="--", color="#C62828", linewidth=1.8, zorder=4
    )

    if len(y_true) >= 2:
        k, b = np.polyfit(y_true, y_pred, 1)
        xx = np.linspace(max(0.0, np.min(y_true)), np.max(y_true), 500)
        yy = k * xx + b
        ax.plot(xx, yy, color="black", linewidth=1.8, alpha=0.9, zorder=5)

    metric_text = "\n".join(
        [
            f"R² = {metrics['R2']:.3f}",
            f"RMSE = {metrics['RMSE']:.3f}",
            f"MAE = {metrics['MAE']:.3f}",
        ]
    )
    ax.text(
        0.03,
        0.97,
        metric_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=SCATTER_METRIC_SIZE,
        bbox=dict(facecolor="white", alpha=0.80, edgecolor="gray"),
    )

    ax.set_xlabel(PARITY_XLABEL, fontweight="bold", fontsize=SCATTER_AXIS_LABEL_SIZE)
    ax.set_ylabel(PARITY_YLABEL, fontweight="bold", fontsize=SCATTER_AXIS_LABEL_SIZE)
    ax.set_title("")

    _buf = 0.045 * (
        hi - lo
    )
    ax.set_xlim(lo - _buf, hi + _buf)
    ax.set_ylim(lo - _buf, hi + _buf)

    ax.set_aspect("equal", adjustable="datalim")
    _set_plain_xy(ax)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.tick_params(axis="both", labelsize=SCATTER_TICK_SIZE)

    for tk in ax.get_xticklabels() + ax.get_yticklabels():
        tk.set_fontweight("bold")
    ax.grid(True, linestyle="--", alpha=0.30)

    fig.savefig(output_path, dpi=PARITY_DPI, facecolor="white")
    plt.close(fig)


def save_shap_beeswarm_grouped(
    shap_exp: shap.Explanation,
    dataset_name: str,
    output_path: Path,
    shap_cmap: LinearSegmentedColormap,
    max_display: int = 10,
    group_remaining_features: bool = True,
    bar_cmap: LinearSegmentedColormap | None = None,
    point_size: float = SHAP_POINT_SIZE,
    point_alpha: float = 0.78,
    row_jitter: float = 0.18,
) -> pd.DataFrame:
    importance = (
        pd.DataFrame(
            {
                "feature": shap_exp.feature_names,
                "mean_abs_shap": np.abs(shap_exp.values).mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    fig, ax = plt.subplots(figsize=SHAP_FIGSIZE, dpi=OUTPUT_DPI)
    ax.set_position(
        [
            SHAP_LEFT,
            SHAP_BOTTOM,
            SHAP_RIGHT - SHAP_LEFT,
            SHAP_TOP - SHAP_BOTTOM,
        ]
    )

    shap.plots.beeswarm(
        shap_exp,
        max_display=max_display,
        group_remaining_features=group_remaining_features,
        color=shap_cmap,
        color_bar=False,
        s=point_size,
        alpha=point_alpha,
        ax=ax,
        plot_size=None,
        show=False,
    )

    fig = plt.gcf()
    axes_list = fig.get_axes()
    ax = axes_list[0]

    ax.set_position(
        [
            SHAP_LEFT,
            SHAP_BOTTOM,
            SHAP_RIGHT - SHAP_LEFT,
            SHAP_TOP - SHAP_BOTTOM,
        ]
    )

    ytick_positions = list(ax.get_yticks())
    ytick_labels = [tick.get_text() for tick in ax.get_yticklabels()]
    display_labels = []
    for label in ytick_labels:
        clean = label.strip()
        if "other" in clean.lower():
            display_labels.append(SHAP_OTHER_LABEL)
        else:
            display_labels.append(clean)

    other_importance = 0.0
    if group_remaining_features and len(importance) > max_display:
        other_importance = float(
            importance.iloc[max_display - 1 :]["mean_abs_shap"].sum()
        )

    n_displayed = len(ytick_positions)
    n_top_shown = max_display - (1 if group_remaining_features else 0)
    top_imp = importance.head(n_top_shown)
    ordered_values_top_to_bottom = top_imp["mean_abs_shap"].astype(float).tolist()
    if group_remaining_features:
        if len(importance) > n_top_shown:
            top_feature_names = top_imp["feature"].tolist()
            feature_names_list = list(shap_exp.feature_names)
            top_indices = [
                feature_names_list.index(f)
                for f in top_feature_names
                if f in feature_names_list
            ]
            mask = np.ones(shap_exp.values.shape[1], dtype=bool)
            mask[top_indices] = False
            others_per_sample = shap_exp.values[:, mask].sum(axis=1)
            other_bar_value = float(np.abs(others_per_sample).mean())
        else:
            other_bar_value = 0.0
        ordered_values_top_to_bottom.append(other_bar_value)

    y_top_to_bottom = sorted(ytick_positions, reverse=True)
    n_pair = min(len(y_top_to_bottom), len(ordered_values_top_to_bottom))
    bar_y_positions = y_top_to_bottom[:n_pair]
    bar_values = ordered_values_top_to_bottom[:n_pair]

    ax_top = ax.twiny()
    ax_top.set_zorder(0)
    ax.set_zorder(2)
    ax.patch.set_alpha(0.0)
    ax_top.patch.set_alpha(0.0)
    ax_top.set_ylim(ax.get_ylim())
    ax_top.set_yticks([])

    if bar_cmap is None:
        bar_color = "#C9D4E3"
    else:
        bar_color = bar_cmap(SHAP_BAR_COLOR_LEVEL)

    max_bar = max(bar_values) if bar_values else 1.0
    ax_xlim = ax.get_xlim()
    ax_x_range = ax_xlim[1] - ax_xlim[0]
    target_max_visual_fraction = 0.85
    if max_bar > 0:
        scale_factor = target_max_visual_fraction * ax_x_range / max_bar
    else:
        scale_factor = 0.0
    bar_widths_scaled = [v * scale_factor for v in bar_values]

    ax.barh(
        bar_y_positions,
        bar_widths_scaled,
        left=ax_xlim[0],
        height=0.72,
        color=bar_color,
        alpha=SHAP_BAR_ALPHA,
        edgecolor="none",
        zorder=0,
    )

    ax_top.set_xticks([])
    ax_top.set_xlim(0.0, 1.0)

    for y_pos, value in zip(bar_y_positions, bar_values):
        ax.text(
            1.015,
            y_pos,
            f"{value:.3f}",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=10,
            color="#222222",
            clip_on=False,
        )
    ax_top.set_xticks([])
    ax_top.set_xlabel("")
    ax_top.tick_params(
        axis="x",
        which="both",
        top=False,
        bottom=False,
        labeltop=False,
        labelbottom=False,
        length=0,
    )
    for spine in ax_top.spines.values():
        spine.set_visible(False)

    ax.set_yticks(ytick_positions)
    ax.set_yticklabels(display_labels, fontsize=SHAP_YTICK_SIZE, fontweight="bold")
    ax.set_xlabel(SHAP_XLABEL, fontsize=SHAP_XLABEL_SIZE, fontweight="bold")
    ax.set_ylabel("")
    _set_plain_x_only(ax)
    ax.tick_params(axis="x", labelsize=SHAP_XTICK_SIZE)

    ax.tick_params(axis="y", pad=4, length=0)

    for tk in ax.get_xticklabels():
        tk.set_fontweight("bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.22)
    ax.grid(False, axis="y")
    ax.axvline(0, color="gray", linewidth=1.1, alpha=0.85)
    reserve_right_inner_blank(ax)
    for side in ["left", "right", "top", "bottom"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.0)
        ax.spines[side].set_color("#333333")

    main_pos = ax.get_position()
    text_width = main_pos.width * SHAP_CBAR_TEXT_WIDTH_RATIO
    gap_width = main_pos.width * SHAP_CBAR_GAP_RATIO
    bar_width = main_pos.width * SHAP_CBAR_BAR_WIDTH_RATIO
    group_width = text_width + gap_width + bar_width
    group_left = main_pos.x0 + (main_pos.width - group_width) / 2.0
    text_right_x = group_left + text_width
    bar_left = text_right_x + gap_width
    cax = fig.add_axes([bar_left, SHAP_CBAR_BOTTOM, bar_width, SHAP_CBAR_HEIGHT])
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap=shap_cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=SHAP_CBAR_TICK_SIZE, length=0, pad=0)
    fig.text(
        text_right_x,
        SHAP_CBAR_BOTTOM + SHAP_CBAR_HEIGHT / 2.0,
        SHAP_CBAR_LABEL,
        ha="right",
        va="center",
        fontsize=SHAP_CBAR_LABEL_SIZE,
        fontweight="bold",
    )
    fig.text(
        bar_left,
        SHAP_CBAR_BOTTOM - SHAP_CBAR_LOWHIGH_PAD,
        "Low",
        ha="left",
        va="top",
        fontsize=SHAP_CBAR_TICK_SIZE,
        fontweight="bold",
    )
    fig.text(
        bar_left + bar_width,
        SHAP_CBAR_BOTTOM - SHAP_CBAR_LOWHIGH_PAD,
        "High",
        ha="right",
        va="top",
        fontsize=SHAP_CBAR_TICK_SIZE,
        fontweight="bold",
    )

    fig.savefig(output_path, dpi=OUTPUT_DPI, facecolor="white")
    plt.close(fig)

    return importance


def save_dependence_outputs(
    shap_exp: shap.Explanation,
    dataset_name: str,
    x_data: pd.DataFrame,
    output_dir: Path,
    dep_cmap: LinearSegmentedColormap,
    line_color: str,
    max_plots: int = 8,
):
    importance = pd.DataFrame(
        {
            "feature": shap_exp.feature_names,
            "mean_abs_shap": np.abs(shap_exp.values).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)

    top_features = importance["feature"].head(max_plots).tolist()

    for feature in top_features:
        if feature not in x_data.columns:
            continue

        j = list(x_data.columns).index(feature)
        x = x_data.iloc[:, j].values
        y = shap_exp.values[:, j]
        color_feature_name = feature

        mode = SHAP_DEP_COLOR_MODE.lower()
        if mode == "none":
            color_values = None
            vmin, vmax = None, None
        elif mode == "auto":

            try:
                interaction_idx = shap.utils.approximate_interactions(
                    j, shap_exp.values, x_data.values
                )

                pick = int(interaction_idx[1]) if len(interaction_idx) >= 2 else j
                color_feature_name = x_data.columns[pick]
                color_values = x_data.iloc[:, pick].values
            except Exception:
                color_values = x
                color_feature_name = feature
            vmin, vmax = _get_robust_color_limits(
                color_values,
                lower=COLOR_CLIP_PERCENTILES[0],
                upper=COLOR_CLIP_PERCENTILES[1],
            )
            color_values = np.clip(color_values, vmin, vmax)
        else:
            color_values = x
            vmin, vmax = _get_robust_color_limits(
                color_values,
                lower=COLOR_CLIP_PERCENTILES[0],
                upper=COLOR_CLIP_PERCENTILES[1],
            )
            color_values = np.clip(color_values, vmin, vmax)

        fig, ax = plt.subplots(figsize=DEPENDENCE_FIGSIZE, dpi=OUTPUT_DPI)
        ax.set_position(
            [
                COMMON_FRAME_LEFT,
                DEPENDENCE_BOTTOM,
                COMMON_FRAME_RIGHT - COMMON_FRAME_LEFT,
                COMMON_FRAME_TOP - DEPENDENCE_BOTTOM,
            ]
        )

        if DEPENDENCE_ZERO_LINE:
            ax.axhline(
                0, color="#666666", linewidth=1.0, linestyle="--", alpha=0.55, zorder=1
            )

        sc = ax.scatter(
            x,
            y,
            s=DEPENDENCE_POINT_SIZE,
            c=color_values,
            cmap=dep_cmap if color_values is not None else None,
            alpha=DEPENDENCE_POINT_ALPHA,
            edgecolors="white",
            linewidths=DEPENDENCE_POINT_EDGE_WIDTH,
            vmin=vmin,
            vmax=vmax,
            zorder=2,
        )

        if DEPENDENCE_RUG_ON_TOP:
            y_min_data, y_max_data = float(np.nanmin(y)), float(np.nanmax(y))
            y_span = max(1e-9, y_max_data - y_min_data)
            rug_y = y_max_data + 0.05 * y_span
            ax.scatter(
                x,
                np.full_like(x, rug_y, dtype=float),
                s=4.0,
                c="#888888",
                alpha=0.45,
                marker="|",
                linewidths=0.7,
                zorder=1,
                clip_on=False,
            )

        if color_values is not None:
            main_pos = ax.get_position()
            text_width = main_pos.width * DEPENDENCE_CBAR_TEXT_WIDTH_RATIO
            gap_width = main_pos.width * DEPENDENCE_CBAR_GAP_RATIO
            bar_width = main_pos.width * DEPENDENCE_CBAR_BAR_WIDTH_RATIO
            group_width = text_width + gap_width + bar_width
            group_left = main_pos.x0 + (main_pos.width - group_width) / 2.0
            text_right_x = group_left + text_width
            bar_left = text_right_x + gap_width
            cax = fig.add_axes(
                [bar_left, DEPENDENCE_CBAR_BOTTOM, bar_width, DEPENDENCE_CBAR_HEIGHT]
            )
            cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
            ticks = np.linspace(vmin, vmax, 5)
            cb.set_ticks([])
            cb.outline.set_visible(False)
            cb.ax.tick_params(labelsize=DEPENDENCE_CBAR_TICK_SIZE, length=0, pad=0)

            cbar_label_text = (
                color_feature_name
                if SHAP_DEP_COLOR_MODE.lower() == "auto"
                else DEPENDENCE_CBAR_LABEL
            )
            fig.text(
                text_right_x,
                DEPENDENCE_CBAR_BOTTOM + DEPENDENCE_CBAR_HEIGHT / 2.0,
                cbar_label_text,
                ha="right",
                va="center",
                fontsize=DEPENDENCE_CBAR_LABEL_SIZE,
                fontweight="bold",
            )
            fig.text(
                bar_left,
                DEPENDENCE_CBAR_BOTTOM - DEPENDENCE_CBAR_LOWHIGH_PAD,
                "Low",
                ha="left",
                va="top",
                fontsize=DEPENDENCE_CBAR_TICK_SIZE,
                fontweight="bold",
            )
            fig.text(
                bar_left + bar_width,
                DEPENDENCE_CBAR_BOTTOM - DEPENDENCE_CBAR_LOWHIGH_PAD,
                "High",
                ha="right",
                va="top",
                fontsize=DEPENDENCE_CBAR_TICK_SIZE,
                fontweight="bold",
            )

        if ADD_SMOOTH_LINE:
            xs, ys = _compute_smooth_dependence_line(x, y, smooth_frac=SMOOTH_FRAC)
            if xs is not None and ys is not None:

                ax.plot(
                    xs,
                    ys,
                    color=line_color,
                    lw=DEPENDENCE_LINE_WIDTH,
                    alpha=DEPENDENCE_LINE_ALPHA,
                    zorder=5,
                    solid_capstyle="round",
                )

        ax.set_xlabel(feature, fontweight="bold", fontsize=DEPENDENCE_AXIS_LABEL_SIZE)
        ax.set_ylabel(
            f"SHAP value for {feature}",
            fontweight="bold",
            fontsize=DEPENDENCE_AXIS_LABEL_SIZE,
        )
        _set_plain_xy(ax)
        reserve_right_inner_blank(ax)
        ax.tick_params(
            axis="both", labelsize=DEPENDENCE_TICK_SIZE, width=1.1, length=4.5
        )

        for tk in ax.get_xticklabels() + ax.get_yticklabels():
            tk.set_fontweight("bold")
        ax.grid(True, linestyle="--", alpha=0.30, linewidth=0.7)
        for side in ["left", "right", "top", "bottom"]:
            ax.spines[side].set_visible(True)
            ax.spines[side].set_linewidth(1.1)
            ax.spines[side].set_color("#333333")

        fig.savefig(
            output_dir / f"shap_dependence_{slugify_name(feature)}.png",
            dpi=OUTPUT_DPI,
            facecolor="white",
        )
        plt.close(fig)

    return importance


def summarize_metric_list(metric_rows: List[Dict[str, float]]) -> Dict[str, float]:
    summary = {}
    for metric_name in ["R2", "RMSE", "MAE", "RPD"]:
        values = [row[metric_name] for row in metric_rows]
        summary[f"{metric_name}_mean"] = float(np.mean(values))
        summary[f"{metric_name}_std"] = (
            float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        )
    return summary


def make_overfitting_diagnostics(outer_df: pd.DataFrame) -> Dict[str, object]:











    train_test_gap = outer_df["train_test_r2_gap"].astype(float)
    oof_test_gap = outer_df["train_oof_R2"].astype(float) - outer_df["test_R2"].astype(
        float
    )
    test_r2 = outer_df["test_R2"].astype(float)

    gap_mean = float(train_test_gap.mean())
    gap_std = float(train_test_gap.std(ddof=1)) if len(train_test_gap) > 1 else 0.0
    oof_gap_mean = float(oof_test_gap.mean())
    oof_gap_std = float(oof_test_gap.std(ddof=1)) if len(oof_test_gap) > 1 else 0.0
    test_r2_mean = float(test_r2.mean())
    test_r2_std = float(test_r2.std(ddof=1)) if len(test_r2) > 1 else 0.0

    return {
        "train_test_r2_gap_mean": gap_mean,
        "train_test_r2_gap_std": gap_std,
        "train_oof_test_r2_gap_mean": oof_gap_mean,
        "train_oof_test_r2_gap_std": oof_gap_std,
        "test_r2_mean": test_r2_mean,
        "test_r2_std": test_r2_std,
    }


def save_metrics_report(
    target_name: str,
    deployment_best_params: Dict[str, float],
    final_tuning_summary: Dict[str, float],
    aggregate_test_summary: Dict[str, float],
    aggregate_train_summary: Dict[str, float],
    aggregate_train_oof_summary: Dict[str, float],
    pooled_outer_oof_metrics: Dict[str, float],
    all_fold_metrics: pd.DataFrame,
    output_dir: Path,
    tuning_profile: Dict[str, int],
) -> None:
    target_slug = slugify_name(target_name)

    report = {
        "target": target_name,
        "random_state": RANDOM_STATE,
        "aggregate_outer_fold_test_metrics_mean_std": aggregate_test_summary,
        "aggregate_outer_fold_train_in_sample_metrics_mean_std": aggregate_train_summary,
        "aggregate_outer_fold_train_inner_oof_metrics_mean_std": aggregate_train_oof_summary,
        "pooled_outer_oof_metrics": pooled_outer_oof_metrics,
        "final_deployment_params_full_data_inner_cv": deployment_best_params,
        "final_full_data_inner_cv_summary": final_tuning_summary,
        "n_outer_folds": int(all_fold_metrics.shape[0]),
        "accuracy_reporting_note": (
            "Generalization performance is estimated exclusively from the nested "
            "outer-fold predictions. The full-data deployment model is used for "
            "prediction and SHAP interpretation and has no claimed independent "
            "test accuracy."
        ),
        "validation_protocol": {
            "outer_validation": (
                f"Nested stratified {OUTER_FOLDS}-fold cross-validation on binned target"
            ),
            "hyperparameter_tuning": (
                f"Optuna TPE ({tuning_profile['n_trials']} trials per outer fold) "
                "minimizing mean inner-CV validation RMSE"
            ),
            "inner_cv_for_tuning": (
                f"Stratified {tuning_profile['inner_folds']}-fold CV on binned target"
            ),
            "early_stopping": (
                "50 rounds within each inner-CV fold; the median effective "
                "boosting rounds of the selected trial is used for refitting"
            ),
            "reported_final_accuracy": (
                "Mean ± SD across outer folds together with pooled outer out-of-fold metrics"
            ),
            "training_scatter": (
                "In-sample predictions from the final model fitted on the full dataset"
            ),
            "test_scatter": (
                "Pooled outer out-of-fold predictions; every sample is predicted once"
            ),
            "shap_analysis": f"TreeExplainer on deployment model (fit on full dataset); grouped other features = {GROUP_REMAINING_FEATURES}",
            "representative_model_selection": "None",
            "test_leakage": (
                "Outer test folds are used only once for unbiased performance estimation"
            ),
            "final_model_selection": (
                "A separate Optuna inner-CV search on the full dataset, followed by "
                "full-data refit using the selected trial's median effective "
                "boosting rounds across inner folds"
            ),
        },
    }

    with open(output_dir / f"{target_slug}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    pd.DataFrame(
        [
            {"dataset": "Outer_Fold_Train_InSample_MeanSD", **aggregate_train_summary},
            {
                "dataset": "Outer_Fold_Train_InnerOOF_MeanSD",
                **aggregate_train_oof_summary,
            },
            {"dataset": "Outer_Fold_Test_MeanSD", **aggregate_test_summary},
            {
                "dataset": "Pooled_Outer_OOF",
                **{
                    f"{metric_name}_mean": metric_value
                    for metric_name, metric_value in pooled_outer_oof_metrics.items()
                },
            },
        ]
    ).to_csv(output_dir / f"{target_slug}_metrics_table.csv", index=False)

    all_fold_metrics.to_csv(
        output_dir / f"{target_slug}_outer_fold_metrics.csv", index=False
    )


def run_one_dataset(
    dataset_name: str, data_path: Path, style_cfg: Dict[str, object]
) -> None:
    if not data_path.exists():
        print(f"[Skipped] {dataset_name} file does not exist: {data_path}")
        return

    output_dir = OUTPUT_ROOT / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    target_slug = None

    hexbin_cmap = make_cmap(style_cfg["hexbin_colors"], f"{dataset_name}_hexbin")

    shap_cmap = make_two_tone_cmap(style_cfg["shap_colors"], f"{dataset_name}_shap")
    dep_cmap = make_cmap(style_cfg["dep_colors"], f"{dataset_name}_dep")
    line_color = style_cfg["line_color"]

    x, y, target_name = load_dataset(data_path, target_column=TARGET_COLUMN)
    target_slug = slugify_name(target_name)
    tuning_profile = get_tuning_profile(dataset_name)
    runtime_profile = get_xgb_runtime_profile()
    dataset_random_state = DATASET_RANDOM_STATES.get(dataset_name, RANDOM_STATE)

    print("\n" + "=" * 70)
    print(f"[{dataset_name}] Dataset: {len(y)} samples, {x.shape[1]} features")
    print(
        f"[{dataset_name}] Target [{target_name}]: mean={y.mean():.4f}, "
        f"standard deviation={y.std():.4f}, skewness={y.skew():.4f}"
    )
    print(
        f"[{dataset_name}] XGBoost backend: "
        f"{runtime_profile['label']} "
        f"(device={runtime_profile['device']}, tree_method={runtime_profile['tree_method']})"
    )
    print(
        f"[{dataset_name}] Tuning profile: "
        f"n_trials={tuning_profile['n_trials']}, "
        f"inner_folds={tuning_profile['inner_folds']}"
    )
    print(
        f"[{dataset_name}] Nested cross-validation: "
        f"outer={OUTER_FOLDS} folds, inner={tuning_profile['inner_folds']} folds, "
        f"seed={dataset_random_state}"
    )
    print(f"[{dataset_name}] Output directory: {output_dir}")
    print("=" * 70)

    outcomes: List[ValidationOutcome] = []
    outer_rows: List[Dict[str, float]] = []
    outer_param_rows: List[Dict[str, float]] = []
    pooled_train_rows: List[pd.DataFrame] = []
    pooled_test_rows: List[pd.DataFrame] = []
    optuna_trials_dir = output_dir / "optuna_trials"
    optuna_trials_dir.mkdir(parents=True, exist_ok=True)

    outer_splits = get_stratified_kfold_indices(
        x,
        y,
        n_splits=OUTER_FOLDS,
        random_state=dataset_random_state,
    )

    for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(
        outer_splits,
        start=1,
    ):
        split_seed = dataset_random_state + fold_idx - 1
        split_data = SplitData(
            x_train=x.iloc[outer_train_idx].reset_index(drop=True),
            x_test=x.iloc[outer_test_idx].reset_index(drop=True),
            y_train=y.iloc[outer_train_idx].reset_index(drop=True),
            y_test=y.iloc[outer_test_idx].reset_index(drop=True),
        )

        print(
            f"\n[{dataset_name}] Outer fold {fold_idx}/{OUTER_FOLDS} "
            f"| inner seed={split_seed} | starting optimization..."
        )

        study = tune_hyperparameters(
            split_data.x_train,
            split_data.y_train,
            n_trials=tuning_profile["n_trials"],
            random_state=split_seed,
            n_splits=tuning_profile["inner_folds"],
            search_space=tuning_profile["search_space"],
        )

        best_params = study.best_trial.params
        study.trials_dataframe().to_csv(
            optuna_trials_dir
            / f"{target_slug}_outer_fold_{fold_idx}_optuna_trials.csv",
            index=False,
        )

        train_oof_pred = generate_oof_predictions(
            split_data.x_train,
            split_data.y_train,
            best_params,
            random_state=split_seed,
            n_splits=tuning_profile["inner_folds"],
        )

        final_params = dict(best_params)
        final_params["n_estimators"] = int(
            study.best_trial.user_attrs["effective_n_estimators_median"]
        )

        final_model = build_deployment_model(
            final_params,
            random_state=split_seed,
        )
        final_model.fit(split_data.x_train, split_data.y_train, verbose=False)
        final_model = set_model_predict_device(final_model, device="cpu")

        train_in_sample_pred = predict_with_model(final_model, split_data.x_train)
        test_pred = predict_with_model(final_model, split_data.x_test)

        train_in_sample_metrics = compute_metrics(
            split_data.y_train, train_in_sample_pred
        )
        train_oof_metrics = compute_metrics(split_data.y_train, train_oof_pred)
        test_metrics = compute_metrics(split_data.y_test, test_pred)
        r2_gap = train_in_sample_metrics["R2"] - test_metrics["R2"]

        outcome = ValidationOutcome(
            best_params=best_params,
            final_params=final_params,
            train_in_sample_pred=train_in_sample_pred,
            train_oof_pred=train_oof_pred,
            test_pred=test_pred,
            train_in_sample_metrics=train_in_sample_metrics,
            train_oof_metrics=train_oof_metrics,
            test_metrics=test_metrics,
            inner_cv_rmse_mean=float(study.best_trial.user_attrs.get("cv_rmse_mean")),
            inner_cv_rmse_std=float(study.best_trial.user_attrs.get("cv_rmse_std")),
            inner_cv_gap_mean=float(study.best_trial.user_attrs.get("cv_r2_gap_mean")),
            split_seed=split_seed,
        )
        outcomes.append(outcome)

        outer_rows.append(
            {
                "outer_fold": fold_idx,
                "split_seed": split_seed,
                "n_train": len(split_data.y_train),
                "n_test": len(split_data.y_test),
                "train_R2": train_in_sample_metrics["R2"],
                "train_RMSE": train_in_sample_metrics["RMSE"],
                "train_MAE": train_in_sample_metrics["MAE"],
                "train_RPD": train_in_sample_metrics["RPD"],
                "train_oof_R2": train_oof_metrics["R2"],
                "train_oof_RMSE": train_oof_metrics["RMSE"],
                "test_R2": test_metrics["R2"],
                "test_RMSE": test_metrics["RMSE"],
                "test_MAE": test_metrics["MAE"],
                "test_RPD": test_metrics["RPD"],
                "train_test_r2_gap": r2_gap,
                "inner_cv_rmse_mean": outcome.inner_cv_rmse_mean,
                "inner_cv_rmse_std": outcome.inner_cv_rmse_std,
                "inner_cv_r2_gap_mean": outcome.inner_cv_gap_mean,
            }
        )
        outer_param_rows.append(
            {
                "outer_fold": fold_idx,
                "split_seed": split_seed,
                **best_params,
                "final_n_estimators": final_params["n_estimators"],
            }
        )

        pooled_train_rows.append(
            pd.DataFrame(
                {
                    "outer_fold": fold_idx,
                    "split_seed": split_seed,
                    "Observed": split_data.y_train,
                    "Predicted_Train": train_in_sample_pred,
                    "Predicted_OOF": train_oof_pred,
                }
            )
        )
        pooled_test_rows.append(
            pd.DataFrame(
                {
                    "row_index": outer_test_idx,
                    "outer_fold": fold_idx,
                    "split_seed": split_seed,
                    "Observed": split_data.y_test,
                    "Predicted_Test": test_pred,
                }
            )
        )

        print(
            f"[{dataset_name}] train_R2={train_in_sample_metrics['R2']:.4f} "
            f"(oof={train_oof_metrics['R2']:.4f}), "
            f"test_R2={test_metrics['R2']:.4f}, "
            f"gap={r2_gap:+.4f}, "
            f"final_n_estimators={final_params['n_estimators']}, "
            f"max_depth={best_params['max_depth']}, "
            f"lr={best_params['learning_rate']:.5f}"
        )

    outer_df = pd.DataFrame(outer_rows)



    print(
        f"\n[{dataset_name}] Outer evaluation complete | "
        "starting final full-data inner-CV optimization..."
    )
    final_study = tune_hyperparameters(
        x,
        y,
        n_trials=tuning_profile["n_trials"],
        random_state=dataset_random_state,
        n_splits=tuning_profile["inner_folds"],
        search_space=tuning_profile["search_space"],
    )
    final_trials_path = optuna_trials_dir / f"{target_slug}_full_data_optuna_trials.csv"
    final_study.trials_dataframe().to_csv(final_trials_path, index=False)

    deployment_best_params = dict(final_study.best_trial.params)
    final_tuning_summary = {
        "objective_score": float(final_study.best_value),
        "cv_rmse_mean": float(final_study.best_trial.user_attrs["cv_rmse_mean"]),
        "cv_rmse_std": float(final_study.best_trial.user_attrs["cv_rmse_std"]),
        "cv_r2_gap_mean": float(final_study.best_trial.user_attrs["cv_r2_gap_mean"]),
        "cv_train_r2_mean": float(
            final_study.best_trial.user_attrs["cv_train_r2_mean"]
        ),
        "cv_valid_r2_mean": float(
            final_study.best_trial.user_attrs["cv_valid_r2_mean"]
        ),
        "effective_n_estimators_median": int(
            final_study.best_trial.user_attrs["effective_n_estimators_median"]
        ),
        "n_trials": int(tuning_profile["n_trials"]),
    }



    deployment_best_params["n_estimators"] = int(
        final_study.best_trial.user_attrs["effective_n_estimators_median"]
    )

    deployment_model = build_deployment_model(
        deployment_best_params,
        random_state=dataset_random_state,
    )
    deployment_model.fit(x, y, verbose=False)
    deployment_model = set_model_predict_device(deployment_model, device="cpu")
    model_output_path = output_dir / f"{target_slug}_deployment_model.joblib"
    joblib.dump(deployment_model, model_output_path)
    feature_order_path = output_dir / f"{target_slug}_feature_order.json"
    with open(feature_order_path, "w", encoding="utf-8") as f:
        json.dump({"feature_columns": list(x.columns)}, f, indent=2, ensure_ascii=False)
    best_params_csv_path = output_dir / f"{target_slug}_best_hyperparameters.csv"
    best_params_json_path = output_dir / f"{target_slug}_best_hyperparameters.json"
    all_fold_params_csv_path = (
        output_dir / f"{target_slug}_outer_fold_best_hyperparameters.csv"
    )
    deployment_param_row = {
        "dataset_name": dataset_name,
        "target": target_name,
        "param_source": "full_dataset_inner_cv",
        "final_model_seed": dataset_random_state,
        **deployment_best_params,
    }
    pd.DataFrame([deployment_param_row]).to_csv(best_params_csv_path, index=False)
    with open(best_params_json_path, "w", encoding="utf-8") as f:
        json.dump(deployment_param_row, f, indent=2, ensure_ascii=False)
    pd.DataFrame(outer_param_rows).to_csv(all_fold_params_csv_path, index=False)


    outer_fold_train_predictions_df = pd.concat(
        pooled_train_rows,
        ignore_index=True,
    )



    pooled_test_df = (
        pd.concat(pooled_test_rows, ignore_index=True)
        .sort_values("row_index")
        .reset_index(drop=True)
    )
    expected_indices = set(range(len(y)))
    observed_indices = set(pooled_test_df["row_index"].astype(int))
    if (
        len(pooled_test_df) != len(y)
        or pooled_test_df["row_index"].duplicated().any()
        or observed_indices != expected_indices
    ):
        raise RuntimeError(
            "Outer-fold prediction integrity check failed: every sample must "
            "have exactly one outer out-of-fold prediction."
        )

    final_train_pred = predict_with_model(deployment_model, x)
    pooled_train_df = pd.DataFrame(
        {
            "row_index": np.arange(len(y)),
            "Observed": y.to_numpy(),
            "Predicted_Train": final_train_pred,
        }
    )

    pooled_train_metrics = compute_metrics(
        pooled_train_df["Observed"], pooled_train_df["Predicted_Train"]
    )
    pooled_test_metrics = compute_metrics(
        pooled_test_df["Observed"], pooled_test_df["Predicted_Test"]
    )
    figures_dir = output_dir / FIGURES_DIRNAME
    figures_dir.mkdir(exist_ok=True)

    hex_cfg = HEXBIN_COLORBAR_CONFIG[dataset_name]
    train_bounds = hex_cfg["train_bounds"]
    train_labels = hex_cfg["train_labels"]
    test_bounds = hex_cfg["test_bounds"]
    test_labels = hex_cfg["test_labels"]

    save_hexbin_scatter_plot(
        pooled_train_df["Observed"],
        pooled_train_df["Predicted_Train"],
        dataset_name=dataset_name,
        title=f"{dataset_name} Training Scatter (In-sample Predictions)",
        metrics=pooled_train_metrics,
        output_path=figures_dir / f"{target_slug}_train_hexbin.png",
        hexbin_cmap=hexbin_cmap,
        discrete_bounds=train_bounds,
        custom_bin_labels=train_labels,
    )

    save_hexbin_scatter_plot(
        pooled_test_df["Observed"],
        pooled_test_df["Predicted_Test"],
        dataset_name=dataset_name,
        title=f"{dataset_name} Nested-CV Outer OOF Predictions",
        metrics=pooled_test_metrics,
        output_path=figures_dir / f"{target_slug}_test_hexbin.png",
        hexbin_cmap=hexbin_cmap,
        discrete_bounds=test_bounds,
        custom_bin_labels=test_labels,
    )

    explainer = shap.TreeExplainer(deployment_model)
    shap_exp = explainer(x, check_additivity=False)

    shap_importance = save_shap_beeswarm_grouped(
        shap_exp=shap_exp,
        dataset_name=dataset_name,
        output_path=figures_dir / f"{target_slug}_shap_beeswarm_top15_other.png",
        shap_cmap=shap_cmap,
        max_display=SHAP_MAX_DISPLAY,
        group_remaining_features=GROUP_REMAINING_FEATURES,
        bar_cmap=hexbin_cmap,
        point_size=SHAP_POINT_SIZE,
        point_alpha=0.78,
        row_jitter=0.18,
    )
    shap_importance.to_csv(
        output_dir / f"{target_slug}_shap_importance.csv", index=False
    )

    save_dependence_outputs(
        shap_exp=shap_exp,
        dataset_name=dataset_name,
        x_data=x,
        output_dir=figures_dir,
        dep_cmap=dep_cmap,
        line_color=line_color,
        max_plots=MAX_SHAP_DEP_PLOTS,
    )

    aggregate_train_summary = summarize_metric_list(
        [o.train_in_sample_metrics for o in outcomes]
    )
    aggregate_train_oof_summary = summarize_metric_list(
        [o.train_oof_metrics for o in outcomes]
    )
    aggregate_test_summary = summarize_metric_list([o.test_metrics for o in outcomes])

    overfit_diag = make_overfitting_diagnostics(outer_df)
    pd.DataFrame([overfit_diag]).to_csv(
        output_dir / f"{target_slug}_overfitting_diagnostics.csv",
        index=False,
    )
    print(
        f"[{dataset_name}] descriptive generalization gaps: "
        f"train-test R2 gap = {overfit_diag['train_test_r2_gap_mean']:.4f} "
        f"± {overfit_diag['train_test_r2_gap_std']:.4f}; "
        f"OOF-test R2 gap = {overfit_diag['train_oof_test_r2_gap_mean']:.4f} "
        f"± {overfit_diag['train_oof_test_r2_gap_std']:.4f}"
    )

    save_metrics_report(
        target_name=target_name,
        deployment_best_params=deployment_best_params,
        final_tuning_summary=final_tuning_summary,
        aggregate_test_summary=aggregate_test_summary,
        aggregate_train_summary=aggregate_train_summary,
        aggregate_train_oof_summary=aggregate_train_oof_summary,
        pooled_outer_oof_metrics=pooled_test_metrics,
        all_fold_metrics=outer_df,
        output_dir=output_dir,
        tuning_profile=tuning_profile,
    )

    train_predictions_path = (
        output_dir / f"{target_slug}_final_model_train_predictions.csv"
    )
    outer_oof_predictions_path = output_dir / f"{target_slug}_outer_oof_predictions.csv"
    outer_fold_train_predictions_path = (
        output_dir / f"{target_slug}_outer_fold_train_predictions.csv"
    )
    pooled_train_df.to_csv(train_predictions_path, index=False)
    pooled_test_df.to_csv(outer_oof_predictions_path, index=False)
    outer_fold_train_predictions_df.to_csv(
        outer_fold_train_predictions_path,
        index=False,
    )

    with open(
        output_dir / f"{target_slug}_run_summary.json", "w", encoding="utf-8"
    ) as f:
        json.dump(
            {
                "dataset_name": dataset_name,
                "data_path": str(data_path),
                "data_sha256": file_sha256(data_path),
                "target": target_name,
                "dataset_info": {
                    "n_samples": len(y),
                    "n_features": x.shape[1],
                    "target_mean": float(y.mean()),
                    "target_std": float(y.std()),
                    "target_skewness": float(y.skew()),
                },
                "validation_design": {
                    "outer_folds": OUTER_FOLDS,
                    "inner_folds": tuning_profile["inner_folds"],
                    "optuna_trials_per_search": tuning_profile["n_trials"],
                    "random_state": dataset_random_state,
                    "selection_objective": "mean inner-CV validation RMSE",
                    "outer_test_use": "performance estimation only",
                    "representative_model_selection": "none",
                },
                "final_deployment_params_full_data_inner_cv": deployment_best_params,
                "final_full_data_inner_cv_summary": final_tuning_summary,
                "best_hyperparameters_csv": str(best_params_csv_path),
                "best_hyperparameters_json": str(best_params_json_path),
                "outer_fold_hyperparameters_csv": str(all_fold_params_csv_path),
                "full_data_optuna_trials_csv": str(final_trials_path),
                "deployment_model_path": str(model_output_path),
                "feature_order_path": str(feature_order_path),
                "aggregate_outer_fold_test_metrics_mean_std": aggregate_test_summary,
                "aggregate_outer_fold_train_in_sample_metrics_mean_std": aggregate_train_summary,
                "aggregate_outer_fold_train_inner_oof_metrics_mean_std": aggregate_train_oof_summary,
                "overfitting_diagnostics": overfit_diag,
                "final_model_full_data_in_sample_metrics": pooled_train_metrics,
                "pooled_outer_oof_metrics": pooled_test_metrics,
                "prediction_files": {
                    "final_model_train": str(train_predictions_path),
                    "outer_oof": str(outer_oof_predictions_path),
                    "outer_fold_train_audit": str(outer_fold_train_predictions_path),
                },
                "accuracy_reporting_note": (
                    "Use outer-fold mean ± SD and/or pooled outer OOF metrics "
                    "for generalization claims. Do not report the full-data "
                    "deployment model's in-sample metrics as test accuracy."
                ),
                "software_versions": get_software_versions(),
                "top_15_shap_features": shap_importance.head(15).to_dict(
                    orient="records"
                ),
                "style": {
                    "hexbin_colorbar_config": HEXBIN_COLORBAR_CONFIG[dataset_name],
                    "shap_top_features": SHAP_TOP_FEATURES,
                    "shap_max_display": SHAP_MAX_DISPLAY,
                    "group_remaining_features": GROUP_REMAINING_FEATURES,
                    "dependence_color_mode": SHAP_DEP_COLOR_MODE,
                    "color_clip_percentiles": COLOR_CLIP_PERCENTILES,
                    "tuning_profile": tuning_profile,
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "-" * 60)
    print(f"[{dataset_name}] Run complete")
    print(
        f"[{dataset_name}] Test R² = {aggregate_test_summary['R2_mean']:.4f} ± {aggregate_test_summary['R2_std']:.4f}"
    )
    print(
        f"[{dataset_name}] Test RMSE = {aggregate_test_summary['RMSE_mean']:.4f} ± {aggregate_test_summary['RMSE_std']:.4f}"
    )
    print(
        f"[{dataset_name}] Test MAE = {aggregate_test_summary['MAE_mean']:.4f} ± {aggregate_test_summary['MAE_std']:.4f}"
    )
    print(f"[{dataset_name}] Saved model: {model_output_path}")
    print(f"[{dataset_name}] Figure directory: {output_dir / FIGURES_DIRNAME}")
    print(f"[{dataset_name}] Results saved to: {output_dir}")
    print("-" * 60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Leakage-safe nested-CV XGBoost workflow for AGB regression. "
            "Outer folds estimate generalization performance; a separate "
            "full-data inner-CV search selects the deployment model."
        )
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        choices=list(DATASET_FILENAMES),
        help="Datasets to run; omit to run all four datasets.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Directory containing the input workbooks (default: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_ROOT,
        help=f"Output root (default: {OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--target-column",
        default=os.environ.get("XGB_TARGET_COLUMN", "AGB"),
        help=(
            "Explicit target column name (default: AGB). Use an empty string "
            "to select the first workbook column."
        ),
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=N_TRIALS_UNIFIED,
        help="Optuna trials for every inner-CV search (default: 100).",
    )
    parser.add_argument(
        "--outer-folds",
        type=int,
        default=OUTER_FOLDS,
        help="Number of outer folds used only for performance estimation.",
    )
    parser.add_argument(
        "--inner-folds",
        type=int,
        default=INNER_FOLDS,
        help="Number of inner folds used for hyperparameter selection.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_STATE,
        help="Single pre-specified random seed used for reproducibility.",
    )
    return parser.parse_args()


def main() -> None:
    global OUTPUT_ROOT
    global DATASETS
    global OUTER_FOLDS
    global INNER_FOLDS
    global RANDOM_STATE
    global DATASET_RANDOM_STATES
    global TARGET_COLUMN

    args = parse_args()
    if args.n_trials < 1:
        raise ValueError("--n-trials must be at least 1")
    if args.outer_folds < 3 or args.inner_folds < 3:
        raise ValueError("--outer-folds and --inner-folds must be at least 3")

    OUTPUT_ROOT = args.output_dir.resolve()
    OUTER_FOLDS = args.outer_folds
    INNER_FOLDS = args.inner_folds
    RANDOM_STATE = args.seed
    TARGET_COLUMN = args.target_column.strip() or None
    DATASET_RANDOM_STATES = {name: args.seed for name in DATASET_FILENAMES}
    DATASETS = {
        name: args.data_dir.resolve() / filename
        for name, filename in DATASET_FILENAMES.items()
    }
    for profile in TUNING_PROFILES.values():
        profile["inner_folds"] = args.inner_folds
        profile["n_trials"] = args.n_trials

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    selected_names = args.datasets or list(DATASETS)
    selected = {name: DATASETS[name] for name in selected_names}

    print(f"\n[Selected datasets] {list(selected.keys())}\n")
    print(f"[Data directory] {args.data_dir.resolve()}")
    print(f"[Output directory] {OUTPUT_ROOT}")
    print(
        f"[Validation settings] outer={OUTER_FOLDS}, inner={INNER_FOLDS}, "
        f"Optuna trials={args.n_trials}, seed={RANDOM_STATE}\n"
    )

    for dataset_name, data_path in selected.items():
        if dataset_name not in STYLE_MAP:
            raise ValueError(f"STYLE_MAP has no color configuration for {dataset_name}")
        run_one_dataset(dataset_name, data_path, STYLE_MAP[dataset_name])

    print("\n" + "=" * 70)
    print("All dataset runs are complete.")
    print(f"Output root: {OUTPUT_ROOT}")
    print("=" * 70)


if __name__ == "__main__":
    main()
