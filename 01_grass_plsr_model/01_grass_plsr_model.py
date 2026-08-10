




























from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict




FONT_FAMILY = "Times New Roman"
BASE_FONT_SIZE = 15
AXIS_LABEL_FONT_SIZE = 19
TITLE_FONT_SIZE = 21
TICK_FONT_SIZE = 17
LEGEND_FONT_SIZE = 16
METRIC_TEXT_FONT_SIZE = 15

GROUP_ORDER = ["LiDAR", "Texture", "RGB", "Multispectral", "Other"]
GROUP_LABELS = {
    "LiDAR": "LiDAR structural features",
    "Texture": "Texture features",
    "RGB": "RGB vegetation features",
    "Multispectral": "Multispectral vegetation features",
    "Other": "Other features",
}
GROUP_BACKGROUND_COLORS = {
    "LiDAR": "#EAF2FB",
    "Texture": "#FBF2E8",
    "RGB": "#EEF7EE",
    "Multispectral": "#F8F4E8",
    "Other": "#F2F2F2",
}
GROUP_BAR_COLORS = {
    "LiDAR": "#6F98C6",
    "Texture": "#C79663",
    "RGB": "#6FA67A",
    "Multispectral": "#A09054",
    "Other": "#8C8C8C",
}
GROUP_BAR_HIGHLIGHT_COLORS = {
    "LiDAR": "#4D7FB6",
    "Texture": "#AD7640",
    "RGB": "#4E8D60",
    "Multispectral": "#87763D",
    "Other": "#666666",
}

LIDAR_FEATURES = {"H_mean", "H_p90", "H_max"}
RGB_FEATURES = {"VARI", "ExG"}
TEXTURE_KEYWORDS = ("contrast", "homogeneity", "entropy")

SCATTER_POINT_COLOR = "#4E79A7"
SCATTER_EDGE_COLOR = "#000000"
REFERENCE_LINE_COLOR = "#D32F2F"
TREND_LINE_COLOR = "#111111"
COMPONENT_LINE_COLOR = "#4E79A7"
COMPONENT_HIGHLIGHT_COLOR = "#D55E00"
R2_LINE_COLOR = "#2E8B57"
GRID_LINESTYLE = "--"
GRID_ALPHA = 0.35
GRID_LINEWIDTH = 0.8



FONT_CANDIDATES = [

    Path("C:/Windows/Fonts/times.ttf"),
    Path("C:/Windows/Fonts/timesbd.ttf"),
    Path("C:/Windows/Fonts/timesi.ttf"),
    Path("C:/Windows/Fonts/timesbi.ttf"),

    Path("/Library/Fonts/Times New Roman.ttf"),
    Path("/Library/Fonts/Times New Roman Bold.ttf"),
    Path("/Library/Fonts/Times New Roman Italic.ttf"),
    Path("/Library/Fonts/Times New Roman Bold Italic.ttf"),

    Path("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf"),
    Path("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf"),
    Path("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf"),
    Path("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold_Italic.ttf"),
]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:

    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Fit a PLS regression model for herbaceous AGB estimation and "
        "export figures and summary tables.",
    )
    parser.add_argument(
        "--input",
        default=script_dir / "data.xlsx",
        help="Path to the Excel dataset. The first column must be the response "
        "variable. Default: <script-dir>/data.xlsx",
    )
    parser.add_argument(
        "--output-dir",
        default=script_dir / "output",
        help="Directory used to store figures and result tables. "
        "Default: <script-dir>/output",
    )
    parser.add_argument(
        "--sheet-name",
        default=0,
        help="Excel sheet name or zero-based index. Default: first sheet.",
    )
    return parser.parse_args(argv)





def register_times_new_roman() -> None:

    for font_path in FONT_CANDIDATES:
        if font_path.exists():
            try:
                font_manager.fontManager.addfont(str(font_path))
            except Exception:
                continue


def configure_plot_style() -> None:
    register_times_new_roman()
    plt.style.use("seaborn-v0_8-whitegrid")
    matplotlib.rcParams["font.family"] = FONT_FAMILY
    matplotlib.rcParams["font.serif"] = [FONT_FAMILY, "DejaVu Serif"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["mathtext.fontset"] = "custom"
    matplotlib.rcParams["mathtext.rm"] = FONT_FAMILY
    matplotlib.rcParams["mathtext.it"] = f"{FONT_FAMILY}:italic"
    matplotlib.rcParams["mathtext.bf"] = f"{FONT_FAMILY}:bold"
    matplotlib.rcParams["mathtext.default"] = "rm"
    matplotlib.rcParams["font.size"] = BASE_FONT_SIZE
    matplotlib.rcParams["axes.titlesize"] = TITLE_FONT_SIZE
    matplotlib.rcParams["axes.titleweight"] = "bold"
    matplotlib.rcParams["axes.labelsize"] = AXIS_LABEL_FONT_SIZE
    matplotlib.rcParams["axes.labelweight"] = "bold"
    matplotlib.rcParams["xtick.labelsize"] = TICK_FONT_SIZE
    matplotlib.rcParams["ytick.labelsize"] = TICK_FONT_SIZE
    matplotlib.rcParams["legend.fontsize"] = LEGEND_FONT_SIZE


def format_variable_label(name: str) -> str:





    if "_" not in name:
        return name
    prefix, suffix = name.split("_", 1)
    return rf"{prefix}$_{{\mathbf{{{suffix}}}}}$"


def classify_feature_group(feature_name: str) -> str:

    if feature_name in LIDAR_FEATURES or feature_name.lower().startswith("h_"):
        return "LiDAR"
    lowered = feature_name.lower()
    if any(keyword in lowered for keyword in TEXTURE_KEYWORDS):
        return "Texture"
    if feature_name in RGB_FEATURES:
        return "RGB"
    return "Multispectral"


def style_axes(ax: plt.Axes) -> None:

    ax.grid(True, linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH)
    ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE, width=1.0, length=4, colors="black")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color("black")
    for tick in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        tick.set_fontfamily(FONT_FAMILY)
        tick.set_fontweight("bold")


def style_legend(legend) -> None:
    if legend is None:
        return
    for text in legend.get_texts():
        text.set_fontfamily(FONT_FAMILY)
        text.set_fontweight("bold")


def add_bar_value_labels(
    ax: plt.Axes, bars, values: np.ndarray, x_offset: float = 0.02
) -> None:

    if len(values) == 0:
        return
    label_offset = max(values.max() * x_offset, 0.03)
    for bar, value in zip(bars, values):
        ax.text(
            value + label_offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{value:.2f}",
            va="center",
            ha="left",
            fontsize=METRIC_TEXT_FONT_SIZE,
            fontweight="bold",
        )





def ensure_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:

    numeric_df = df.apply(pd.to_numeric, errors="coerce")
    cleaned = numeric_df.dropna(axis=0, how="any").reset_index(drop=True)
    if cleaned.empty:
        raise ValueError("No valid numeric rows remain after removing missing values.")
    return cleaned


def build_cv(n_samples: int) -> KFold:

    n_splits = min(10, n_samples)
    if n_splits < 2:
        raise ValueError("At least two samples are required for cross-validation.")
    return KFold(n_splits=n_splits, shuffle=True, random_state=42)


def vip_scores(model: PLSRegression) -> np.ndarray:







    x_scores = model.x_scores_
    x_weights = model.x_weights_
    y_loadings = model.y_loadings_

    n_features, n_components = x_weights.shape
    explained = np.diag(x_scores.T @ x_scores @ y_loadings.T @ y_loadings).reshape(-1)
    total_explained = explained.sum()
    if total_explained == 0:
        return np.zeros(n_features, dtype=float)

    vip = np.zeros(n_features, dtype=float)
    for feature_idx in range(n_features):
        weighted_sum = 0.0
        for comp_idx in range(n_components):
            weight_norm = np.sum(x_weights[:, comp_idx] ** 2)
            if weight_norm == 0:
                continue
            weighted_sum += explained[comp_idx] * (
                x_weights[feature_idx, comp_idx] ** 2 / weight_norm
            )
        vip[feature_idx] = np.sqrt(n_features * weighted_sum / total_explained)
    return vip


def evaluate_components(
    x: pd.DataFrame, y: pd.Series, max_components: int
) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:

    cv = build_cv(len(y))
    rows: list[dict[str, float]] = []
    predictions: dict[int, np.ndarray] = {}

    for n_components in range(1, max_components + 1):
        model = PLSRegression(n_components=n_components, scale=True)
        y_pred = cross_val_predict(model, x, y, cv=cv).reshape(-1)
        predictions[n_components] = y_pred
        rows.append(
            {
                "n_components": n_components,
                "RMSECV": float(np.sqrt(mean_squared_error(y, y_pred))),
                "MAECV": float(mean_absolute_error(y, y_pred)),
                "R2CV": float(r2_score(y, y_pred)),
            }
        )

    metrics_df = pd.DataFrame(rows)
    return metrics_df, predictions


def prepare_vip_dataframe(
    feature_names: list[str], vip_values: np.ndarray, coef_values: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:

    vip_df = pd.DataFrame(
        {
            "Variable": feature_names,
            "Group": [classify_feature_group(name) for name in feature_names],
            "VIP": vip_values,
            "Coefficient": coef_values,
        }
    )
    vip_df["Group_Order"] = vip_df["Group"].map(
        {name: idx for idx, name in enumerate(GROUP_ORDER)}
    ).fillna(len(GROUP_ORDER))
    vip_sorted = vip_df.sort_values(
        ["Group_Order", "VIP", "Variable"], ascending=[True, False, True]
    ).reset_index(drop=True)
    coef_export = vip_sorted[["Variable", "Group", "Coefficient"]].copy()
    return vip_sorted, coef_export





def save_component_plot(metrics_df: pd.DataFrame, best_n: int, output_path: Path) -> None:

    x_values = metrics_df["n_components"].to_numpy()
    rmsecv = metrics_df["RMSECV"].to_numpy()
    r2cv = metrics_df["R2CV"].to_numpy()
    best_row = metrics_df.loc[metrics_df["n_components"] == best_n].iloc[0]

    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(8.4, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.1, 1.0]},
    )

    ax_top.plot(
        x_values,
        rmsecv,
        color=COMPONENT_LINE_COLOR,
        marker="o",
        markersize=6,
        linewidth=2.0,
    )
    ax_top.scatter(
        [best_n],
        [best_row["RMSECV"]],
        s=90,
        color=COMPONENT_HIGHLIGHT_COLOR,
        edgecolors="black",
        linewidths=0.8,
        zorder=4,
    )
    ax_top.axvline(best_n, color=COMPONENT_HIGHLIGHT_COLOR, linestyle="--", linewidth=1.2)
    ax_top.set_ylabel("RMSECV", fontweight="bold")
    ax_top.text(
        0.97,
        0.95,
        f"Best LV = {best_n}\nRMSECV = {best_row['RMSECV']:.3f}\nR\u00B2CV = {best_row['R2CV']:.3f}",
        transform=ax_top.transAxes,
        ha="right",
        va="top",
        fontsize=METRIC_TEXT_FONT_SIZE,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "#BFBFBF"},
    )

    ax_bottom.plot(
        x_values,
        r2cv,
        color=R2_LINE_COLOR,
        marker="o",
        markersize=6,
        linewidth=2.0,
    )
    ax_bottom.scatter(
        [best_n],
        [best_row["R2CV"]],
        s=90,
        color=COMPONENT_HIGHLIGHT_COLOR,
        edgecolors="black",
        linewidths=0.8,
        zorder=4,
    )
    ax_bottom.axvline(best_n, color=COMPONENT_HIGHLIGHT_COLOR, linestyle="--", linewidth=1.2)
    ax_bottom.set_xlabel("Number of latent variables", fontweight="bold")
    ax_bottom.set_ylabel("R\u00B2CV", fontweight="bold")

    for ax in (ax_top, ax_bottom):
        style_axes(ax)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(x_values.min() - 0.3, x_values.max() + 0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def save_scatter_plot(
    y_true: np.ndarray, y_pred: np.ndarray, output_path: Path
) -> None:

    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    axis_min = float(min(np.min(y_true), np.min(y_pred)))
    axis_max = float(max(np.max(y_true), np.max(y_pred)))
    span = axis_max - axis_min
    padding = max(span * 0.03, 1.0)
    plot_min = axis_min - padding
    plot_max = axis_max + padding

    fig, ax = plt.subplots(figsize=(6.8, 6.8))
    ax.plot(
        [plot_min, plot_max],
        [plot_min, plot_max],
        linestyle="--",
        linewidth=1.4,
        color=REFERENCE_LINE_COLOR,
        zorder=1,
    )
    ax.scatter(
        y_true,
        y_pred,
        s=60,
        alpha=0.88,
        c=SCATTER_POINT_COLOR,
        edgecolors=SCATTER_EDGE_COLOR,
        linewidths=0.8,
        zorder=2,
    )
    if len(y_true) >= 2:
        slope, intercept = np.polyfit(np.asarray(y_true, float), np.asarray(y_pred, float), 1)
        x_fit = np.linspace(plot_min, plot_max, 200)
        y_fit = slope * x_fit + intercept
        ax.plot(x_fit, y_fit, linestyle="-", linewidth=1.8, color=TREND_LINE_COLOR, zorder=3)

    ax.set_xlim(plot_min, plot_max)
    ax.set_ylim(plot_min, plot_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Measured herbaceous AGB (g/m\u00B2)", fontweight="bold")
    ax.set_ylabel("Estimated herbaceous AGB (g/m\u00B2)", fontweight="bold")
    metric_text = f"R\u00B2 = {r2:.3f}\nRMSE = {rmse:.3f}\nMAE = {mae:.3f}"
    ax.text(
        0.02,
        0.98,
        metric_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=METRIC_TEXT_FONT_SIZE,
        fontweight="bold",
        fontstyle="normal",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85, "edgecolor": "#BFBFBF"},
    )
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def save_vip_plot(vip_df: pd.DataFrame, output_path: Path) -> None:

    ordered = vip_df.copy()
    y_positions = np.arange(len(ordered))

    fig_height = max(6.8, 0.33 * len(ordered) + 1.1)
    fig, ax = plt.subplots(figsize=(10.5, fig_height))

    current_group = None
    group_start = 0
    for idx, group_name in enumerate(ordered["Group"]):
        if current_group is None:
            current_group = group_name
            group_start = idx
            continue
        if group_name != current_group:
            ax.axhspan(
                group_start - 0.5,
                idx - 0.5,
                facecolor=GROUP_BACKGROUND_COLORS[current_group],
                alpha=0.95,
                zorder=0,
            )
            current_group = group_name
            group_start = idx
    if current_group is not None:
        ax.axhspan(
            group_start - 0.5,
            len(ordered) - 0.5,
            facecolor=GROUP_BACKGROUND_COLORS[current_group],
            alpha=0.95,
            zorder=0,
        )

    bar_colors = [
        GROUP_BAR_HIGHLIGHT_COLORS[group] if vip >= 1 else GROUP_BAR_COLORS[group]
        for group, vip in zip(ordered["Group"], ordered["VIP"])
    ]
    edge_widths = [1.2 if vip >= 1 else 0.8 for vip in ordered["VIP"]]
    bars = ax.barh(
        y_positions,
        ordered["VIP"],
        color=bar_colors,
        edgecolor="#505050",
        linewidth=edge_widths,
        height=0.72,
        zorder=2,
    )

    add_bar_value_labels(ax, bars, ordered["VIP"].to_numpy())
    ax.set_yticks(y_positions)
    ax.set_yticklabels([format_variable_label(v) for v in ordered["Variable"]])
    ax.invert_yaxis()

    ax.set_ylim(len(ordered) - 0.42, -0.58)
    ax.set_xlabel("VIP value", fontweight="bold")
    ax.set_ylabel("")
    ax.set_xlim(0, max(1.15, float(ordered["VIP"].max()) * 1.28))
    ax.grid(axis="x", linestyle=GRID_LINESTYLE, alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH)
    ax.grid(axis="y", visible=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color("black")
    for tick in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        tick.set_fontfamily(FONT_FAMILY)
        tick.set_fontweight("bold")

    legend_handles = [
        Patch(
            facecolor=GROUP_BACKGROUND_COLORS[group],
            edgecolor=GROUP_BAR_HIGHLIGHT_COLORS[group],
            linewidth=1.6,
            label=GROUP_LABELS[group],
        )
        for group in GROUP_ORDER
        if group in ordered["Group"].unique()
    ]
    legend = ax.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        framealpha=0.95,
        edgecolor="#7F7F7F",
        borderpad=0.55,
    )
    style_legend(legend)

    fig.tight_layout()
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(fig)





def write_results(
    output_dir: Path,
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    prediction_df: pd.DataFrame,
    vip_export_df: pd.DataFrame,
    coef_df: pd.DataFrame,
    summary_df: pd.DataFrame,
) -> Path:

    workbook_path = output_dir / "PLSR_results.xlsx"
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        raw_df.to_excel(writer, index=False, sheet_name="RawData")
        cleaned_df.to_excel(writer, index=False, sheet_name="DataUsed")
        metrics_df.to_excel(writer, index=False, sheet_name="CV_Metrics")
        prediction_df.to_excel(writer, index=False, sheet_name="Predictions")
        vip_export_df.to_excel(writer, index=False, sheet_name="VIP")
        coef_df.to_excel(writer, index=False, sheet_name="Coefficients")
        summary_df.to_excel(writer, index=False, sheet_name="Summary")
    return workbook_path


def write_summary_text(summary_df: pd.DataFrame, output_path: Path) -> None:
    lines = [f"{row['Metric']}: {row['Value']}" for _, row in summary_df.iterrows()]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def save_csv_exports(
    output_dir: Path, metrics_df: pd.DataFrame, vip_export_df: pd.DataFrame
) -> None:
    metrics_df.to_csv(output_dir / "component_curve.csv", index=False, encoding="utf-8-sig")
    vip_export_df.to_csv(output_dir / "vip_scores.csv", index=False, encoding="utf-8-sig")


def create_alias_outputs(
    component_plot: Path, scatter_plot: Path, vip_plot: Path, summary_text: Path
) -> None:

    alias_map = {
        component_plot: [component_plot.with_name("best_latent_variables.png")],
        scatter_plot: [scatter_plot.with_name("scatter.png")],
        vip_plot: [vip_plot.with_name("vip.png")],
        summary_text: [summary_text.with_name("summary.txt")],
    }
    for source, targets in alias_map.items():
        for target in targets:
            if source.resolve() != target.resolve():
                shutil.copyfile(source, target)





def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    configure_plot_style()

    raw_df = pd.read_excel(input_path, sheet_name=args.sheet_name)
    if raw_df.shape[1] < 2:
        raise ValueError(
            "The dataset must contain at least one response column and one predictor column."
        )

    cleaned_df = ensure_numeric_frame(raw_df)
    response_name = cleaned_df.columns[0]
    feature_names = list(cleaned_df.columns[1:])

    y = cleaned_df.iloc[:, 0].astype(float)
    x = cleaned_df.iloc[:, 1:].astype(float)

    max_components = min(len(feature_names), len(cleaned_df) - 1)
    if max_components < 1:
        raise ValueError("Not enough observations to fit a PLSR model.")

    metrics_df, prediction_map = evaluate_components(x, y, max_components=max_components)
    best_idx = metrics_df["RMSECV"].idxmin()
    best_n = int(metrics_df.loc[best_idx, "n_components"])
    best_prediction = prediction_map[best_n]

    final_model = PLSRegression(n_components=best_n, scale=True)
    final_model.fit(x, y)
    fitted_prediction = final_model.predict(x).reshape(-1)

    coef_values = np.asarray(final_model.coef_).reshape(-1)
    vip_values = vip_scores(final_model)
    vip_plot_df, coef_df = prepare_vip_dataframe(feature_names, vip_values, coef_values)
    vip_export_df = vip_plot_df[["Variable", "Group", "VIP"]].copy()

    prediction_df = pd.DataFrame(
        {
            "Measured_AGB": y,
            "CV_Predicted_AGB": best_prediction,
            "Fitted_Predicted_AGB": fitted_prediction,
            "Residual_CV": y - best_prediction,
            "Residual_Fitted": y - fitted_prediction,
        }
    )

    removed_rows = int(len(raw_df) - len(cleaned_df))
    summary_df = pd.DataFrame(
        [
            {"Metric": "Input file", "Value": str(input_path)},
            {"Metric": "Response variable", "Value": response_name},
            {"Metric": "Number of samples used", "Value": int(len(cleaned_df))},
            {"Metric": "Number of predictors", "Value": int(len(feature_names))},
            {"Metric": "Rows removed for NA/non-numeric", "Value": removed_rows},
            {"Metric": "Best latent variables", "Value": best_n},
            {
                "Metric": "Best RMSECV",
                "Value": float(metrics_df.loc[best_idx, "RMSECV"]),
            },
            {"Metric": "Best R2CV", "Value": float(metrics_df.loc[best_idx, "R2CV"])},
            {"Metric": "Best MAECV", "Value": float(metrics_df.loc[best_idx, "MAECV"])},
            {
                "Metric": "Training R2",
                "Value": float(r2_score(y, fitted_prediction)),
            },
            {
                "Metric": "Training RMSE",
                "Value": float(np.sqrt(mean_squared_error(y, fitted_prediction))),
            },
        ]
    )

    component_plot = output_dir / "latent_variable_selection.png"
    scatter_plot = output_dir / "plsr_scatter_cv.png"
    vip_plot = output_dir / "vip_scores.png"
    workbook_path = write_results(
        output_dir=output_dir,
        raw_df=raw_df,
        cleaned_df=cleaned_df,
        metrics_df=metrics_df,
        prediction_df=prediction_df,
        vip_export_df=vip_export_df,
        coef_df=coef_df,
        summary_df=summary_df,
    )
    summary_text = output_dir / "PLSR_summary.txt"

    save_component_plot(metrics_df, best_n=best_n, output_path=component_plot)
    save_scatter_plot(y.to_numpy(), best_prediction, output_path=scatter_plot)
    save_vip_plot(vip_plot_df, output_path=vip_plot)
    write_summary_text(summary_df, output_path=summary_text)
    save_csv_exports(output_dir, metrics_df, vip_export_df)
    create_alias_outputs(component_plot, scatter_plot, vip_plot, summary_text)

    print(f"Input file: {input_path}")
    print(f"Output directory: {output_dir}")
    print(f"Samples used: {len(cleaned_df)}")
    print(f"Predictors: {len(feature_names)}")
    print(f"Best latent variables: {best_n}")
    print(f"Best RMSECV: {metrics_df.loc[best_idx, 'RMSECV']:.6f}")
    print(f"Best R2CV: {metrics_df.loc[best_idx, 'R2CV']:.6f}")
    print(f"Scatter plot: {scatter_plot}")
    print(f"VIP plot: {vip_plot}")
    print(f"Latent variable plot: {component_plot}")
    print(f"Workbook: {workbook_path}")
    print(f"Summary: {summary_text}")


if __name__ == "__main__":
    main()
