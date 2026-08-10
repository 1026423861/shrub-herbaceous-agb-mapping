











from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from sklearn.cross_decomposition import PLSRegression


EPS = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict shrub/grass AGB and aggregate to 10 m.")
    parser.add_argument("--preprocess-dir", type=Path, required=True)
    parser.add_argument("--grass-model-workbook", type=Path, required=True)
    parser.add_argument("--shrub-metrics", type=Path, required=True)
    parser.add_argument("--s2", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--negative-grass-policy",
        choices=["clip_zero", "preserve"],
        default="clip_zero",
        help="How to handle physically impossible negative 1 m grass PLSR predictions.",
    )
    return parser.parse_args()


def require_files(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))


def load_shrub_parameters(metrics_path: Path) -> dict[str, float | str]:
    metrics = pd.read_csv(metrics_path)
    required_columns = {
        "VI_Name",
        "Porosity_Scenario",
        "Porosity_Label",
        "best_alpha",
        "best_beta",
        "Linear_slope",
        "Linear_intercept",
        "OOF_R2",
        "OOF_RMSE",
        "OOF_MAE",
    }
    missing_columns = sorted(required_columns - set(metrics.columns))
    if missing_columns:
        raise ValueError(f"Shrub metrics table is missing columns: {missing_columns}")
    labels = (
        metrics["Porosity_Label"]
        .astype(str)
        .str.strip()
        .str.replace(" ", "", regex=False)
    )
    row = metrics[
        (metrics["VI_Name"].astype(str).str.upper() == "NDRE710")
        & (labels == "75%")
    ]
    if len(row) != 1:
        raise ValueError("Expected exactly one NDRE710/75% final shrub-model row.")
    selected = row.iloc[0]
    training_scenario = str(selected["Porosity_Scenario"]).strip()
    if training_scenario != "por_25":
        raise ValueError(
            "The NDRE710/75% result must correspond to the por_25 height-threshold scenario."
        )
    return {
        "vi": "NDRE710",
        "paper_depth_ratio": "75%",
        "training_porosity_scenario": training_scenario,
        "porosity_column": "por_75",
        "alpha": float(selected["best_alpha"]),
        "beta": float(selected["best_beta"]),
        "slope": float(selected["Linear_slope"]),
        "intercept": float(selected["Linear_intercept"]),
        "reported_oof_r2": float(selected["OOF_R2"]),
        "reported_oof_rmse_g": float(selected["OOF_RMSE"]),
        "reported_oof_mae_g": float(selected["OOF_MAE"]),
    }


def predict_shrubs(
    pixels_path: Path,
    summary_path: Path,
    parameters: dict[str, float | str],
) -> pd.DataFrame:
    pixels = pd.read_csv(pixels_path)
    summaries = pd.read_csv(summary_path)
    porosity_column = str(parameters["porosity_column"])
    required = {"shrub_id", "A", "H", "b9", "b10", porosity_column}
    missing = sorted(required - set(pixels.columns))
    if missing:
        raise ValueError(f"Shrub pixel table is missing columns: {missing}")

    ndre710 = (pixels["b10"].to_numpy(float) - pixels["b9"].to_numpy(float)) / (
        pixels["b10"].to_numpy(float) + pixels["b9"].to_numpy(float) + EPS
    )

    ndre710 = np.where(np.isfinite(ndre710) & (ndre710 > 0), ndre710, 1e-4)
    porosity = pixels[porosity_column].to_numpy(float)
    exponent = float(parameters["alpha"]) * (1.0 - porosity) + float(parameters["beta"])
    contribution = (
        pixels["A"].to_numpy(float)
        * np.maximum(pixels["H"].to_numpy(float), 0.0)
        * np.power(ndre710, exponent)
    )
    contribution[~np.isfinite(contribution)] = 0.0
    pixels["dcvi_contribution"] = contribution

    dcvi = pixels.groupby("shrub_id", as_index=False).agg(
        dcvi_sum=("dcvi_contribution", "sum"),
        pixel_count=("dcvi_contribution", "size"),
    )
    result = summaries[
        ["shrub_id", "grid_id", "CA_m2", "Hmax_m", porosity_column]
    ].merge(
        dcvi, on="shrub_id", how="left", validate="one_to_one"
    )
    result["shrub_agb_g"] = (
        float(parameters["slope"]) * result["dcvi_sum"] + float(parameters["intercept"])
    )
    result["dcvi_exponent"] = (
        float(parameters["alpha"])
        * (1.0 - result[porosity_column])
        + float(parameters["beta"])
    )
    return result


def fit_grass_model(workbook_path: Path) -> tuple[PLSRegression, list[str], pd.DataFrame, dict]:
    data = pd.read_excel(workbook_path, sheet_name="DataUsed")
    summary = pd.read_excel(workbook_path, sheet_name="Summary")
    predictions = pd.read_excel(workbook_path, sheet_name="Predictions")
    summary_map = dict(zip(summary["Metric"].astype(str), summary["Value"]))
    response = str(summary_map.get("Response variable", "AGB"))
    n_components = int(float(summary_map["Best latent variables"]))
    features = [column for column in data.columns if column != response]
    model = PLSRegression(n_components=n_components, scale=True, max_iter=500)
    model.fit(data[features].to_numpy(float), data[response].to_numpy(float))
    fitted = model.predict(data[features].to_numpy(float)).ravel()
    saved_fitted = predictions["Fitted_Predicted_AGB"].to_numpy(float)
    verification = {
        "response": response,
        "n_components": n_components,
        "sample_count": int(len(data)),
        "feature_count": int(len(features)),
        "max_abs_difference_from_saved_fitted_predictions": float(
            np.max(np.abs(fitted - saved_fitted))
        ),
        "reported_r2_cv": float(summary_map["Best R2CV"]),
        "reported_rmse_cv_g_m2": float(summary_map["Best RMSECV"]),
        "reported_mae_cv_g_m2": float(summary_map["Best MAECV"]),
    }
    return model, features, data, verification


def grass_design_matrix(grass: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    mapped = pd.DataFrame(index=grass.index)
    for feature in features:
        source = feature
        if feature in {"GNDVI", "MSAVI", "OSAVI", "NDVI", "EVI2", "RDVI", "VARI", "ExG"}:
            source = f"{feature}_mean"
        if source not in grass.columns:
            raise ValueError(f"Cannot map grass-model feature {feature!r} to extracted table.")
        mapped[feature] = pd.to_numeric(grass[source], errors="coerce")
    return mapped


def predict_grass(
    feature_path: Path,
    model: PLSRegression,
    model_features: list[str],
    training_data: pd.DataFrame,
    negative_policy: str,
) -> tuple[pd.DataFrame, dict]:
    grass = pd.read_csv(feature_path)
    matrix_all = grass_design_matrix(grass, model_features)
    finite_rows = np.isfinite(matrix_all.to_numpy(float)).all(axis=1)
    excluded = grass.loc[~finite_rows].copy()
    grass = grass.loc[finite_rows].copy().reset_index(drop=True)
    matrix = matrix_all.loc[finite_rows].copy().reset_index(drop=True)
    if grass.empty:
        raise ValueError("No 1 m grass units have complete model features.")
    grass["grass_agb_raw_g_m2"] = model.predict(matrix.to_numpy(float)).ravel()
    if negative_policy == "clip_zero":
        grass["grass_agb_g_m2"] = grass["grass_agb_raw_g_m2"].clip(lower=0.0)
    else:
        grass["grass_agb_g_m2"] = grass["grass_agb_raw_g_m2"]

    train_x = training_data[model_features].astype(float)
    train_min = train_x.min()
    train_max = train_x.max()
    train_mean = train_x.mean()
    train_std = train_x.std(ddof=1).replace(0, np.nan)
    outside = (matrix < train_min) | (matrix > train_max)
    z = ((matrix - train_mean) / train_std).abs()
    grass["features_outside_training_range"] = outside.sum(axis=1).astype(int)
    grass["maximum_absolute_training_z"] = z.max(axis=1)
    diagnostics = {
        "grass_1m_units": int(len(grass)),
        "excluded_units_with_incomplete_features": int(len(excluded)),
        "excluded_grass_area_m2": float(excluded.get("grass_area_m2", pd.Series(dtype=float)).sum()),
        "units_with_any_feature_outside_training_range": int(outside.any(axis=1).sum()),
        "maximum_features_outside_training_range_in_one_cell": int(outside.sum(axis=1).max()),
        "maximum_absolute_training_z": float(np.nanmax(z.to_numpy(float))),
        "negative_prediction_policy": negative_policy,
        "raw_prediction_min_g_m2": float(grass["grass_agb_raw_g_m2"].min()),
        "raw_prediction_median_g_m2": float(grass["grass_agb_raw_g_m2"].median()),
        "raw_prediction_max_g_m2": float(grass["grass_agb_raw_g_m2"].max()),
        "prediction_min_g_m2": float(grass["grass_agb_g_m2"].min()),
        "prediction_median_g_m2": float(grass["grass_agb_g_m2"].median()),
        "prediction_max_g_m2": float(grass["grass_agb_g_m2"].max()),
        "negative_prediction_count": int((grass["grass_agb_raw_g_m2"] < 0).sum()),
        "negative_prediction_count_after_policy": int((grass["grass_agb_g_m2"] < 0).sum()),
        "predictions_clipped_to_zero": int(
            ((grass["grass_agb_raw_g_m2"] < 0) & (grass["grass_agb_g_m2"] == 0)).sum()
        ),
    }
    return grass, diagnostics


def aggregate_pixels(
    grid_path: Path,
    grass_total_path: Path,
    shrubs: pd.DataFrame,
    grass: pd.DataFrame,
) -> gpd.GeoDataFrame:
    grid = gpd.read_file(grid_path)
    grass_total = gpd.read_file(grass_total_path)[["grid_id", "grass_area_m2"]].rename(
        columns={"grass_area_m2": "expected_grass_area_m2"}
    )
    shrub_by_grid = (
        shrubs.dropna(subset=["grid_id"])
        .groupby("grid_id", as_index=False)
        .agg(shrub_agb_sum_g=("shrub_agb_g", "sum"), shrub_count=("shrub_id", "count"))
    )
    grass = grass.copy()
    grass["grass_agb_contribution_g"] = grass["grass_agb_g_m2"] * grass["grass_area_m2"]
    grass["unit_has_ood_feature"] = grass["features_outside_training_range"] > 0
    grass_by_grid = grass.groupby("grid_id", as_index=False).agg(
        grass_area_m2=("grass_area_m2", "sum"),
        grass_unit_count=("grass_unit_id", "count"),
        grass_agb_sum_g=("grass_agb_contribution_g", "sum"),
        grass_units_with_ood=("unit_has_ood_feature", "sum"),
        maximum_features_outside_training_range=("features_outside_training_range", "max"),
        maximum_absolute_training_z=("maximum_absolute_training_z", "max"),
        negative_grass_unit_count=("grass_agb_raw_g_m2", lambda values: int((values < 0).sum())),
    )
    result = grid.merge(shrub_by_grid, on="grid_id", how="left", validate="one_to_one")
    result = result.merge(grass_by_grid, on="grid_id", how="left", validate="one_to_one")
    result = result.merge(grass_total, on="grid_id", how="left", validate="one_to_one")
    result["shrub_agb_sum_g"] = result["shrub_agb_sum_g"].fillna(0.0)
    result["shrub_count"] = result["shrub_count"].fillna(0).astype(int)
    result["cell_area_m2"] = result.geometry.area
    for column in [
        "grass_area_m2",
        "grass_unit_count",
        "grass_agb_sum_g",
        "grass_units_with_ood",
        "maximum_features_outside_training_range",
        "maximum_absolute_training_z",
        "negative_grass_unit_count",
    ]:
        result[column] = result[column].fillna(0.0)
    result["grass_unit_count"] = result["grass_unit_count"].astype(int)
    result["grass_units_with_ood"] = result["grass_units_with_ood"].astype(int)
    result["negative_grass_unit_count"] = result["negative_grass_unit_count"].astype(int)
    result["grass_fraction"] = result["grass_area_m2"] / result["cell_area_m2"]
    result["modeled_grass_area_fraction"] = np.where(
        result["expected_grass_area_m2"] > 0,
        result["grass_area_m2"] / result["expected_grass_area_m2"],
        1.0,
    )
    result["grass_agb_mean_over_grass_g_m2"] = np.where(
        result["grass_area_m2"] > 0,
        result["grass_agb_sum_g"] / result["grass_area_m2"],
        np.nan,
    )
    result["shrub_agb_pixel_g_m2"] = result["shrub_agb_sum_g"] / result["cell_area_m2"]
    result["grass_agb_pixel_g_m2"] = result["grass_agb_sum_g"] / result["cell_area_m2"]
    result["total_agb_g_m2"] = (
        result["shrub_agb_pixel_g_m2"] + result["grass_agb_pixel_g_m2"]
    )
    return result


def write_raster(pixel_grid: gpd.GeoDataFrame, s2_path: Path, output_path: Path) -> None:
    columns = ["total_agb_g_m2", "shrub_agb_pixel_g_m2", "grass_agb_pixel_g_m2"]
    descriptions = ["total_agb_g_m2", "shrub_agb_g_m2", "grass_agb_g_m2"]
    with rasterio.open(s2_path) as source:
        profile = source.profile.copy()
        profile.update(
            driver="GTiff",
            count=len(columns),
            dtype="float32",
            nodata=-9999.0,
            compress="deflate",
            predictor=3,
        )
        with rasterio.open(output_path, "w", **profile) as destination:
            for band, (column, description) in enumerate(zip(columns, descriptions), start=1):
                values = rasterize(
                    ((geom, float(value)) for geom, value in zip(pixel_grid.geometry, pixel_grid[column])),
                    out_shape=(source.height, source.width),
                    transform=source.transform,
                    fill=-9999.0,
                    dtype="float32",
                )
                destination.write(values, band)
                destination.set_band_description(band, description)


def main() -> None:
    args = parse_args()
    preprocess_dir = args.preprocess_dir.resolve()
    features_dir = preprocess_dir / "features"
    vectors_dir = preprocess_dir / "vectors"
    shrub_pixels_path = features_dir / "shrub_pixels_for_dcvi.csv.gz"
    shrub_summary_path = features_dir / "shrub_features_summary.csv"
    grass_features_path = features_dir / "grass_features_by_1m.csv"
    grid_path = vectors_dir / "grid_kept.gpkg"
    grass_total_path = vectors_dir / "grass_by_grid.gpkg"
    require_files(
        [
            shrub_pixels_path,
            shrub_summary_path,
            grass_features_path,
            grid_path,
            grass_total_path,
            args.grass_model_workbook,
            args.shrub_metrics,
            args.s2,
        ]
    )
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    shrub_parameters = load_shrub_parameters(args.shrub_metrics)
    shrub_predictions = predict_shrubs(shrub_pixels_path, shrub_summary_path, shrub_parameters)
    grass_model, grass_model_features, grass_training, grass_verification = fit_grass_model(
        args.grass_model_workbook
    )
    grass_predictions, grass_diagnostics = predict_grass(
        grass_features_path,
        grass_model,
        grass_model_features,
        grass_training,
        args.negative_grass_policy,
    )
    pixels = aggregate_pixels(grid_path, grass_total_path, shrub_predictions, grass_predictions)

    shrub_predictions.to_csv(out_dir / "shrub_individual_agb.csv", index=False, encoding="utf-8-sig")
    grass_predictions.to_csv(out_dir / "grass_agb_by_1m.csv", index=False, encoding="utf-8-sig")
    pixels.drop(columns="geometry").to_csv(
        out_dir / "pixel_agb_10m.csv", index=False, encoding="utf-8-sig"
    )
    pixels.to_file(out_dir / "pixel_agb_10m.gpkg", layer="pixel_agb_10m", driver="GPKG")
    write_raster(pixels, args.s2, out_dir / "pixel_agb_10m.tif")
    joblib.dump(
        {"model": grass_model, "features": grass_model_features},
        out_dir / "grass_plsr_7lv.joblib",
    )

    preprocess_summary_path = preprocess_dir / "run_summary.json"
    preprocess_summary = {}
    if preprocess_summary_path.exists():
        preprocess_summary = json.loads(preprocess_summary_path.read_text(encoding="utf-8"))
    texture_config = preprocess_summary.get("glcm_texture_configuration")
    explicit_herb_mask = bool(preprocess_summary.get("grass_mask_is_explicit_herbaceous_class"))
    grass_definition_confirmed = bool(
        preprocess_summary.get("grass_definition_user_confirmed", explicit_herb_mask)
    )
    ood_units = int(grass_diagnostics["units_with_any_feature_outside_training_range"])
    negative_units = int(grass_diagnostics["negative_prediction_count"])
    scientifically_final = grass_definition_confirmed and ood_units == 0 and negative_units == 0
    caution_parts = []
    if not grass_definition_confirmed:
        caution_parts.append(
            "The non-shrub remainder has not been confirmed as the intended grass definition."
        )
    if ood_units:
        caution_parts.append(f"{ood_units} grass 1 m units contain out-of-training-range features.")
    if negative_units:
        if args.negative_grass_policy == "clip_zero":
            caution_parts.append(
                f"{negative_units} raw grass 1 m predictions were negative and were clipped to zero."
            )
        else:
            caution_parts.append(
                f"{negative_units} grass 1 m predictions are negative and were preserved."
            )
    caution = " ".join(caution_parts) if caution_parts else "All configured transfer QA checks passed."

    report = {
        "status": "prediction_and_10m_aggregation_complete",
        "cell_count": int(len(pixels)),
        "aggregation_units": {
            "individual_shrub_prediction": "g dry mass per shrub",
            "grass_prediction": "g/m2 for each 1m grass unit",
            "grass_10m_aggregation": "sum(unit density * unit grass area) / 10m cell area",
            "pixel_outputs": "g/m2 over full 10m cell",
        },
        "shrub_model": shrub_parameters,
        "grass_model": grass_verification,
        "grass_transfer_diagnostics": grass_diagnostics,
        "pixel_agb_summary_g_m2": {
            "minimum": float(pixels["total_agb_g_m2"].min()),
            "median": float(pixels["total_agb_g_m2"].median()),
            "maximum": float(pixels["total_agb_g_m2"].max()),
            "mean": float(pixels["total_agb_g_m2"].mean()),
        },
        "aggregation_qa": {
            "maximum_total_identity_error_g_m2": float(
                np.max(
                    np.abs(
                        pixels["total_agb_g_m2"]
                        - pixels["shrub_agb_pixel_g_m2"]
                        - pixels["grass_agb_pixel_g_m2"]
                    )
                )
            ),
            "minimum_modeled_grass_area_fraction": float(
                pixels["modeled_grass_area_fraction"].min()
            ),
            "total_expected_grass_area_m2": float(pixels["expected_grass_area_m2"].sum()),
            "total_modeled_grass_area_m2": float(pixels["grass_area_m2"].sum()),
        },
        "glcm_texture_configuration": texture_config,
        "grass_mask_is_explicit_herbaceous_class": explicit_herb_mask,
        "grass_definition": preprocess_summary.get("grass_definition"),
        "grass_definition_user_confirmed": grass_definition_confirmed,
        "target_is_scientifically_final": scientifically_final,
        "caution": caution,
    }
    (out_dir / "prediction_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
