



from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run preprocessing, 1 m grass prediction, 10 m aggregation and S1/S2 join."
    )
    parser.add_argument("--uav", type=Path, required=True, help="UAV multispectral raster.")
    parser.add_argument(
        "--dsm",
        type=Path,
        required=True,
        help="Digital surface model raster.",
    )
    parser.add_argument(
        "--dem",
        type=Path,
        required=True,
        help="Digital elevation model raster.",
    )
    parser.add_argument(
        "--las",
        type=Path,
        required=True,
        help="LiDAR point cloud in LAS format.",
    )
    parser.add_argument("--shrub", type=Path, required=True, help="Shrub polygon vector.")
    parser.add_argument("--herb-mask", type=Path, default=None)
    parser.add_argument(
        "--accept-non-shrub-as-grass",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "For this study, treat the complete plot remainder after shrub removal "
            "as grass (default: true)."
        ),
    )
    parser.add_argument("--roi", type=Path, required=True, help="Plot boundary vector.")
    parser.add_argument("--s2", type=Path, required=True, help="Sentinel-2 raster.")
    parser.add_argument("--s1", type=Path, required=True, help="Sentinel-1 raster.")
    parser.add_argument(
        "--grass-model-workbook",
        type=Path,
        required=True,
        help="Grass PLSR result workbook produced by the formal grass model.",
    )
    parser.add_argument(
        "--shrub-metrics",
        type=Path,
        required=True,
        help="Shrub DCVI result table produced by the formal shrub model.",
    )
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--glcm-levels", type=int, default=16)
    parser.add_argument(
        "--negative-grass-policy",
        choices=["clip_zero", "preserve"],
        default="clip_zero",
    )
    parser.add_argument(
        "--glcm-quantization",
        choices=["scene_percentile", "unit_minmax", "unit_zero_max"],
        default="scene_percentile",
        help=(
            "Texture quantization convention. The default uses one 0.5-99.5%% "
            "range for the complete UAV scene."
        ),
    )
    return parser.parse_args()


def run(command: list[str], environment: dict[str, str]) -> None:
    print("RUN:", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True, env=environment)


def require_inputs(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))


def validate_outputs(out_root: Path) -> dict:
    pixel_path = out_root / "predictions" / "pixel_agb_10m.csv"
    satellite_path = out_root / "satellite" / "satellite_agb_training_table.csv"
    diagnostic_path = out_root / "satellite" / "satellite_agb_diagnostics.csv"
    prediction_summary_path = out_root / "predictions" / "prediction_summary.json"
    satellite_summary_path = out_root / "satellite" / "satellite_table_summary.json"
    for path in [
        pixel_path,
        satellite_path,
        diagnostic_path,
        prediction_summary_path,
        satellite_summary_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Expected pipeline output is missing: {path}")

    pixels = pd.read_csv(pixel_path)
    satellite = pd.read_csv(satellite_path)
    diagnostics = pd.read_csv(diagnostic_path)
    if pixels.empty or satellite.empty:
        raise ValueError("Pipeline produced an empty 10 m output table.")
    if not pixels["grid_id"].is_unique or not diagnostics["grid_id"].is_unique:
        raise ValueError("The 10 m output contains duplicate grid_id values.")
    if set(pixels["grid_id"].astype(str)) != set(diagnostics["grid_id"].astype(str)):
        raise ValueError("Pixel AGB and satellite tables contain different grid IDs.")
    identity_error = np.abs(
        pixels["total_agb_g_m2"]
        - pixels["shrub_agb_pixel_g_m2"]
        - pixels["grass_agb_pixel_g_m2"]
    )
    max_identity_error = float(identity_error.max())
    if max_identity_error > 1e-6:
        raise ValueError(f"10 m AGB aggregation identity failed: {max_identity_error}")
    if satellite.columns[0] != "AGB":
        raise ValueError("The XGBoost training table must begin with the AGB target column.")
    satellite_features = satellite.drop(columns=["AGB"])
    nonfinite_satellite = int((~np.isfinite(satellite_features.to_numpy(float))).sum())
    if nonfinite_satellite:
        raise ValueError(f"Satellite table contains {nonfinite_satellite} non-finite feature values.")
    prediction_summary = json.loads(prediction_summary_path.read_text(encoding="utf-8"))
    satellite_summary = json.loads(satellite_summary_path.read_text(encoding="utf-8"))
    return {
        "status": "pipeline_execution_complete",
        "validated_at": datetime.now().isoformat(timespec="seconds"),
        "pixel_rows": int(len(pixels)),
        "satellite_rows": int(len(satellite)),
        "satellite_predictor_columns_including_angle": int(len(satellite_features.columns)),
        "maximum_aggregation_identity_error_g_m2": max_identity_error,
        "negative_total_agb_rows": int((satellite["AGB"] < 0).sum()),
        "target_is_scientifically_final": bool(
            prediction_summary.get("target_is_scientifically_final", False)
            and satellite_summary.get("target_is_scientifically_final", False)
        ),
        "qa_caution": prediction_summary.get("caution"),
        "primary_output": str(satellite_path.resolve()),
    }


def main() -> None:
    args = parse_args()
    inputs = [
        args.uav,
        args.dsm,
        args.dem,
        args.las,
        args.shrub,
        args.roi,
        args.s2,
        args.s1,
        args.grass_model_workbook,
        args.shrub_metrics,
    ]
    if args.herb_mask is not None:
        inputs.append(args.herb_mask)
    require_inputs(inputs)

    out_root = args.out_root.resolve()
    if out_root.exists() and any(out_root.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {out_root}. Use a new directory to preserve prior runs."
        )
    preprocess_dir = out_root / "preprocess"
    prediction_dir = out_root / "predictions"
    satellite_dir = out_root / "satellite"
    out_root.mkdir(parents=True, exist_ok=True)

    environment = os.environ.copy()
    gdal_data = Path(sys.prefix) / "Library" / "share" / "gdal"
    proj_data = Path(sys.prefix) / "Library" / "share" / "proj"
    if gdal_data.exists():
        environment["GDAL_DATA"] = str(gdal_data)
    if proj_data.exists():
        environment["PROJ_LIB"] = str(proj_data)

    preprocess_command = [
        sys.executable,
        str(SCRIPT_DIR / "04_preprocess_plot_data.py"),
        "--uav", str(args.uav),
        "--dsm", str(args.dsm),
        "--dem", str(args.dem),
        "--las", str(args.las),
        "--shrub", str(args.shrub),
        "--roi", str(args.roi),
        "--s2", str(args.s2),
        "--out-dir", str(preprocess_dir),
        "--glcm-levels", str(args.glcm_levels),
        "--glcm-quantization", args.glcm_quantization,
    ]
    if args.herb_mask is not None:
        preprocess_command.extend(["--herb-mask", str(args.herb_mask)])
    if args.accept_non_shrub_as_grass:
        preprocess_command.append("--accept-non-shrub-as-grass")
    run(preprocess_command, environment)
    run(
        [
            sys.executable,
            str(SCRIPT_DIR / "05_predict_and_aggregate_agb.py"),
            "--preprocess-dir", str(preprocess_dir),
            "--grass-model-workbook", str(args.grass_model_workbook),
            "--shrub-metrics", str(args.shrub_metrics),
            "--s2", str(args.s2),
            "--out-dir", str(prediction_dir),
            "--negative-grass-policy", args.negative_grass_policy,
        ],
        environment,
    )
    run(
        [
            sys.executable,
            str(SCRIPT_DIR / "06_build_satellite_agb_table.py"),
            "--pixel-agb", str(prediction_dir / "pixel_agb_10m.gpkg"),
            "--s2", str(args.s2),
            "--s1", str(args.s1),
            "--out-dir", str(satellite_dir),
        ],
        environment,
    )
    manifest = validate_outputs(out_root)
    (out_root / "pipeline_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
