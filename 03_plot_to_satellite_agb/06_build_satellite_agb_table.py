



from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


EPS = 1e-10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build one satellite-scale AGB training table.")
    parser.add_argument("--pixel-agb", type=Path, required=True)
    parser.add_argument("--s2", type=Path, required=True)
    parser.add_argument("--s1", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def safe_div(numerator, denominator):
    denominator = np.asarray(denominator, float)
    adjusted = np.where(np.abs(denominator) < EPS, EPS, denominator)
    return np.asarray(numerator, float) / adjusted


def align_s1(s1_path: Path, s2_path: Path, output_path: Path) -> np.ndarray:
    with rasterio.open(s2_path) as reference, rasterio.open(s1_path) as source:
        destination = np.full(
            (source.count, reference.height, reference.width), np.nan, dtype=np.float32
        )
        for band in range(1, source.count + 1):
            reproject(
                source=rasterio.band(source, band),
                destination=destination[band - 1],
                src_transform=source.transform,
                src_crs=source.crs,
                src_nodata=source.nodata,
                dst_transform=reference.transform,
                dst_crs=reference.crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        profile = reference.profile.copy()
        profile.update(
            driver="GTiff",
            count=source.count,
            dtype="float32",
            nodata=np.nan,
            compress="deflate",
            predictor=3,
        )
        with rasterio.open(output_path, "w", **profile) as destination_file:
            destination_file.write(destination)
            for band in range(1, source.count + 1):
                description = source.descriptions[band - 1] or f"S1_band_{band}"
                destination_file.set_band_description(band, description)
    return destination


def sample_reference_pixels(
    pixels: gpd.GeoDataFrame, s2_path: Path, s1_aligned: np.ndarray
) -> tuple[pd.DataFrame, dict]:
    with rasterio.open(s2_path) as source:
        if pixels.crs != source.crs:
            pixels = pixels.to_crs(source.crs)
        descriptions = [description or f"band_{index}" for index, description in enumerate(source.descriptions, 1)]
        band_lookup = {description: index for index, description in enumerate(descriptions)}
        required = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
        missing = [band for band in required if band not in band_lookup]
        if missing:
            raise ValueError(f"Sentinel-2 raster is missing bands: {missing}")
        s2 = source.read().astype(float) / 10000.0
        rows = []
        cols = []
        for geom in pixels.geometry:
            point = geom.representative_point()
            row, col = source.index(point.x, point.y)
            rows.append(row)
            cols.append(col)
        rows_array = np.asarray(rows, dtype=int)
        cols_array = np.asarray(cols, dtype=int)
        if (
            (rows_array < 0).any()
            or (rows_array >= source.height).any()
            or (cols_array < 0).any()
            or (cols_array >= source.width).any()
        ):
            raise ValueError("At least one AGB cell center is outside Sentinel-2.")
        sampled = {
            band: s2[band_lookup[band], rows_array, cols_array] for band in required
        }
        sampled["B2"] = s2[band_lookup["B2"], rows_array, cols_array]
        sampled["VH"] = s1_aligned[1, rows_array, cols_array]
        sampled["VV"] = s1_aligned[0, rows_array, cols_array]
        sampled["angle"] = s1_aligned[2, rows_array, cols_array]
        frame = pd.DataFrame(sampled)
        qa = {
            "s2_crs": str(source.crs),
            "s2_transform": tuple(source.transform),
            "s2_width": source.width,
            "s2_height": source.height,
            "sampled_cell_count": int(len(frame)),
            "s1_nonfinite_sample_count": int(
                (~np.isfinite(frame[["VV", "VH", "angle"]].to_numpy(float))).any(axis=1).sum()
            ),
        }
    return frame, qa


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    b2, b3, b4 = frame["B2"], frame["B3"], frame["B4"]
    b5, b6, b7 = frame["B5"], frame["B6"], frame["B7"]
    b8, b8a = frame["B8"], frame["B8A"]
    b11, b12 = frame["B11"], frame["B12"]
    vh, vv = frame["VH"], frame["VV"]
    frame["NDVI"] = safe_div(b8 - b4, b8 + b4)
    frame["RENDVI"] = safe_div(b8 - b5, b8 + b5)
    frame["SAVI"] = 1.5 * safe_div(b8 - b4, b8 + b4 + 0.5)
    frame["GNDVI"] = safe_div(b8 - b3, b8 + b3)
    frame["OSAVI"] = safe_div(b8 - b4, b8 + b4 + 0.16)
    frame["NDRE"] = safe_div(b8a - b6, b8a + b6)
    frame["MCARI"] = ((b5 - b4) - 0.2 * (b5 - b3)) * safe_div(b5, b4)
    frame["NDWI"] = safe_div(b8 - b11, b8 + b11)
    frame["EVI"] = 2.5 * safe_div(b8 - b4, b8 + 6.0 * b4 - 7.5 * b2 + 1.0)
    radicand = np.clip((2.0 * b8 + 1.0) ** 2 - 8.0 * (b8 - b4), 0.0, None)
    frame["MSAVI"] = (2.0 * b8 + 1.0 - np.sqrt(radicand)) / 2.0
    frame["RDVI"] = safe_div(b8 - b4, np.sqrt(np.clip(b8 + b4, 0.0, None)))
    ratio = safe_div(b8, b4)
    frame["MSR"] = safe_div(ratio - 1.0, np.sqrt(np.clip(ratio, 0.0, None)))
    frame["SR"] = ratio
    frame["STVI1"] = safe_div(b11 * b4, b8)
    frame["STVI2"] = safe_div(b8, b12 * b4)
    frame["CIRE"] = safe_div(b7, b5) - 1.0
    frame["R-VHVV"] = safe_div(vh, vv)
    frame["D-VVVH"] = vv - vh
    frame["Sum-VVVH"] = vv + vh
    frame["ND-VVVH"] = safe_div(vv - vh, vv + vh)
    return frame


def main() -> None:
    args = parse_args()
    for path in [args.pixel_agb, args.s2, args.s1]:
        if not path.exists():
            raise FileNotFoundError(path)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pixels = gpd.read_file(args.pixel_agb)
    s1_aligned_path = out_dir / "sentinel1_aligned_to_sentinel2.tif"
    s1_aligned = align_s1(args.s1, args.s2, s1_aligned_path)
    features, qa = sample_reference_pixels(pixels, args.s2, s1_aligned)
    features = add_features(features)

    diagnostics = pd.DataFrame(
        {
            "grid_id": pixels["grid_id"].astype(str),
            "Total_AGB": pixels["total_agb_g_m2"].to_numpy(float),
            "shrub_AGB": pixels["shrub_agb_pixel_g_m2"].to_numpy(float),
            "grass_AGB": pixels["grass_agb_pixel_g_m2"].to_numpy(float),
            "grass_1m_units": pixels["grass_unit_count"].to_numpy(int),
            "grass_1m_units_outside_training_range": pixels[
                "grass_units_with_ood"
            ].to_numpy(int),
            "negative_grass_1m_units": pixels["negative_grass_unit_count"].to_numpy(int),
        }
    )
    model_order = [
        "VH", "VV", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12",
        "NDVI", "RENDVI", "SAVI", "GNDVI", "OSAVI", "NDRE", "MCARI", "NDWI", "EVI",
        "MSAVI", "RDVI", "MSR", "SR", "STVI1", "STVI2", "CIRE", "R-VHVV", "D-VVVH",
        "Sum-VVVH", "ND-VVVH",
    ]
    diagnostics = pd.concat(
        [diagnostics, features[model_order + ["angle"]]], axis=1
    )
    diagnostics.to_csv(
        out_dir / "satellite_agb_diagnostics.csv", index=False, encoding="utf-8-sig"
    )
    training = pd.concat(
        [
            pd.DataFrame({"AGB": pixels["total_agb_g_m2"].to_numpy(float)}),
            features[model_order + ["angle"]],
        ],
        axis=1,
    )
    training.to_csv(
        out_dir / "satellite_agb_training_table.csv", index=False, encoding="utf-8-sig"
    )
    training.to_excel(out_dir / "satellite_agb_training_table.xlsx", index=False)
    prediction_summary_path = args.pixel_agb.parent / "prediction_summary.json"
    prediction_summary = {}
    if prediction_summary_path.exists():
        prediction_summary = json.loads(prediction_summary_path.read_text(encoding="utf-8"))
    scientifically_final = bool(prediction_summary.get("target_is_scientifically_final", False))
    reason = prediction_summary.get(
        "caution", "Prediction QA summary is missing; the table must be treated as diagnostic."
    )
    report = {
        "status": "satellite_features_aligned_and_joined",
        **qa,
        "output_rows": int(len(training)),
        "output_feature_count_for_xgb_including_angle": len(model_order) + 1,
        "training_table_columns": list(training.columns),
        "diagnostic_table": "satellite_agb_diagnostics.csv",
        "negative_total_agb_count": int((training["AGB"] < 0).sum()),
        "target_is_scientifically_final": scientifically_final,
        "reason_not_final": None if scientifically_final else reason,
    }
    (out_dir / "satellite_table_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
