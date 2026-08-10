

























from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from shapely import points as shapely_points
from shapely.geometry import box
from shapely.strtree import STRtree


WAVELENGTHS_NM = [405, 430, 450, 550, 560, 570, 650, 685, 710, 850]
DEPTH_RATIOS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
EPS = 1e-6
GLCM_LEVELS = 16
GLCM_DISTANCE_PIXELS = 1
GLCM_ANGLES_DEGREES = [0, 45, 90, 135]
GRASS_GLCM_ENTROPY_LOG_BASE = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build spatially aligned UAV/LiDAR features for one shrub-grass plot."
    )
    parser.add_argument("--uav", type=Path, required=True, help="Ten-band AMS-10 GeoTIFF.")
    parser.add_argument("--dsm", type=Path, required=True)
    parser.add_argument("--dem", type=Path, required=True)
    parser.add_argument("--las", type=Path, required=True)
    parser.add_argument("--shrub", type=Path, required=True)
    parser.add_argument(
        "--herb-mask",
        type=Path,
        default=None,
        help=(
            "Optional polygon layer of true herbaceous vegetation. When omitted, the "
            "cell remainder after removing shrubs is used and may include bare ground."
        ),
    )
    parser.add_argument(
        "--accept-non-shrub-as-grass",
        action="store_true",
        help=(
            "Record that, for this study, grass is intentionally defined as the "
            "complete plot remainder after removing shrub polygons."
        ),
    )
    parser.add_argument("--roi", type=Path, default=None)
    parser.add_argument("--s2", type=Path, default=None, help="Downloaded Sentinel-2 GeoTIFF.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shrub-id-field", default="fid")
    parser.add_argument("--resolution", type=float, default=0.05)
    parser.add_argument("--grid-size", type=float, default=10.0)
    parser.add_argument("--grass-unit-size", type=float, default=1.0)
    parser.add_argument("--glcm-levels", type=int, default=16)
    parser.add_argument(
        "--glcm-quantization",
        choices=["scene_percentile", "unit_minmax", "unit_zero_max"],
        default="scene_percentile",
    )
    parser.add_argument("--reflectance-scale", type=float, default=10000.0)
    parser.add_argument("--min-cell-coverage", type=float, default=0.99)
    parser.add_argument("--las-chunk-size", type=int, default=750000)
    return parser.parse_args()


def require_inputs(args: argparse.Namespace) -> None:
    paths = [args.uav, args.dsm, args.dem, args.las, args.shrub]
    if args.herb_mask is not None:
        paths.append(args.herb_mask)
    if args.roi is not None:
        paths.append(args.roi)
    if args.s2 is not None:
        paths.append(args.s2)
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing inputs: " + "; ".join(missing))
    if args.resolution <= 0 or args.grid_size <= 0 or args.grass_unit_size <= 0:
        raise ValueError("--resolution, --grid-size and --grass-unit-size must be positive.")
    subdivisions = args.grid_size / args.grass_unit_size
    if not np.isclose(subdivisions, round(subdivisions)):
        raise ValueError("--grid-size must be an integer multiple of --grass-unit-size.")
    if args.glcm_levels < 2 or args.glcm_levels > 256:
        raise ValueError("--glcm-levels must be between 2 and 256.")
    if not 0 < args.min_cell_coverage <= 1:
        raise ValueError("--min-cell-coverage must be in (0, 1].")
    if args.reflectance_scale <= 0:
        raise ValueError("--reflectance-scale must be positive.")


def intersect_bounds(bounds_list: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    left = max(bounds[0] for bounds in bounds_list)
    bottom = max(bounds[1] for bounds in bounds_list)
    right = min(bounds[2] for bounds in bounds_list)
    top = min(bounds[3] for bounds in bounds_list)
    if right <= left or top <= bottom:
        raise ValueError("The supplied UAV, DSM, DEM and ROI do not overlap.")
    return left, bottom, right, top


def snap_bounds(
    bounds: tuple[float, float, float, float], resolution: float
) -> tuple[Affine, int, int, tuple[float, float, float, float]]:
    left, bottom, right, top = bounds
    left = math.floor(left / resolution) * resolution
    bottom = math.floor(bottom / resolution) * resolution
    right = math.ceil(right / resolution) * resolution
    top = math.ceil(top / resolution) * resolution
    width = int(round((right - left) / resolution))
    height = int(round((top - bottom) / resolution))
    return from_origin(left, top, resolution, resolution), width, height, (left, bottom, right, top)


def dataset_bounds_in_crs(path: Path, target_crs: CRS) -> tuple[float, float, float, float]:
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"Raster has no CRS: {path}")
        return transform_bounds(src.crs, target_crs, *src.bounds, densify_pts=21)


def vector_bounds_in_crs(path: Path, target_crs: CRS) -> tuple[float, float, float, float]:
    data = gpd.read_file(path)
    if data.crs is None:
        raise ValueError(f"Vector has no CRS: {path}")
    return tuple(data.to_crs(target_crs).total_bounds)


def write_raster(path: Path, array: np.ndarray, transform: Affine, crs: CRS, descriptions=None) -> None:
    count = 1 if array.ndim == 2 else array.shape[0]
    height = array.shape[-2]
    width = array.shape[-1]
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": np.nan,
        "compress": "deflate",
        "predictor": 3,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.open(path, "w", **profile) as dst:
        if array.ndim == 2:
            dst.write(array.astype(np.float32), 1)
        else:
            dst.write(array.astype(np.float32))
        if descriptions:
            for band_index, description in enumerate(descriptions, start=1):
                dst.set_band_description(band_index, description)


def build_aligned_rasters(
    args: argparse.Namespace,
    target_crs: CRS,
    transform: Affine,
    width: int,
    height: int,
    rasters_dir: Path,
) -> tuple[Path, Path, Path]:
    dsm = np.full((height, width), np.nan, np.float32)
    dem = np.full((height, width), np.nan, np.float32)

    with rasterio.open(args.dsm) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dsm,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=target_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    with rasterio.open(args.dem) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dem,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=target_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    chm = dsm - dem
    valid_chm = np.isfinite(chm)
    chm[valid_chm] = np.maximum(chm[valid_chm], 0.0)
    chm[~valid_chm] = np.nan

    if args.uav is None:
        raise AssertionError("UAV path is required")
    with rasterio.open(args.uav) as src:
        if src.count != 10:
            raise ValueError(f"Expected 10 AMS-10 bands, found {src.count}: {args.uav}")
        stack = np.full((10, height, width), np.nan, np.float32)
        for band_index in range(1, 11):
            reproject(
                source=rasterio.band(src, band_index),
                destination=stack[band_index - 1],
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=transform,
                dst_crs=target_crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
    stack /= float(args.reflectance_scale)
    valid_stack = np.all(np.isfinite(stack), axis=0)
    valid = valid_chm & valid_stack
    stack[:, ~valid] = np.nan
    chm[~valid] = np.nan

    chm_path = rasters_dir / "chm_5cm.tif"
    stack_path = rasters_dir / "ams10_reflectance_5cm.tif"
    mask_path = rasters_dir / "valid_mask_5cm.tif"
    write_raster(chm_path, chm, transform, target_crs, ["CHM_m"])
    write_raster(
        stack_path,
        stack,
        transform,
        target_crs,
        [f"AMS10_{wavelength}nm_reflectance" for wavelength in WAVELENGTHS_NM],
    )
    write_raster(mask_path, valid.astype(np.float32), transform, target_crs, ["valid_coverage"])
    return chm_path, stack_path, mask_path


def load_shrubs(
    shrub_path: Path,
    id_field: str,
    target_crs: CRS,
    processing_bounds: tuple[float, float, float, float],
) -> tuple[gpd.GeoDataFrame, dict[str, float]]:
    shrubs = gpd.read_file(shrub_path)
    if shrubs.crs is None:
        raise ValueError("Shrub vector has no CRS.")
    shrubs = shrubs.to_crs(target_crs)
    shrubs = shrubs[shrubs.geometry.notna() & ~shrubs.geometry.is_empty].copy()
    shrubs.geometry = shrubs.geometry.make_valid()
    shrubs = gpd.clip(shrubs, box(*processing_bounds), keep_geom_type=True)
    shrubs = shrubs[~shrubs.geometry.is_empty].copy().reset_index(drop=True)
    lookup = {str(column).lower(): column for column in shrubs.columns}
    source_id = lookup.get(id_field.lower())
    if source_id is None:
        shrubs["shrub_id"] = np.arange(1, len(shrubs) + 1)
    else:
        shrubs["shrub_id"] = shrubs[source_id]
    if shrubs["shrub_id"].isna().any() or not shrubs["shrub_id"].is_unique:
        raise ValueError("Shrub IDs must be complete and unique.")
    sum_area = float(shrubs.geometry.area.sum())
    union_area = float(shrubs.geometry.union_all().area)
    qa = {
        "feature_count": int(len(shrubs)),
        "sum_individual_area_m2": sum_area,
        "union_area_m2": union_area,
        "overlap_area_m2": max(0.0, sum_area - union_area),
    }
    return shrubs[["shrub_id", "geometry"]].copy(), qa


def provisional_grid(
    processing_bounds: tuple[float, float, float, float], target_crs: CRS, size: float
) -> gpd.GeoDataFrame:
    left, bottom, right, top = processing_bounds
    x0 = math.floor(left / size) * size
    y0 = math.floor(bottom / size) * size
    x1 = math.ceil(right / size) * size
    y1 = math.ceil(top / size) * size
    records = []
    row = 0
    y = y1
    while y > y0:
        col = 0
        x = x0
        while x < x1:
            records.append(
                {
                    "grid_id": f"r{row:04d}_c{col:04d}",
                    "source_row": row,
                    "source_col": col,
                    "geometry": box(x, y - size, x + size, y),
                }
            )
            x += size
            col += 1
        y -= size
        row += 1
    return gpd.GeoDataFrame(records, crs=target_crs)


def sentinel_grid(
    s2_path: Path,
    processing_bounds: tuple[float, float, float, float],
    target_crs: CRS,
) -> gpd.GeoDataFrame:
    with rasterio.open(s2_path) as src:
        if src.crs is None or not CRS.from_user_input(src.crs).is_projected:
            raise ValueError("Sentinel-2 raster must use a projected CRS with metre units.")
        if abs(src.transform.b) > 1e-9 or abs(src.transform.d) > 1e-9:
            raise ValueError("Rotated Sentinel rasters are not supported.")
        s2_bounds = transform_bounds(target_crs, src.crs, *processing_bounds, densify_pts=21)
        raw_window = from_bounds(*s2_bounds, transform=src.transform)
        row0 = max(0, int(math.floor(raw_window.row_off)))
        col0 = max(0, int(math.floor(raw_window.col_off)))
        row1 = min(src.height, int(math.ceil(raw_window.row_off + raw_window.height)))
        col1 = min(src.width, int(math.ceil(raw_window.col_off + raw_window.width)))
        records = []
        for row in range(row0, row1):
            for col in range(col0, col1):
                left, top = src.transform * (col, row)
                right, bottom = src.transform * (col + 1, row + 1)
                records.append(
                    {
                        "grid_id": f"r{row:06d}_c{col:06d}",
                        "source_row": row,
                        "source_col": col,
                        "geometry": box(min(left, right), min(bottom, top), max(left, right), max(bottom, top)),
                    }
                )
        grid = gpd.GeoDataFrame(records, crs=src.crs)
    return grid.to_crs(target_crs)


def geometry_valid_fraction(
    geom, valid: np.ndarray, transform: Affine, raster_bounds: tuple[float, float, float, float]
) -> float:
    clipped = geom.intersection(box(*raster_bounds))
    if clipped.is_empty:
        return 0.0
    raw = from_bounds(*clipped.bounds, transform=transform)
    row0 = max(0, int(math.floor(raw.row_off)))
    col0 = max(0, int(math.floor(raw.col_off)))
    row1 = min(valid.shape[0], int(math.ceil(raw.row_off + raw.height)))
    col1 = min(valid.shape[1], int(math.ceil(raw.col_off + raw.width)))
    if row1 <= row0 or col1 <= col0:
        return 0.0
    window = Window(col0, row0, col1 - col0, row1 - row0)
    win_transform = rasterio.windows.transform(window, transform)
    inside = geometry_mask(
        [clipped], out_shape=(row1 - row0, col1 - col0), transform=win_transform, invert=True
    )
    denominator = int(inside.sum())
    if denominator == 0:
        return 0.0
    return float((valid[row0:row1, col0:col1] & inside).sum() / denominator)


def build_grid_and_parts(
    args: argparse.Namespace,
    target_crs: CRS,
    processing_bounds: tuple[float, float, float, float],
    mask_path: Path,
    shrubs: gpd.GeoDataFrame,
    vectors_dir: Path,
) -> tuple[
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
    str,
    str,
]:
    grid_source = "sentinel_2_exact" if args.s2 is not None else "provisional_10m_utm"
    grid = (
        sentinel_grid(args.s2, processing_bounds, target_crs)
        if args.s2 is not None
        else provisional_grid(processing_bounds, target_crs, args.grid_size)
    )
    with rasterio.open(mask_path) as src:
        valid = src.read(1) == 1
        grid["coverage"] = [
            geometry_valid_fraction(geom, valid, src.transform, tuple(src.bounds))
            for geom in grid.geometry
        ]
    grid["cell_area_m2"] = grid.geometry.area
    kept = grid[grid["coverage"] >= args.min_cell_coverage].copy().reset_index(drop=True)
    if kept.empty:
        raise ValueError("No 10 m cells meet the requested full-coverage threshold.")

    representative = shrubs.geometry.representative_point()
    shrub_points = gpd.GeoDataFrame(
        shrubs[["shrub_id"]].copy(), geometry=representative, crs=shrubs.crs
    )
    assigned = gpd.sjoin(shrub_points, kept[["grid_id", "geometry"]], predicate="within", how="left")
    shrubs = shrubs.merge(assigned[["shrub_id", "grid_id"]], on="shrub_id", how="left")

    shrub_union = shrubs.geometry.union_all()
    if args.herb_mask is not None:
        herbs = gpd.read_file(args.herb_mask)
        if herbs.crs is None:
            raise ValueError("Herbaceous mask has no CRS.")
        herbs = herbs.to_crs(target_crs)
        herbs = herbs[herbs.geometry.notna() & ~herbs.geometry.is_empty].copy()
        herbs.geometry = herbs.geometry.make_valid()
        herbs = gpd.clip(herbs, box(*processing_bounds), keep_geom_type=True)
        herb_union = herbs.geometry.union_all()
        grass_mask_source = str(args.herb_mask.resolve())
    else:
        herb_union = box(*processing_bounds)
        grass_mask_source = "cell_remainder_after_shrub_removal"
    grass_records = []
    for row in kept.itertuples():
        grass_geom = row.geometry.intersection(herb_union).difference(shrub_union)
        if grass_geom.is_empty:
            continue
        grass_records.append(
            {
                "grid_id": row.grid_id,
                "cell_area_m2": float(row.cell_area_m2),
                "grass_area_m2": float(grass_geom.area),
                "grass_fraction": float(grass_geom.area / row.cell_area_m2),
                "geometry": grass_geom,
            }
        )
    grass = gpd.GeoDataFrame(grass_records, crs=target_crs)

    subdivisions = int(round(args.grid_size / args.grass_unit_size))
    grass_unit_records = []
    for cell in kept.itertuples():
        left, bottom, right, top = cell.geometry.bounds
        for unit_row in range(subdivisions):
            unit_top = top - unit_row * args.grass_unit_size
            unit_bottom = unit_top - args.grass_unit_size
            for unit_col in range(subdivisions):
                unit_left = left + unit_col * args.grass_unit_size
                unit_right = unit_left + args.grass_unit_size
                unit_square = box(unit_left, unit_bottom, unit_right, unit_top)
                grass_geom = unit_square.intersection(herb_union).difference(shrub_union)
                if grass_geom.is_empty:
                    continue
                grass_area = float(grass_geom.area)
                unit_area = float(unit_square.area)
                grass_unit_records.append(
                    {
                        "grass_unit_id": f"{cell.grid_id}_u{unit_row:02d}_{unit_col:02d}",
                        "grid_id": cell.grid_id,
                        "unit_row": unit_row,
                        "unit_col": unit_col,
                        "unit_area_m2": unit_area,
                        "grass_area_m2": grass_area,
                        "grass_fraction": grass_area / unit_area,
                        "geometry": grass_geom,
                    }
                )
    grass_units = gpd.GeoDataFrame(grass_unit_records, crs=target_crs)
    if grass_units.empty:
        raise ValueError("No 1 m grass units remain after shrub/herb masking.")

    grid.to_file(vectors_dir / "grid_all.gpkg", layer="grid_all", driver="GPKG")
    kept.to_file(vectors_dir / "grid_kept.gpkg", layer="grid_kept", driver="GPKG")
    shrubs.to_file(vectors_dir / "shrubs_individual.gpkg", layer="shrubs", driver="GPKG")
    grass.to_file(vectors_dir / "grass_by_grid.gpkg", layer="grass", driver="GPKG")
    grass_units.to_file(
        vectors_dir / "grass_units_1m.gpkg", layer="grass_units_1m", driver="GPKG"
    )
    return kept, shrubs, grass, grass_units, grid_source, grass_mask_source


def sample_dem(src: rasterio.io.DatasetReader, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    values = np.fromiter((value[0] for value in src.sample(zip(x, y))), dtype=float, count=len(x))
    if src.nodata is not None:
        values[values == src.nodata] = np.nan
    return values


def compute_porosity(
    las_path: Path,
    dem_path: Path,
    shrubs: gpd.GeoDataFrame,
    chm_path: Path,
    chunk_size: int,
) -> pd.DataFrame:
    polygons = shrubs.geometry.to_numpy()
    tree = STRtree(polygons)
    shrub_bounds = tuple(shrubs.total_bounds)
    heights_by_index: dict[int, list[np.ndarray]] = defaultdict(list)

    with rasterio.open(dem_path) as dem_src, laspy.open(las_path) as las_src:
        las_crs = las_src.header.parse_crs()
        if las_crs is None:
            raise ValueError("LAS file has no CRS metadata.")
        if CRS.from_user_input(las_crs) != CRS.from_user_input(shrubs.crs):
            raise ValueError("LAS and shrub vectors must use the same projected CRS.")
        if CRS.from_user_input(dem_src.crs) != CRS.from_user_input(shrubs.crs):
            raise ValueError("DEM and shrub vectors must use the same projected CRS.")

        for chunk in las_src.chunk_iterator(chunk_size):
            x = np.asarray(chunk.x)
            y = np.asarray(chunk.y)
            z = np.asarray(chunk.z)
            coarse = (
                (x >= shrub_bounds[0])
                & (x <= shrub_bounds[2])
                & (y >= shrub_bounds[1])
                & (y <= shrub_bounds[3])
            )
            if not coarse.any():
                continue
            x = x[coarse]
            y = y[coarse]
            z = z[coarse]
            ground = sample_dem(dem_src, x, y)
            height = z - ground
            valid = np.isfinite(height) & (height >= -0.5)
            x = x[valid]
            y = y[valid]
            height = np.maximum(height[valid], 0.0)
            if len(height) == 0:
                continue
            point_geometries = shapely_points(x, y)
            pairs = tree.query(point_geometries, predicate="within")
            if pairs.size == 0:
                continue
            point_indices = pairs[0]
            polygon_indices = pairs[1]
            order = np.argsort(polygon_indices)
            polygon_indices = polygon_indices[order]
            point_indices = point_indices[order]
            split_at = np.flatnonzero(np.diff(polygon_indices)) + 1
            for poly_group, point_group in zip(
                np.split(polygon_indices, split_at), np.split(point_indices, split_at)
            ):
                heights_by_index[int(poly_group[0])].append(height[point_group])

    with rasterio.open(chm_path) as chm_src:
        chm = chm_src.read(1)
        chm_transform = chm_src.transform
        chm_bounds = tuple(chm_src.bounds)

    rows = []
    for index, shrub in shrubs.reset_index(drop=True).iterrows():
        arrays = heights_by_index.get(index, [])
        lidar_height = np.concatenate(arrays) if arrays else np.array([], dtype=float)
        window = from_bounds(*shrub.geometry.bounds, transform=chm_transform)
        row0 = max(0, int(math.floor(window.row_off)))
        col0 = max(0, int(math.floor(window.col_off)))
        row1 = min(chm.shape[0], int(math.ceil(window.row_off + window.height)))
        col1 = min(chm.shape[1], int(math.ceil(window.col_off + window.width)))
        hmax = np.nan
        if row1 > row0 and col1 > col0:
            win = Window(col0, row0, col1 - col0, row1 - row0)
            win_transform = rasterio.windows.transform(win, chm_transform)
            mask = geometry_mask(
                [shrub.geometry],
                out_shape=(row1 - row0, col1 - col0),
                transform=win_transform,
                invert=True,
            )
            values = chm[row0:row1, col0:col1][mask]
            values = values[np.isfinite(values)]
            if len(values):
                hmax = float(values.max())
        record = {
            "shrub_id": shrub.shrub_id,
            "point_count": int(len(lidar_height)),
            "Hmax_chm_m": hmax,
        }
        if len(lidar_height) and np.isfinite(hmax) and hmax > 0:
            usable = lidar_height[lidar_height <= hmax + 0.5]
            record["point_count_used"] = int(len(usable))
            for ratio in DEPTH_RATIOS:
                threshold = (1.0 - ratio) * hmax
                record[f"por_{int(ratio * 100)}"] = float((usable < threshold).mean())
        else:
            record["point_count_used"] = 0
            for ratio in DEPTH_RATIOS:
                record[f"por_{int(ratio * 100)}"] = np.nan
        rows.append(record)
    return pd.DataFrame(rows)


def compute_vis(bands: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    nir = bands["b10"]
    red = bands["b7"]
    green = bands["b4"]
    blue = bands["b3"]
    re685 = bands["b8"]
    re710 = bands["b9"]
    msavi_rad = np.maximum((2 * nir + 1) ** 2 - 8 * (nir - red), 0.0)
    mtvi_rad = np.maximum(
        (2 * nir + 1) ** 2 - (6 * nir - 5 * np.sqrt(np.maximum(red, 0.0))) - 0.5,
        0.0,
    )
    values = {
        "NDVI": (nir - red) / (nir + red + EPS),
        "GNDVI": (nir - green) / (nir + green + EPS),
        "RDVI": (nir - red) / np.sqrt(np.maximum(nir + red, 0.0) + EPS),
        "EVI2": 2.5 * (nir - red) / (nir + 2.4 * red + 1.0 + EPS),
        "SAVI": 1.5 * (nir - red) / (nir + red + 0.5 + EPS),
        "OSAVI": (nir - red) / (nir + red + 0.16 + EPS),
        "MSAVI": (2 * nir + 1 - np.sqrt(msavi_rad)) / 2.0,
        "MTVI2": 1.5 * (1.2 * (nir - green) - 2.5 * (red - green)) / (np.sqrt(mtvi_rad) + EPS),
        "NDRE710": (nir - re710) / (nir + re710 + EPS),
        "NDRE685": (nir - re685) / (nir + re685 + EPS),
        "CIre685": nir / (re685 + EPS) - 1.0,
        "MCARI": ((re710 - red) - 0.2 * (re710 - green)) * (re710 / (red + EPS)),
        "VARI": (green - red) / (green + red - blue + EPS),
        "ExG": 2.0 * green - red - blue,
    }
    return {name: np.where(np.isfinite(value), value, np.nan) for name, value in values.items()}


def read_masked_values(src: rasterio.io.DatasetReader, geom) -> tuple[np.ndarray, Affine] | None:
    result = read_window_and_mask(src, geom)
    if result is None:
        return None
    array, mask, win_transform = result
    return array[:, mask], win_transform


def read_window_and_mask(
    src: rasterio.io.DatasetReader, geom
) -> tuple[np.ndarray, np.ndarray, Affine] | None:
    raw_window = from_bounds(*geom.bounds, transform=src.transform)
    row0 = max(0, int(math.floor(raw_window.row_off)))
    col0 = max(0, int(math.floor(raw_window.col_off)))
    row1 = min(src.height, int(math.ceil(raw_window.row_off + raw_window.height)))
    col1 = min(src.width, int(math.ceil(raw_window.col_off + raw_window.width)))
    if row1 <= row0 or col1 <= col0:
        return None
    window = Window(col0, row0, col1 - col0, row1 - row0)
    array = src.read(window=window)
    win_transform = rasterio.windows.transform(window, src.transform)
    mask = geometry_mask(
        [geom], out_shape=array.shape[1:], transform=win_transform, invert=True
    )
    if src.nodata is not None and not np.isnan(src.nodata):
        mask &= ~np.all(array == src.nodata, axis=0)
    mask &= np.all(np.isfinite(array), axis=0)
    if not mask.any():
        return None
    return array, mask, win_transform


def quadrat_glcm_metrics(
    values: np.ndarray,
    valid: np.ndarray,
    levels: int = GLCM_LEVELS,
    lower: float | None = None,
    upper: float | None = None,
) -> dict[str, float]:








    finite = valid & np.isfinite(values)
    sample = values[finite]
    if sample.size < 9:
        return {"contrast": np.nan, "homogeneity": np.nan, "entropy": np.nan}
    if lower is None:
        lower = float(np.nanmin(sample))
    if upper is None:
        upper = float(np.nanmax(sample))
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        quantized = np.zeros(values.shape, dtype=np.uint8)
    else:
        scaled = np.where(finite, (values - lower) / (upper - lower) * (levels - 1), 0.0)
        quantized = np.clip(scaled, 0, levels - 1).astype(np.uint8)

    direction_slices = [
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
        ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))),
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
        ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None))),
    ]
    i_index, j_index = np.indices((levels, levels))
    metrics = []
    for first_slice, second_slice in direction_slices:
        pair_valid = finite[first_slice] & finite[second_slice]
        if not pair_valid.any():
            continue
        first = quantized[first_slice][pair_valid].astype(np.int32)
        second = quantized[second_slice][pair_valid].astype(np.int32)
        counts = np.bincount(
            first * levels + second, minlength=levels * levels
        ).reshape(levels, levels).astype(float)
        counts += counts.T
        probability = counts / counts.sum()
        contrast = float(np.sum(probability * (i_index - j_index) ** 2))
        homogeneity = float(np.sum(probability / (1.0 + (i_index - j_index) ** 2)))
        positive = probability > 0
        entropy = float(-np.sum(probability[positive] * np.log2(probability[positive])))
        metrics.append((contrast, homogeneity, entropy))
    if not metrics:
        return {"contrast": np.nan, "homogeneity": np.nan, "entropy": np.nan}
    mean = np.mean(np.asarray(metrics, dtype=float), axis=0)
    return {
        "contrast": float(mean[0]),
        "homogeneity": float(mean[1]),
        "entropy": float(mean[2]),
    }


def scene_texture_ranges(stack_path: Path) -> dict[str, tuple[float, float]]:

    with rasterio.open(stack_path) as source:
        red = source.read(7).astype(float)
        nir = source.read(10).astype(float)
        valid = np.isfinite(red) & np.isfinite(nir)
        if source.nodata is not None and not np.isnan(source.nodata):
            valid &= (red != source.nodata) & (nir != source.nodata)
    ndvi = (nir - red) / (nir + red + EPS)
    ranges = {}
    for name, values in [("NDVI", ndvi), ("NIR", nir)]:
        sample = values[valid & np.isfinite(values)]
        if sample.size == 0:
            raise ValueError(f"No finite values are available for {name} texture quantization.")
        lower, upper = np.nanpercentile(sample, [0.5, 99.5])
        if upper <= lower:
            lower, upper = float(np.nanmin(sample)), float(np.nanmax(sample))
        if upper <= lower:
            upper = lower + 1.0
        ranges[name] = (float(lower), float(upper))
    return ranges


def extract_features(
    stack_path: Path,
    chm_path: Path,
    shrubs: gpd.GeoDataFrame,
    grass_units: gpd.GeoDataFrame,
    porosity: pd.DataFrame,
    features_dir: Path,
    glcm_levels: int,
    texture_ranges: dict[str, tuple[float, float]],
    glcm_quantization: str,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    porosity_lookup = porosity.set_index("shrub_id").to_dict(orient="index")
    shrub_rows = []
    shrub_pixel_chunks = []
    with rasterio.open(stack_path) as stack_src, rasterio.open(chm_path) as chm_src:
        pixel_area = abs(chm_src.transform.a * chm_src.transform.e)
        for shrub in shrubs.itertuples():
            spectral = read_masked_values(stack_src, shrub.geometry)
            heights = read_masked_values(chm_src, shrub.geometry)
            if spectral is None or heights is None:
                continue
            band_array = spectral[0]
            h = heights[0][0]
            n = min(band_array.shape[1], len(h))
            band_array = band_array[:, :n]
            h = h[:n]
            valid = np.isfinite(h) & np.all(np.isfinite(band_array), axis=0)
            band_array = band_array[:, valid]
            h = h[valid]
            if len(h) == 0:
                continue
            bands = {f"b{i + 1}": band_array[i] for i in range(10)}
            vis = compute_vis(bands)
            por = porosity_lookup.get(shrub.shrub_id, {})
            summary = {
                "shrub_id": shrub.shrub_id,
                "grid_id": shrub.grid_id,
                "pixel_count": int(len(h)),
                "pixel_area_m2": pixel_area,
                "CA_m2": float(len(h) * pixel_area),
                "Hmax_m": float(np.nanmax(h)),
                "Hmean_m": float(np.nanmean(h)),
            }
            summary.update({f"b{i + 1}_mean": float(np.nanmean(band_array[i])) for i in range(10)})
            summary.update({f"{name}_mean": float(np.nanmean(value)) for name, value in vis.items()})
            for ratio in DEPTH_RATIOS:
                name = f"por_{int(ratio * 100)}"
                summary[name] = por.get(name, np.nan)
            shrub_rows.append(summary)

            pixel_frame = pd.DataFrame({"shrub_id": shrub.shrub_id, "H": h, "A": pixel_area})
            for name, values in bands.items():
                pixel_frame[name] = values
            for ratio in DEPTH_RATIOS:
                name = f"por_{int(ratio * 100)}"
                pixel_frame[name] = por.get(name, np.nan)
            shrub_pixel_chunks.append(pixel_frame)

        grass_rows = []
        for part in grass_units.itertuples():
            spectral_window = read_window_and_mask(stack_src, part.geometry)
            heights = read_masked_values(chm_src, part.geometry)
            if spectral_window is None or heights is None:
                continue
            band_cube, spectral_mask, _ = spectral_window
            band_array = band_cube[:, spectral_mask]
            h = heights[0][0]
            n = min(band_array.shape[1], len(h))
            band_array = band_array[:, :n]
            h = h[:n]
            valid = np.isfinite(h) & np.all(np.isfinite(band_array), axis=0)
            band_array = band_array[:, valid]
            h = h[valid]
            if len(h) == 0:
                continue
            bands = {f"b{i + 1}": band_array[i] for i in range(10)}
            vis = compute_vis(bands)
            row = {
                "grass_unit_id": part.grass_unit_id,
                "grid_id": part.grid_id,
                "unit_row": part.unit_row,
                "unit_col": part.unit_col,
                "unit_area_m2": part.unit_area_m2,
                "grass_area_m2": part.grass_area_m2,
                "grass_fraction": part.grass_fraction,
                "valid_spectral_pixel_count": int(spectral_mask.sum()),
                "H_min": float(np.nanmin(h)),
                "H_mean": float(np.nanmean(h)),
                "H_max": float(np.nanmax(h)),
            }
            for percentile in [25, 50, 75, 90, 95]:
                row[f"H_p{percentile}"] = float(np.nanpercentile(h, percentile))
            row.update({f"b{i + 1}_mean": float(np.nanmean(band_array[i])) for i in range(10)})
            row.update({f"{name}_mean": float(np.nanmean(value)) for name, value in vis.items()})
            cube_bands = {f"b{i + 1}": band_cube[i].astype(float) for i in range(10)}
            cube_vis = compute_vis(cube_bands)
            for base, image in [("NDVI", cube_vis["NDVI"]), ("NIR", cube_bands["b10"])]:
                if glcm_quantization == "scene_percentile":
                    lower, upper = texture_ranges[base]
                elif glcm_quantization == "unit_minmax":
                    lower, upper = None, None
                else:
                    lower, upper = 0.0, None
                texture = quadrat_glcm_metrics(
                    image,
                    spectral_mask,
                    levels=glcm_levels,
                    lower=lower,
                    upper=upper,
                )
                row.update({f"{base}_{name}": value for name, value in texture.items()})
            grass_rows.append(row)

    shrub_summary = pd.DataFrame(shrub_rows)
    grass_summary = pd.DataFrame(grass_rows)
    shrub_summary.to_csv(features_dir / "shrub_features_summary.csv", index=False, encoding="utf-8-sig")
    grass_summary.to_csv(features_dir / "grass_features_by_1m.csv", index=False, encoding="utf-8-sig")
    pixel_count = 0
    if shrub_pixel_chunks:
        shrub_pixels = pd.concat(shrub_pixel_chunks, ignore_index=True)
        pixel_count = len(shrub_pixels)
        with gzip.open(features_dir / "shrub_pixels_for_dcvi.csv.gz", "wt", encoding="utf-8-sig", newline="") as stream:
            shrub_pixels.to_csv(stream, index=False)
    return shrub_summary, grass_summary, pixel_count


def main() -> None:
    args = parse_args()
    require_inputs(args)
    out_dir = args.out_dir.resolve()
    rasters_dir = out_dir / "rasters"
    vectors_dir = out_dir / "vectors"
    features_dir = out_dir / "features"
    for directory in [rasters_dir, vectors_dir, features_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    with rasterio.open(args.dsm) as dsm_src:
        if dsm_src.crs is None:
            raise ValueError("DSM has no CRS.")
        target_crs = CRS.from_user_input(dsm_src.crs)
    if not target_crs.is_projected:
        raise ValueError("DSM CRS must be projected.")

    bounds = [
        dataset_bounds_in_crs(args.uav, target_crs),
        dataset_bounds_in_crs(args.dsm, target_crs),
        dataset_bounds_in_crs(args.dem, target_crs),
    ]
    if args.roi is not None:
        bounds.append(vector_bounds_in_crs(args.roi, target_crs))
    processing_bounds = intersect_bounds(bounds)
    transform, width, height, processing_bounds = snap_bounds(processing_bounds, args.resolution)
    print(f"Target grid: {width} x {height} at {args.resolution:.3f} m in {target_crs.to_string()}")

    chm_path, stack_path, mask_path = build_aligned_rasters(
        args, target_crs, transform, width, height, rasters_dir
    )
    texture_ranges = scene_texture_ranges(stack_path)
    shrubs, shrub_qa = load_shrubs(
        args.shrub, args.shrub_id_field, target_crs, processing_bounds
    )
    kept_grid, shrubs, grass, grass_units, grid_source, grass_mask_source = build_grid_and_parts(
        args, target_crs, processing_bounds, mask_path, shrubs, vectors_dir
    )
    porosity = compute_porosity(
        args.las, args.dem, shrubs, chm_path, args.las_chunk_size
    )
    porosity.to_csv(features_dir / "shrub_porosity.csv", index=False, encoding="utf-8-sig")
    shrub_features, grass_features, shrub_pixel_count = extract_features(
        stack_path,
        chm_path,
        shrubs,
        grass_units,
        porosity,
        features_dir,
        args.glcm_levels,
        texture_ranges,
        args.glcm_quantization,
    )

    with rasterio.open(chm_path) as src:
        chm = src.read(1)
    finite_chm = chm[np.isfinite(chm)]
    summary = {
        "status": "preprocessing_complete",
        "target_crs": target_crs.to_string(),
        "processing_bounds": [float(value) for value in processing_bounds],
        "resolution_m": args.resolution,
        "reflectance_scale_divisor": args.reflectance_scale,
        "ams10_wavelength_order_nm": WAVELENGTHS_NM,
        "grass_feature_scale": "1m_x_1m_units_inside_each_10m_cell",
        "glcm_texture_configuration": {
            "window": "entire 1m x 1m grass unit",
            "expected_pixels_at_5cm": "approximately 20 x 20",
            "levels": args.glcm_levels,
            "quantization": args.glcm_quantization,
            "scene_ranges": {
                name: {"lower": bounds[0], "upper": bounds[1]}
                for name, bounds in texture_ranges.items()
            },
            "distance_pixels": GLCM_DISTANCE_PIXELS,
            "angles_degrees": GLCM_ANGLES_DEGREES,
            "symmetric": True,
            "normalized": True,
            "entropy_log_base": GRASS_GLCM_ENTROPY_LOG_BASE,
            "direction_aggregation": "arithmetic mean",
            "masked_pair_rule": "exclude pairs crossing shrub, nodata or outside herb mask",
        },
        "grid_source": grid_source,
        "grid_is_exactly_sentinel_aligned": args.s2 is not None,
        "grass_mask_source": grass_mask_source,
        "grass_mask_is_explicit_herbaceous_class": args.herb_mask is not None,
        "grass_definition": (
            "explicit_herbaceous_mask_minus_shrubs"
            if args.herb_mask is not None
            else "complete_plot_remainder_after_shrub_removal"
        ),
        "grass_definition_user_confirmed": bool(
            args.herb_mask is not None or args.accept_non_shrub_as_grass
        ),
        "kept_10m_cells": int(len(kept_grid)),
        "shrub_vector_qa": shrub_qa,
        "shrubs_with_grid_assignment": int(shrubs["grid_id"].notna().sum()),
        "shrubs_with_porosity": int(porosity["por_75"].notna().sum()),
        "shrub_feature_rows": int(len(shrub_features)),
        "shrub_pixel_rows": int(shrub_pixel_count),
        "grass_1m_geometry_rows": int(len(grass_units)),
        "grass_feature_rows": int(len(grass_features)),
        "chm_min_m": float(np.nanmin(finite_chm)),
        "chm_median_m": float(np.nanmedian(finite_chm)),
        "chm_p99_m": float(np.nanpercentile(finite_chm, 99)),
        "chm_max_m": float(np.nanmax(finite_chm)),
        "next_step": "Run predict_and_aggregate.py with the paper-matching model result files.",
    }
    (out_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
