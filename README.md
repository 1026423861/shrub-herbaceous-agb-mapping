# Aboveground Biomass Estimation Workflow

## Code Structure

1. `01_grass_plsr_model/01_grass_plsr_model.py` fits the grass PLSR model and exports the fitted model results.
2. `02_shrub_dcvi_model/02_shrub_dcvi_model.py` fits the shrub DCVI model with nested cross-validation and exports the fitted model results.
3. `03_plot_to_satellite_agb/03_run_plot_pipeline.py` runs the complete plot-level AGB workflow by calling the following three scripts.
4. `03_plot_to_satellite_agb/04_preprocess_plot_data.py` performs spatial alignment and feature extraction for shrub polygons and 1 m grass units.
5. `03_plot_to_satellite_agb/05_predict_and_aggregate_agb.py` applies the fitted grass and shrub models and aggregates AGB to 10 m pixels.
6. `03_plot_to_satellite_agb/06_build_satellite_agb_table.py` joins the 10 m AGB estimates with Sentinel-1 and Sentinel-2 predictors and exports the modeling and diagnostic tables.
7. `04_satellite_xgboost_model/07_satellite_xgboost_model.py` fits the satellite-scale XGBoost model with nested cross-validation and produces SHAP results.

## Installation

Python 3.10 or later is recommended.

```bash
python -m pip install -r requirements.txt
```

## Execution Order

Run the scripts in folder order:

1. Fit the grass PLSR model.
2. Fit the shrub DCVI model.
3. Run `03_run_plot_pipeline.py` to produce the 10 m AGB and satellite predictor tables.
4. Run the satellite-scale XGBoost model.

The main plot-level outputs are:

- `shrub_individual_agb.csv`
- `grass_agb_by_1m.csv`
- `pixel_agb_10m.csv`
- `pixel_agb_10m.gpkg`
- `pixel_agb_10m.tif`
- `satellite_agb_training_table.csv`
- `satellite_agb_training_table.xlsx`
- `satellite_agb_diagnostics.csv`
