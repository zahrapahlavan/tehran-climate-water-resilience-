# Revised GBDT analysis – Tehran climate-water resilience

Code for the revised GBDT component of the study *Scenario-Based Spatial
Framework for Climate-Water Resilience in Metropolitan Planning under Deep
Uncertainty: Evidence from Tehran*.

## Model specification

The manuscript reports 220 complete county-year observations from 20 counties
over 2013–2023. Predictors: drought index, heatwave days, evapotranspiration,
built-up percentage, PM2.5, and green-space area.

The response variable is the equal-weight mean of three pooled Z-standardized
five-year trajectories: NDVI, reversed land-surface temperature (LST), and
surface-water area.

Model: 150 estimators, maximum depth 2, learning rate 0.03, minimum leaf size
5, subsampling 0.8, squared-error loss, random state 42. Primary validation:
leave-one-county-out (LOCO).

## Important scope limitation

The script analyses the verified final 220-row X/Y table. It does **not**
reconstruct the five-year trajectories or the response variable from raw
satellite/time-series inputs. Those steps require the exact final source data,
temporal aggregation and trend-estimation rules, and pooled standardization
procedure. Do not substitute a diagnostic reconstruction or a provisional
dataset for the final analytical table.

The template in `data/gbdt_analysis_data_template.csv` shows the required
columns. Place the verified final dataset at
`data/gbdt_analysis_data.csv`. The script performs no imputation and checks
missing values and duplicate county-year records.

## Run

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python gbdt_reproduction.py
```

Outputs are saved in `outputs/`: LOCO predictions, model metrics, and (if
SHAP is installed) global SHAP importance. The SHAP summary is descriptive
and is not a validation metric.

## Interpretation

LOCO evaluates generalization to counties excluded from model fitting.
Temporal holdouts are diagnostics of temporal transfer, not proof of reliable
future forecasting. SHAP values represent model-attributed contributions,
not causal effects.

## Data

This code repository does not include the derived county-level dataset,
normalized GIS indicators, aggregated MICMAC matrix, or individual expert
responses. Original third-party datasets should be obtained from their
respective providers and used under their access conditions.

## Citation

Please cite the associated manuscript. Add a formal citation file after the
article's bibliographic details are confirmed.
