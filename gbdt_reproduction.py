"""Reproducibility script for the revised Tehran climate-water GBDT analysis.

This script analyses the verified 220-row X/Y table. It does NOT reconstruct
five-year trajectories or the response variable from raw raster/time-series data.
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "gbdt_analysis_data.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

ID = ["county", "year"]
Y = "y"
X = ["drought_index", "heatwave_days", "evapotranspiration",
     "built_up_percentage", "pm25", "green_space_area"]
PARAMS = dict(n_estimators=150, max_depth=2, learning_rate=0.03,
              min_samples_leaf=5, subsample=0.8,
              loss="squared_error", random_state=42)

def model():
    return GradientBoostingRegressor(**PARAMS)

def score(y_true, y_pred):
    return {"n": int(len(y_true)),
            "R2": float(r2_score(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred))}

def main():
    if not DATA.exists():
        raise FileNotFoundError(
            f"Place the verified final X/Y table at {DATA}. "
            "See data/gbdt_analysis_data_template.csv."
        )
    df = pd.read_csv(DATA)
    required = ID + [Y] + X
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df[required].isna().any().any():
        raise ValueError("Missing values found; this script does not impute.")
    if df.duplicated(["county", "year"]).any():
        raise ValueError("Duplicate county-year rows found.")
    if len(df) != 220 or df["county"].nunique() != 20:
        warnings.warn("Expected 220 rows and 20 counties; verify input.")
    if df["year"].nunique() != 11:
        warnings.warn("Expected 11 years; verify input period.")

    # Leave-one-county-out: all observations for one county are held out.
    oof = np.full(len(df), np.nan)
    for c in sorted(df["county"].unique()):
        test = np.flatnonzero(df["county"].to_numpy() == c)
        train = np.flatnonzero(df["county"].to_numpy() != c)
        m = model()
        m.fit(df.iloc[train][X], df.iloc[train][Y])
        oof[test] = m.predict(df.iloc[test][X])
    if np.isnan(oof).any():
        raise RuntimeError("LOCO predictions are incomplete.")
    pred = df[ID + [Y]].copy()
    pred["prediction_loco"] = oof
    pred["residual_loco"] = pred[Y] - pred["prediction_loco"]
    pred.to_csv(OUT / "loco_predictions.csv", index=False)
    results = {"model_parameters": PARAMS, "predictors": X,
               "n": int(len(df)), "counties": int(df["county"].nunique()),
               "LOCO": score(df[Y], oof)}

    # Chronological diagnostics. Manuscript period is Gregorian 2013–2023:
    # train through 2018; test 2019–2023.
    tr, te = df[df.year <= 2018], df[df.year >= 2019]
    mt = model()
    mt.fit(tr[X], tr[Y])
    results["temporal_2013_2018_to_2019_2023"] = score(te[Y], mt.predict(te[X]))

    tr23, te23 = df[df.year < 2023], df[df.year == 2023]
    ms = model()
    ms.fit(tr23[X], tr23[Y])
    results["strict_2023_holdout"] = score(te23[Y], ms.predict(te23[X]))

    (OUT / "model_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")

    # Descriptive global SHAP values from a full-data fit; not a validation score.
    try:
        import shap
        mf = model()
        mf.fit(df[X], df[Y])
        vals = shap.TreeExplainer(mf).shap_values(df[X])
        imp = pd.DataFrame({"predictor": X,
                            "mean_absolute_shap": np.abs(vals).mean(axis=0)})
        imp.sort_values("mean_absolute_shap", ascending=False).to_csv(
            OUT / "shap_global_importance.csv", index=False)
        import joblib
        joblib.dump(mf, OUT / "gbdt_full_data_model.joblib")
    except ImportError:
        warnings.warn("SHAP unavailable; install requirements.txt to calculate SHAP.")

    print(json.dumps(results, indent=2))
    print(f"Outputs saved to {OUT}")

if __name__ == "__main__":
    main()
