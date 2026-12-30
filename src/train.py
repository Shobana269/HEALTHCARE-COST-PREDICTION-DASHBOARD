import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/insurance_synthetic.csv")
ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "healthcare_model.pkl"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    # Remove exact duplicates and any rows missing the target
    cleaned = df.drop_duplicates().dropna(subset=["charges"]).copy()

    # Normalize text categories before encoding
    cleaned["sex"] = cleaned["sex"].fillna("female").astype(str).str.lower().str.strip()
    cleaned["smoker"] = cleaned["smoker"].fillna("no").astype(str).str.lower().str.strip()
    cleaned["scope"] = cleaned["scope"].fillna("india").astype(str).str.lower().str.strip()
    cleaned["region"] = cleaned["region"].fillna("south_india").astype(str).str.lower().str.strip()
    # Domain features matching Phase 4/5 inference
    smoker_flag = (cleaned["smoker"] == "yes").astype(float)
    bmi_for_interaction = cleaned["bmi"].fillna(cleaned["bmi"].median())
    cleaned["bmi_smoker_interaction"] = bmi_for_interaction * smoker_flag
    cleaned["age_bracket"] = pd.cut(
        cleaned["age"],
        bins=[17, 29, 44, 59, 120],
        labels=["18-29", "30-44", "45-59", "60+"],
    ).astype(str)
    return cleaned


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing {DATA_PATH}. Run `python data\\generate_dataset.py` first."
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(DATA_PATH)
    df = engineer_features(raw_df)

    num_cols = ["age", "bmi", "children", "bmi_smoker_interaction"]
    cat_cols = ["sex", "smoker", "scope", "region", "age_bracket"]
    feature_cols = num_cols + cat_cols

    X = df[feature_cols]
    y = df["charges"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Fit imputers/scalers/encoders strictly on X_train inside each fold/pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ]
    )

    models = {
        "ridge_regression": Ridge(alpha=1.0),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=220, learning_rate=0.05, max_depth=4, random_state=42
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=250, max_depth=12, random_state=42, n_jobs=-1
        ),
    }

    leaderboard = {}
    best_model_name = None
    best_r2 = float("-inf")
    best_pipeline = None

    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        r2 = float(r2_score(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))

        leaderboard[name] = {
            "r2": round(r2, 4),
            "rmse": round(rmse, 2),
            "mae": round(mae, 2),
        }
        print(f"[{name}] R2={r2:.4f} | RMSE={rmse:.2f} | MAE={mae:.2f}")

        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            best_pipeline = pipe

    joblib.dump(
        {
            "model_name": best_model_name,
            "feature_cols": feature_cols,
            "pipeline": best_pipeline,
        },
        MODEL_PATH,
    )

    report = {
        "dataset_rows_raw": int(len(raw_df)),
        "dataset_rows_after_cleaning": int(len(df)),
        "test_split_rows": int(len(X_test)),
        "best_model": best_model_name,
        "leaderboard": leaderboard,
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved best model ({best_model_name}) -> {MODEL_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()