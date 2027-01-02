# Healthcare Cost Prediction & Analytics Application

End-to-end medical expenditure forecasting, cost-optimization, and analytics application built with **Python**, **scikit-learn**, **FastAPI**, **Streamlit**, and **React (Vite)**.

## Architecture
- `data/generate_dataset.py`: Deterministic synthetic medical-cost generator (`seed=42`) mirroring the `age`, `sex`, `bmi`, `children`, `smoker`, `region`, and `charges` schema (with injected duplicates/missing values to exercise cleaning).
- `src/train.py`: Deduplication, feature engineering (`bmi_smoker_interaction`, `age_bracket`), leakage-safe `ColumnTransformer` + `Pipeline`, model comparison (`Ridge`, `GradientBoostingRegressor`, `RandomForestRegressor`), and artifact export to `artifacts/healthcare_model.pkl` + `artifacts/metrics.json`.
- `src/api.py`: FastAPI inference service (`/health`, `/metrics`, `/predict`, `/optimize`) with Pydantic validation and CORS enabled for local React development.
- `src/app.py`: Streamlit analytics dashboard with what-if sliders, INR metrics, holdout leaderboard, and scatter visualization.
- `frontend/`: React + Vite cost simulator connected to FastAPI with `en-IN` INR formatting.
- `start_app.bat`: One-command Windows launcher starting FastAPI (`:8000`), Streamlit (`:8501`), and React (`:5173`).

## Model Performance (Holdout Split)
- **Best model:** `ridge_regression` (`R² = 0.9759`, `RMSE = 1526.06`, `MAE = 1200.10`), evaluated on synthetic data

## Currency Conversion
- The ML pipeline predicts on the dataset's numeric scale, and both Streamlit (`src/app.py`) and React (`frontend/src/App.jsx`) convert displayed amounts to Indian Rupees (`₹`) using a configurable `USD_TO_INR` rate (`93.62`).

## Quickstart (Windows / `cmd`)
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
python data\generate_dataset.py
python src\train.py
start_app.bat
