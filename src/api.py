import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = Path('artifacts/healthcare_model.pkl')
METRICS_PATH = Path('artifacts/metrics.json')

ScopeType = Literal['india', 'worldwide']
RegionType = Literal[
    'south_india',
    'north_india',
    'west_india',
    'east_india',
    'northeast_india',
    'central_india',
    'global_average',
]


class PatientInput(BaseModel):
    age: int = Field(..., ge=18, le=100)
    sex: Literal['female', 'male']
    bmi: float = Field(..., ge=10.0, le=70.0)
    children: int = Field(..., ge=0, le=10)
    smoker: Literal['no', 'yes']
    scope: ScopeType = 'india'
    region: RegionType = 'south_india'


app = FastAPI(
    title='Healthcare Cost Prediction & Analytics API',
    version='1.0.0',
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        'http://localhost:5173',
        'http://127.0.0.1:5173',
    ],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)


def _load_artifact():
    if not MODEL_PATH.exists():
        raise RuntimeError(f'Missing model artifact: {MODEL_PATH}')
    obj = joblib.load(MODEL_PATH)
    if isinstance(obj, dict):
        return obj['pipeline'], obj.get('model_name', 'ridge_regression')
    return obj, 'ridge_regression'


pipeline, model_name = _load_artifact()


def _build_features(payload: PatientInput) -> pd.DataFrame:
    smoker_flag = 1.0 if payload.smoker == 'yes' else 0.0
    age_bracket = (
        '18-29'
        if payload.age <= 29
        else '30-44'
        if payload.age <= 44
        else '45-59'
        if payload.age <= 59
        else '60+'
    )
    return pd.DataFrame(
        [
            {
                'age': payload.age,
                'sex': payload.sex,
                'bmi': payload.bmi,
                'children': payload.children,
                'smoker': payload.smoker,
                'scope': payload.scope,
                'region': payload.region,
                'bmi_smoker_interaction': payload.bmi * smoker_flag,
                'age_bracket': age_bracket,
            }
        ]
    )


@app.get('/health')
def health():
    return {'status': 'ok', 'model_name': model_name}


@app.get('/metrics')
def get_metrics() -> dict:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail='Metrics report not generated yet.')
    return json.loads(METRICS_PATH.read_text(encoding='utf-8'))


@app.post('/predict')
def predict(payload: PatientInput):
    pred = float(pipeline.predict(_build_features(payload))[0])
    return {
        'model_used': model_name,
        'predicted_charges': round(pred, 2),
    }


@app.post('/optimize')
def optimize(payload: PatientInput):
    baseline = float(pipeline.predict(_build_features(payload))[0])
    optimized_payload = payload.model_copy(
        update={
            'smoker': 'no',
            'bmi': min(payload.bmi, 25.0),
        }
    )
    optimized = float(pipeline.predict(_build_features(optimized_payload))[0])
    savings = max(0.0, baseline - optimized)
    return {
        'model_used': model_name,
        'baseline_charges': round(baseline, 2),
        'optimized_charges': round(optimized, 2),
        'estimated_annual_savings': round(savings, 2),
    }
