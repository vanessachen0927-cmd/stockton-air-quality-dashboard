"""Inference and training features for the Stockton held-out models.

IMPORTANT: training timestamps are interpreted as UTC exactly as encoded in
`datetime_ca` (which ends in Z). Verify source timestamp semantics before
interpreting diurnal/seasonal patterns as local California time.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
MODEL_FILES = {'O3_ppm': 'model_O3_ppm.joblib', 'PM25_ug_m3': 'model_PM25_ug_m3.joblib'}
FEATURES = ['carb','hour_sin','hour_cos','dow_sin','dow_cos','doy_sin','doy_cos','year','site']


def make_features(*, timestamp_utc, site: str, carb: float) -> pd.DataFrame:
    """Create the exact feature names, units, and transformations used in training.

    O3 model input CARB is in ppb; PM2.5 model input CARB in µg/m³.
    """
    dt = pd.Timestamp(timestamp_utc)
    if dt.tzinfo is None:
        raise ValueError('timestamp_utc must have a timezone')
    dt = dt.tz_convert('UTC')
    hour, dow, doy = dt.hour, dt.dayofweek, dt.dayofyear
    result = {'carb': float(carb), 'year': dt.year, 'site': site}
    for label, value, period in [('hour', hour, 24), ('dow', dow, 7), ('doy', doy, 365.25)]:
        result[f'{label}_sin'] = np.sin(2 * np.pi * value / period)
        result[f'{label}_cos'] = np.cos(2 * np.pi * value / period)
    return pd.DataFrame([result], columns=FEATURES)


def load_model(pollutant: str):
    if pollutant not in MODEL_FILES:
        raise ValueError('Unknown pollutant')
    return joblib.load(MODELS / MODEL_FILES[pollutant])


def predict(pollutant: str, site: str, carb_user_value: float, timestamp_utc):
    """Ozone user input/output ppm; PM2.5 input/output µg/m³."""
    if not np.isfinite(carb_user_value) or carb_user_value < 0:
        raise ValueError('CARB concentration must be finite and nonnegative')
    if site not in [f'Site{i:02}' for i in range(1, 11)]:
        raise ValueError('Please choose a known backyard site')
    scale = 1000 if pollutant == 'O3_ppm' else 1
    features = make_features(timestamp_utc=timestamp_utc, site=site, carb=carb_user_value * scale)
    model = load_model(pollutant)
    prediction = float(model.predict(features)[0]) / scale
    # Models can produce negative estimates; report raw values rather than silently clip.
    return prediction, features
