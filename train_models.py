"""Reproduce the saved Gradient Boosting models from the raw monitoring CSV.

Run: python train_models.py
WARNING: The script overwrites the historical models/ files. It uses a shared
UTC calendar cutoff and excludes 24 hours immediately before testing; run
this deliberately, not as part of dashboard startup. For cross-validated
scores without replacing saved models, see time_series_validation.py.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from predictor import MODEL_FILES, FEATURES
from time_series_validation import shared_cutoff

root = Path(__file__).resolve().parent
d = pd.read_csv(root / 'data' / 'All_data_combined_long_041226.csv')
d['dt'] = pd.to_datetime(d['datetime_ca'], utc=True)
carb = d.loc[d.site == 'CARB', ['dt','O3_ppm','PM25_ug_m3']].rename(columns={'O3_ppm':'carb_o3', 'PM25_ug_m3':'carb_pm'})
backyard = d.loc[d.site != 'CARB'].merge(carb, on='dt', how='left', validate='many_to_one')
t = backyard['dt'].dt
backyard['year'] = t.year
for key, values, period in [('hour',t.hour,24),('dow',t.dayofweek,7),('doy',t.dayofyear,365.25)]:
    backyard[f'{key}_sin'] = np.sin(2*np.pi*values/period)
    backyard[f'{key}_cos'] = np.cos(2*np.pi*values/period)

backyard_for_cutoff = backyard.rename(columns={'dt': 'dt_utc'})
cutoff = shared_cutoff(backyard_for_cutoff)
print(f'Shared UTC train/test cutoff: {cutoff}')

(root / 'models').mkdir(exist_ok=True)
for target, carb_col, scale in [('O3_ppm','carb_o3',1000),('PM25_ug_m3','carb_pm',1)]:
    v = backyard.loc[backyard[target].notna() & backyard[carb_col].notna()].copy()
    v['carb'] = v[carb_col] * scale
    v['target'] = v[target] * scale
    train, test = v[v.dt < cutoff - pd.Timedelta(hours=24)], v[v.dt >= cutoff]
    test = test[test.site.isin(train.site.unique())]
    transformer = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), [c for c in FEATURES if c != 'site']),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['site'])
    ])
    pipe = Pipeline([
        ('pre', transformer),
        ('model', HistGradientBoostingRegressor(max_iter=170, max_leaf_nodes=15,
            learning_rate=.07, l2_regularization=8, min_samples_leaf=70, random_state=42))
    ])
    pipe.fit(train[FEATURES], train['target'])
    yhat = pipe.predict(test[FEATURES])
    print(f'{target}: cutoff={cutoff}, rows train={len(train):,}, test={len(test):,}, '
          f'MAE={mean_absolute_error(test.target,yhat):.3f}, R²={r2_score(test.target,yhat):.3f}')
    joblib.dump(pipe, root/'models'/MODEL_FILES[target])
