"""Regression checks for timestamp leakage and missing-hour alignment."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from time_series_validation import shared_cutoff, prepare_validation_data, validation_windows

def test_shared_cutoff_not_target_specific():
    times = pd.date_range('2025-01-01', periods=120, freq='D', tz='UTC')
    df = pd.DataFrame({'dt_utc': times, 'site': 'Site01',
                       'O3_ppb': np.arange(120, dtype=float),
                       'PM25_ug_m3': np.where(np.arange(120) % 2 == 0, 1., np.nan)})
    cutoff = shared_cutoff(df)
    assert cutoff == times[96]

def test_missing_hour_is_not_shifted_to_previous_existing_record():
    t = pd.to_datetime(['2025-01-01T00:00Z','2025-01-01T02:00Z'], utc=True)
    df = pd.DataFrame({'dt_utc': list(t) * 2, 'site': ['CARB']*2 + ['Site01']*2,
                       'O3_ppb': [10., 30., 14., 34.],
                       'PM25_ug_m3': [5., 7., 6., 8.]})
    result = prepare_validation_data(df, 'O3_ppb')
    at_two = result.loc[result.dt_utc == t[1]].iloc[0]
    assert np.isnan(at_two['carb_lag_1h'])
    assert np.isnan(at_two['carb_rolling_6h'])

def test_gap_is_measured_in_real_hours():
    cutoff = pd.Timestamp('2025-10-01', tz='UTC')
    windows = validation_windows(cutoff, n_folds=2, window_days=45, gap_hours=24)
    for _, train_end, test_start, _ in windows:
        assert test_start - train_end == pd.Timedelta(hours=24)
