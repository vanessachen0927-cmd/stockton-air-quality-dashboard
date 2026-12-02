"""Autocorrelation-aware diagnostics for matched backyard vs CARB measurements.

Exploratory block bootstrap uses observed daily paired differences. Confidence
intervals reflect time dependence, but not sensor-calibration uncertainty.
"""
import numpy as np
import pandas as pd

LAGS = (1, 6, 12, 24, 48, 168)

def hourly_autocorrelation(frame, value_col, time_col='dt_utc'):
    """Exact-timestamp correlations; missing hours are never compressed."""
    s = frame[[time_col, value_col]].dropna().copy()
    if s.empty:
        return pd.DataFrame(columns=['lag_hours', 'correlation', 'paired_hours'])
    s[time_col] = pd.to_datetime(s[time_col], utc=True)
    s = s.groupby(time_col)[value_col].mean().sort_index()
    rows = []
    for lag in LAGS:
        lagged = s.reindex(s.index - pd.Timedelta(hours=lag)).to_numpy()
        present = np.isfinite(s.to_numpy()) & np.isfinite(lagged)
        n = int(present.sum())
        rho = float(np.corrcoef(s.to_numpy()[present], lagged[present])[0, 1]) if n >= 3 and np.std(s.to_numpy()[present]) > 0 and np.std(lagged[present]) > 0 else np.nan
        rows.append({'lag_hours': lag, 'correlation': rho, 'paired_hours': n})
    return pd.DataFrame(rows)

def block_bootstrap_sites(valid, block_days=14, repeats=600, seed=42):
    """Bootstrap each site's calendar-day mean differences in consecutive blocks.

    Uses a calendar-day grid (NaN days retained). Statistic is the mean of
    *observed daily means*; missing days receive no artificial weight.
    """
    rng = np.random.default_rng(seed)
    out = []
    for site, frame in valid.groupby('site'):
        d = frame.copy()
        d['day'] = pd.to_datetime(d['dt_utc'], utc=True).dt.floor('D')
        daily = d.groupby('day')['difference'].mean().sort_index()
        if daily.empty:
            continue
        full_index = pd.date_range(daily.index.min(), daily.index.max(), freq='D', tz='UTC')
        values = daily.reindex(full_index).to_numpy(dtype=float)
        observed = int(np.isfinite(values).sum())
        estimate = float(np.nanmean(values))
        n = len(values)
        b = min(int(block_days), n)
        if observed < max(20, 2 * b) or b < 2:
            out.append({'site': site, 'paired_days': observed, 'paired_hours': len(d),
                'mean_daily_difference': estimate, 'ci_low': np.nan, 'ci_high': np.nan,
                'bootstrap_p_approx': np.nan, 'block_days': b, 'status': 'Insufficient daily coverage'})
            continue
        estimates = []
        for _ in range(int(repeats)):
            starts = rng.integers(0, n - b + 1, size=int(np.ceil(n / b)))
            sample = np.concatenate([values[k:k+b] for k in starts])[:n]
            if np.isfinite(sample).sum() >= max(10, observed // 4):
                estimates.append(float(np.nanmean(sample)))
        if len(estimates) < max(100, repeats // 2):
            lo = hi = p = np.nan
            status = 'Insufficient bootstrap replicates'
        else:
            a = np.asarray(estimates)
            lo, hi = np.quantile(a, [0.025, 0.975])
            # Descriptive tail-area approximation, not a fully calibrated null test.
            p = min(1., 2 * min(np.mean(a <= 0), np.mean(a >= 0)))
            status = 'Exploratory'
        out.append({'site': site, 'paired_days': observed, 'paired_hours': len(d),
            'mean_daily_difference': estimate, 'ci_low': lo, 'ci_high': hi,
            'bootstrap_p_approx': p, 'block_days': b, 'status': status})
    return pd.DataFrame(out).sort_values('site') if out else pd.DataFrame()

def residual_acf(predictions, pollutant, model):
    """ACF of site-level out-of-time prediction errors from stored test rows."""
    subset = predictions.loc[(predictions['pollutant_key'] == pollutant) &
                             (predictions['model'] == model)].copy()
    if not {'target', 'prediction', 'site', 'dt_utc'}.issubset(subset.columns):
        return pd.DataFrame()
    subset['error'] = pd.to_numeric(subset['target'], errors='coerce') - pd.to_numeric(subset['prediction'], errors='coerce')
    parts = []
    for site, f in subset.groupby('site'):
        ac = hourly_autocorrelation(f, 'error')
        ac['site'] = site
        parts.append(ac)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
