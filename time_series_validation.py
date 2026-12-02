"""Reproducible chronological validation for contemporaneous backyard estimation.

All sites sharing a UTC timestamp remain in one partition. The shared cutoff
is determined before pollutant-specific missing-value filtering.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from predictor import FEATURES

def shared_cutoff(data):
    days = pd.to_datetime(data.loc[data.site != 'CARB', 'dt_utc'], utc=True).dt.floor('D').drop_duplicates().sort_values()
    if len(days) < 100:
        raise ValueError('At least 100 monitoring days required.')
    return days.iloc[min(int(len(days)*0.8), len(days)-1)]

def prepare_validation_data(data, pollutant):
    if pollutant not in ('O3_ppb', 'PM25_ug_m3'):
        raise ValueError('Unsupported pollutant')
    base = data[['dt_utc','site',pollutant]].copy()
    base['dt_utc'] = pd.to_datetime(base.dt_utc, utc=True)
    carb = base.loc[base.site=='CARB',['dt_utc',pollutant]].dropna().groupby('dt_utc')[pollutant].mean().sort_index()
    if carb.empty:
        raise ValueError('CARB data missing')
    features = pd.DataFrame({'dt_utc':carb.index,'carb':carb.to_numpy()})
    for h in (1,24):
        features[f'carb_lag_{h}h'] = carb.reindex(carb.index-pd.Timedelta(hours=h)).to_numpy()
    arr = np.vstack([carb.reindex(carb.index-pd.Timedelta(hours=h)).to_numpy() for h in range(6)])
    features['carb_rolling_6h'] = np.where(np.isfinite(arr).all(axis=0), arr.mean(axis=0), np.nan)
    yards = base.loc[base.site!='CARB'].merge(features,on='dt_utc',how='inner',validate='many_to_one')
    yards = yards.loc[yards[pollutant].notna() & yards.carb.notna()].copy()
    yards['target'] = yards[pollutant]
    t = yards.dt_utc.dt
    yards['year'] = t.year
    for key,values,period in [('hour',t.hour,24),('dow',t.dayofweek,7),('doy',t.dayofyear,365.25)]:
        yards[f'{key}_sin'] = np.sin(2*np.pi*values/period)
        yards[f'{key}_cos'] = np.cos(2*np.pi*values/period)
    return yards.sort_values('dt_utc').reset_index(drop=True)

def model_for(name):
    if name=='CARB direct':
        return None,['carb']
    cols = list(FEATURES)
    if name=='GB + lagged CARB':
        cols += ['carb_lag_1h','carb_lag_24h','carb_rolling_6h']
    pre = ColumnTransformer([
        ('num',SimpleImputer(strategy='median'),[c for c in cols if c!='site']),
        ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['site'])
    ])
    model = Ridge(alpha=10.) if name=='Ridge' else HistGradientBoostingRegressor(
        max_iter=170,max_leaf_nodes=15,learning_rate=.07,l2_regularization=8,
        min_samples_leaf=70,random_state=42,early_stopping=False)
    return Pipeline([('pre',pre),('model',model)]),cols

def validation_windows(cutoff, n_folds=3, window_days=45, gap_hours=24):
    gap = pd.Timedelta(hours=int(gap_hours))
    width = pd.Timedelta(days=int(window_days))
    windows=[]
    for i in range(n_folds,0,-1):
        end=cutoff-(i-1)*width
        start=end-width
        windows.append((f'CV {n_folds-i+1}',start-gap,start,end))
    windows.append(('Final holdout',cutoff-gap,cutoff,None))
    return windows

def evaluate(data,pollutant,cutoff=None,gap_hours=24,n_folds=3,window_days=45,include_lags=True):
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else shared_cutoff(data)
    cutoff = cutoff.tz_localize('UTC') if cutoff.tzinfo is None else cutoff.tz_convert('UTC')
    frame=prepare_validation_data(data,pollutant)
    models=['CARB direct','Ridge','Gradient Boosting']
    if include_lags:
        models.append('GB + lagged CARB')
    scores,errors=[],[]
    for fold,train_end,test_start,test_end in validation_windows(cutoff,n_folds,window_days,gap_hours):
        train=frame.loc[frame.dt_utc<train_end].copy()
        test=frame.loc[frame.dt_utc>=test_start].copy()
        if test_end is not None:
            test=test.loc[test.dt_utc<test_end]
        if len(train)<500 or len(test)<100:
            continue
        test=test.loc[test.site.isin(train.site.unique())].copy()
        if len(test)<100:
            continue
        for name in models:
            model,features=model_for(name)
            if model is None:
                pred=test.carb.to_numpy()
                train_pred=train.carb.to_numpy()
            else:
                model.fit(train[features],train.target)
                pred=model.predict(test[features])
                train_pred=model.predict(train[features])
            y=test.target.to_numpy()
            scores.append({'pollutant':pollutant,'fold':fold,'model':name,
                'cutoff_utc':cutoff.isoformat(),'gap_hours':int(gap_hours),
                'train_end_exclusive':train_end.isoformat(),
                'test_start':test_start.isoformat(),
                'test_end_exclusive':test_end.isoformat() if test_end is not None else 'dataset end',
                'train_rows':len(train),'test_rows':len(test),
                'train_R2':r2_score(train.target,train_pred),
                'train_MAE':mean_absolute_error(train.target,train_pred),
                'test_R2':r2_score(y,pred),'test_MAE':mean_absolute_error(y,pred),
                'test_RMSE':np.sqrt(mean_squared_error(y,pred))})
            detail=test[['dt_utc','site']].copy()
            detail['pollutant']=pollutant
            detail['fold']=fold
            detail['model']=name
            detail['residual']=y-pred
            errors.append(detail)
    return pd.DataFrame(scores),pd.concat(errors,ignore_index=True) if errors else pd.DataFrame()
