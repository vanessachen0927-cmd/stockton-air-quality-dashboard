import sys
from pathlib import Path
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ingest import prepare
from predictor import make_features
from data_access import read_measurements


def test_prepare_deduplicates_and_never_exposes_coordinates():
    x=pd.DataFrame({
        'datetime_ca':['2025-07-15T14:00:00Z']*3,
        'site':['Site01','Site01','CARB'],
        'Latitude':[37.987]*3,'Longitude':[-121.3]*3,
        'O3_ppm':[.02,.03,.04],
        'PM25_ug_m3':[10,11,12]})
    clean=prepare(x)
    assert len(clean)==2
    assert set(clean.columns)=={'observed_at','site','o3_ppm','pm25_ug_m3'}
    assert clean.loc[clean.site=='Site01','o3_ppm'].iloc[0]==.03


def test_features_are_cyclic_and_ordered():
    row=make_features(timestamp_utc='2025-07-15T14:00:00Z',site='Site01',carb=30)
    assert list(row.columns)==['carb','hour_sin','hour_cos','dow_sin','dow_cos','doy_sin','doy_cos','year','site']
    assert row.loc[0,'year']==2025
    assert row.loc[0,'site']=='Site01'
    assert row.loc[0,'carb']==30


def test_csv_fallback(monkeypatch,tmp_path):
    monkeypatch.delenv('DATABASE_URL',raising=False)
    p=tmp_path/'data.csv'
    p.write_text('site,O3_ppm\nSite01,0.03\n')
    assert read_measurements(p).loc[0,'site']=='Site01'


def test_invalid_pollutant_input():
    from predictor import predict
    with pytest.raises(ValueError):
        predict('O3_ppm','Site01',-0.001,'2025-07-15T14:00:00Z')
