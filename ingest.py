"""Idempotent CSV to PostgreSQL ingestion. No private geographic coordinates are retained."""
import argparse
import os
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, text

SCHEMA = """
CREATE TABLE IF NOT EXISTS air_measurements (
    observed_at TIMESTAMPTZ NOT NULL,
    site TEXT NOT NULL,
    o3_ppm DOUBLE PRECISION,
    pm25_ug_m3 DOUBLE PRECISION,
    PRIMARY KEY (observed_at, site)
);
CREATE INDEX IF NOT EXISTS idx_air_measurements_site_time
    ON air_measurements (site, observed_at);
"""
UPSERT = text("""
INSERT INTO air_measurements (observed_at, site, o3_ppm, pm25_ug_m3)
VALUES (:observed_at, :site, :o3_ppm, :pm25_ug_m3)
ON CONFLICT (observed_at, site) DO UPDATE
SET o3_ppm = EXCLUDED.o3_ppm, pm25_ug_m3 = EXCLUDED.pm25_ug_m3
""")


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    fields = ['datetime_ca','site','O3_ppm','PM25_ug_m3']
    absent = set(fields) - set(raw.columns)
    if absent:
        raise ValueError(f'Missing columns: {sorted(absent)}')
    frame = raw[fields].copy()
    frame['observed_at'] = pd.to_datetime(frame['datetime_ca'], utc=True, errors='coerce')
    frame['site'] = frame['site'].astype('string').str.strip()
    allowed = {'CARB'} | {f'Site{i:02}' for i in range(1,11)}
    frame = frame.loc[frame.observed_at.notna() & frame.site.isin(allowed)].copy()
    for key in ['O3_ppm','PM25_ug_m3']:
        frame[key] = pd.to_numeric(frame[key], errors='coerce')
        frame.loc[frame[key] < 0, key] = float('nan')
    frame = frame.drop_duplicates(['observed_at','site'], keep='last')
    frame = frame.rename(columns={'O3_ppm':'o3_ppm','PM25_ug_m3':'pm25_ug_m3'})
    return frame[['observed_at','site','o3_ppm','pm25_ug_m3']]


def ingest(source: str, database_url: str, batch_size: int = 2000):
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    frame = prepare(pd.read_csv(source))
    engine = create_engine(database_url, pool_pre_ping=True)
    with engine.begin() as conn:
        for statement in SCHEMA.split(';'):
            if statement.strip():
                conn.execute(text(statement))
        for start in range(0,len(frame),batch_size):
            block = frame.iloc[start:start+batch_size]
            records = [
                {'observed_at':row.observed_at.to_pydatetime(), 'site':str(row.site),
                 'o3_ppm': None if pd.isna(row.o3_ppm) else float(row.o3_ppm),
                 'pm25_ug_m3':None if pd.isna(row.pm25_ug_m3) else float(row.pm25_ug_m3)}
                for row in block.itertuples(index=False)
            ]
            conn.execute(UPSERT, records)
    print(f'Upserted {len(frame):,} unique site/timestamp measurements without precise coordinates')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source',default=str(Path(__file__).parent/'data'/'All_data_combined_long_041226.csv'))
    p.add_argument('--database-url',default=os.getenv('DATABASE_URL'))
    p.add_argument('--batch-size',type=int,default=2000)
    a=p.parse_args()
    if not a.database_url:
        p.error('Provide --database-url or set DATABASE_URL')
    ingest(a.source,a.database_url,a.batch_size)
