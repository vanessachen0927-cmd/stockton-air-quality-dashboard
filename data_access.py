"""Read air quality observations from Postgres when configured, otherwise sanitized CSV."""
import os
from pathlib import Path
import pandas as pd


def database_enabled():
    return bool(os.getenv('DATABASE_URL', '').strip())


def read_measurements(csv_path: str | Path):
    if not database_enabled():
        return pd.read_csv(csv_path)
    from sqlalchemy import create_engine, text
    engine = create_engine(os.environ['DATABASE_URL'], pool_pre_ping=True)
    with engine.connect() as conn:
        data = pd.read_sql_query(text("""SELECT observed_at AS datetime_ca, site,
            o3_ppm AS "O3_ppm", pm25_ug_m3 AS "PM25_ug_m3" FROM air_measurements
            ORDER BY observed_at, site"""), conn)
    # No precise residential coordinates are stored in the database.
    return data
