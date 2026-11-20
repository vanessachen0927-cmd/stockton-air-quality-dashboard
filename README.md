# Stockton Backyard Air Quality — Research and ML Dashboard

Streamlit + Pandas + Plotly + scikit-learn (saved Gradient Boosting models) + optional PostgreSQL ingestion, Docker, and GitHub Actions.

## Privacy first

This **shareable copy** removes the original `Latitude` and `Longitude` columns from the bundled CSV. The site map is disabled when coordinates are absent. The PostgreSQL table does not store coordinates. No private API credentials are included. **Confirm approval to publish the observations and model artifacts before putting the repository online**: site-labeled pollution traces and timestamps may still be sensitive research data. The private original source must remain outside the public repository.

## Run locally (no Docker required)

```bash
cd stockton_dashboard
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501. Dashboard defaults to **sanitized CSV**. Existing trained models are in `models/`. The `ML predictions` tab creates real model predictions, and `model_comparison.csv` / `test_predictions.csv` contain the earlier held-out evaluation.

## Run PostgreSQL ingestion and dashboard in Docker

Install Docker Desktop first. Set a private local password:

```bash
cp .env.example .env
# edit POSTGRES_PASSWORD in .env
# start only the database first
docker compose up -d db
# load data (safe to rerun: upsert by timestamp and site)
docker compose --profile ingest run --rm ingest
# start Streamlit using PostgreSQL
docker compose up -d dashboard
```

Open http://localhost:8501. `DATABASE_URL` determines the dashboard's source. If unset, the original sanitized CSV is used. Run `docker compose down` to stop, or `docker compose down -v` to **irreversibly delete** the database volume.

Note: `POSTGRES_PASSWORD` defaults to a demonstration value if `.env` is omitted. Never expose the database to the internet or use that default in a real deployment.

## Tests and CI

```bash
python -m pip install pytest
python -m pytest -q
```

GitHub Actions runs the tests on every push/PR. Database integration against a running PostgreSQL instance is not covered by these lightweight unit tests; verify ingestion with the Docker commands above.

## Deploy using Streamlit Community Cloud

1. Obtain dataset-publication approval. This distribution contains **no exact residential coordinates**, but still has site/time/pollutant observations.
2. Create a GitHub repository containing the contents of `stockton_dashboard/`, including `models/` and `data/`, but never `.env` or the original raw geocoded file.
3. At https://share.streamlit.io deploy `app.py` from the main branch using Python 3.12 and the provided requirements. `DATABASE_URL` is unnecessary: CSV fallback works.
4. Review access controls before sharing with a professor. Free hosted apps may sleep after inactivity.

The cloud deploy uses CSV, **not** the Docker database. Docker/PostgreSQL demonstrates an optional production-like local ETL path; a managed PostgreSQL service is required for a persistent cloud database.

## Scientific considerations

- Original timestamps end in `Z` (UTC), even though the field is `datetime_ca`. Verify how the collection system encoded time.
- Ozone model accepts CARB in **ppm**, internally converts to **ppb**; PM2.5 remains **µg/m³**.
- Models use site identity, not spatial coordinates. Site effects may reflect sensors, not actual geographic causation.
- The prior test results apply to held-out **future time at known sites**, not new unmonitored backyards.
- Model scores and test predictions are **historical** and are not automatically recalculated by ingestion.

## Project layout

- `app.py`: Streamlit pages, charts, inference
- `predictor.py`: saved model loading and feature engineering
- `train_models.py`: model retraining script
- `ingest.py`: validated idempotent import into PostgreSQL
- `data_access.py`: DB vs CSV source selection
- `compose.yaml`: local PostgreSQL + ingestion + dashboard
- `.github/workflows/ci.yml`: automated tests
