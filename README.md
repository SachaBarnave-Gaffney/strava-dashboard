# Strava Training Dashboard

[![CI](https://github.com/YOUR_GITHUB_USERNAME/strava-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_GITHUB_USERNAME/strava-dashboard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A personal running analytics dashboard built on the Strava API. It pulls my activities, turns them into
training metrics used by coaches (weekly volume, pace trend, heart-rate zones, fitness/fatigue/form,
race-time predictions) and shows them in an interactive web app.

**Live demo:** https://YOUR-APP.streamlit.app (runs on synthetic demo data, so no personal data is exposed)

![Dashboard screenshot](docs/screenshot.png)

## Features

- **Strava sync**: OAuth 2.0 refresh-token flow, paginated download, incremental updates, local JSON
  cache, and automatic back-off on rate limits (HTTP 429).
- **Weekly volume**: distance per ISO week with a 4-week rolling average; empty weeks are kept as zeros.
- **Pace trend**: every run plus a 30-day rolling average (y-axis inverted so up = faster).
- **Heart-rate zones**: time spent in Z1 to Z5 as a percentage of max HR.
- **Fitness / fatigue / form**: Banister TRIMP load per activity, 42-day and 7-day exponentially
  weighted averages, and their difference (the "performance management chart").
- **Race predictor**: best predicted 5K / 10K / half / marathon from the last 90 days using
  Riegel's formula, T₂ = T₁ · (D₂/D₁)^1.06.
- **Filters**: sport, date range, max/resting HR.
- **ML efficiency prediction**: predicts each run's aerobic efficiency (metres per heartbeat) from the
  training before it, and compares a fitted Banister impulse-response model with ridge regression, random
  forest and gradient boosting on held-out sessions (details below).
- **Demo mode**: deterministic synthetic data in the exact Strava API format, so the full pipeline
  runs without an account.

## Architecture

```
strava-dashboard/
├── app.py                  # Streamlit UI (sidebar filters, KPIs, charts, tables)
├── stravadash/
│   ├── client.py           # Strava API client: token refresh, pagination, retries, cache
│   ├── sync.py             # CLI: python -m stravadash.sync [--full]
│   ├── metrics.py          # pure, unit-tested metric functions (pandas)
│   ├── ml.py               # features, fitted Banister model, ML models, time-series evaluation
│   ├── charts.py           # Plotly figures
│   └── demo.py             # synthetic activity generator
├── scripts/get_token.py    # one-time OAuth helper -> writes refresh token to .env
├── tests/                  # pytest: metrics, API client (mocked HTTP), app smoke test
└── .github/workflows/ci.yml  # ruff + pytest on Python 3.11 and 3.12
```

Data flow: **Strava API → `client.py` → `data/activities.json` → `metrics.py` (pandas) → `charts.py` (Plotly) → `app.py` (Streamlit)**

The metric layer contains only pure functions with no I/O, so it can be tested in isolation. The client
is tested against a fake HTTP session, so no network or credentials are needed.

## Machine learning: can training history predict how a run will feel?

`python -m stravadash.ml` (or the last section of the dashboard) predicts the **aerobic efficiency** of each
run, i.e. metres covered per heartbeat, using only what was known before that run:

- training load before the day (fitness/fatigue at several time constants, 3/7/28-day load, rest days),
- recent efficiency (previous run, mean of the last 5),
- the run itself: distance, duration, pace, climbing per km, time of year.

**Models:** mean baseline, recent form, a **fitted Banister model** (`p0 + k1·fitness − k2·fatigue`, all five
parameters including both time constants fitted by least squares), ridge regression, random forest, gradient
boosting, and gradient boosting fed the Banister prediction.

**Evaluation (no look-ahead):** train on the first 75 % of runs, test once on the last 25 %. The best model is
chosen by 5-fold expanding-window cross-validation on the training period only, and a paired bootstrap gives a
95 % interval for its error reduction vs Banister. Results are written to `docs/ml_results.md`.

```bash
python -m stravadash.sync      # download your activities first
python -m stravadash.ml        # -> docs/ml_results.md
python -m stravadash.ml --demo # same pipeline on synthetic data (sanity check only)
```

> Demo-data scores are synthetic and only show that the pipeline works; see `docs/ml_results_demo.md`.

## Quick start (demo data)

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/strava-dashboard.git
cd strava-dashboard
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
```

## Use your own Strava data

1. Create an API application at <https://www.strava.com/settings/api>.
   Set **Authorization Callback Domain** to `localhost`.
2. `cp .env.example .env` and paste your **Client ID** and **Client Secret**.
3. `python scripts/get_token.py`: authorise in the browser, then paste the redirect URL.
   The refresh token is saved to `.env`.
4. `python -m stravadash.sync` downloads your activities to `data/activities.json`.
5. `streamlit run app.py` and choose **My Strava data** in the sidebar (or click **Sync with Strava**).

`.env` and `data/*.json` are git-ignored, so your credentials and activities never get committed.

## Tests

```bash
pytest -q        # 40 tests
ruff check .
```

## Ideas / roadmap

- Per-second HR and pace streams (`/activities/{id}/streams`) for exact zone time, best efforts and
  grade-adjusted efficiency
- Heatmap of routes from activity polylines
- SQLite storage plus a scheduled sync (GitHub Actions cron)

## License

MIT
