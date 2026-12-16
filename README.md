# Strava Training Dashboard

[![CI](https://github.com/SachaBarnave-Gaffney/strava-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/SachaBarnave-Gaffney/strava-dashboard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A personal training dashboard for Strava activities and Apple Watch walks. It loads my activities, turns them into
training metrics used by coaches (weekly volume, pace trend, heart-rate zones, fitness/fatigue/form,
race-time predictions) and shows them in an interactive web app.

![Dashboard screenshot](docs/screenshot.png)

## Features

- **Strava sync**: OAuth 2.0 refresh-token flow, paginated download, incremental updates, local JSON
  cache, and automatic back-off on rate limits (HTTP 429).
- **Apple Health import**: reads walking workouts straight from the iPhone export zip, streaming the XML so
  that a 600 MB file needs about 40 MB of memory, and restoring the local time zone of each walk.
- **Weekly volume**: distance per ISO week with a 4-week rolling average; empty weeks are kept as zeros.
- **Pace trend**: every run plus a 30-day rolling average (y-axis inverted so up = faster).
- **Heart-rate zones**: time spent in Z1 to Z5 as a percentage of max HR.
- **Fitness / fatigue / form**: Banister TRIMP load per activity, 42-day and 7-day exponentially
  weighted averages, and their difference (the "performance management chart").
- **Race predictor**: best predicted 5K / 10K / half / marathon from the last 90 days using
  Riegel's formula, T₂ = T₁ · (D₂/D₁)^1.06. Runs only; hidden for other sports.
- **Filters**: sport, date range, max/resting HR.
- **ML efficiency prediction**: predicts each run's (or walk's) aerobic efficiency (metres per heartbeat) from the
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
│   ├── apple_health.py     # CLI: python -m stravadash.apple_health [export.zip]
│   ├── metrics.py          # pure, unit-tested metric functions (pandas)
│   ├── ml.py               # features, fitted Banister model, ML models, time-series evaluation
│   ├── charts.py           # Plotly figures
│   └── demo.py             # synthetic activity generator
├── scripts/get_token.py    # one-time OAuth helper -> writes refresh token to .env
├── tests/                  # pytest: metrics, ML, API client (mocked HTTP), Apple import, app smoke test
└── .github/workflows/ci.yml  # ruff + pytest on Python 3.11 and 3.12
```

Data flow: **Strava API → `client.py` (or Apple Health export → `apple_health.py`) → `data/activities.json` → `metrics.py` (pandas) → `charts.py` (Plotly) → `app.py` (Streamlit)**

The metric layer contains only pure functions with no I/O, so it can be tested in isolation. The client
is tested against a fake HTTP session, so no network or credentials are needed.

## Machine learning: can training history predict how efficient a run will be?

`python -m stravadash.ml` (or the last section of the dashboard) predicts the **aerobic efficiency** of each
run (or walk, with `--sport Walk`), i.e. metres covered per heartbeat, from:

- training load before the day (fitness/fatigue at several time constants, 3/7/28-day load, rest days),
- recent efficiency (previous run, mean of the last 5),
- the run itself: distance, duration, pace, climbing per km, time of year.

**Read the scores with care.** Efficiency is speed divided by heart rate, and the session's own speed is an input,
so the full models answer "how efficient will I be *at this pace*?", not "how will my next run go?". Two checks
keep this honest: the **pace only** benchmark (training history helps only if a model beats it) and the **load only**
models, which see nothing but training load from before that day.

**Models:** mean baseline, recent form, pace only, a **fitted Banister model** (`p0 + k1·fitness − k2·fatigue`, all five
parameters including both time constants fitted by least squares), ridge regression, random forest, gradient
boosting, and gradient boosting fed the Banister prediction.

**Evaluation (no look-ahead):** train on the first 75 % of sessions, test once on the last 25 %. The best model is
chosen by 5-fold expanding-window cross-validation on the training period only, and a paired bootstrap gives a
95 % interval for its error reduction vs Banister. Results are written to `docs/ml_results.md`.

```bash
python -m stravadash.sync      # download your activities first
python -m stravadash.ml        # -> docs/ml_results.md
python -m stravadash.ml --sport Walk  # walks instead of runs
python -m stravadash.ml --demo # same pipeline on synthetic data (sanity check only)
```

> Demo-data scores are synthetic and only show that the pipeline works; see `docs/ml_results_demo.md`.

## Quick start (demo data)

```bash
git clone https://github.com/SachaBarnave-Gaffney/strava-dashboard.git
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
5. `streamlit run app.py` and choose **My data** in the sidebar (or click **Sync with Strava**).

## Use your Apple Watch walks

1. On the iPhone: **Health → profile picture → Export All Health Data**. Save the file as `data/export.zip`.
2. `python -m stravadash.apple_health` adds your walks to `data/activities.json`, next to any Strava activities.
   Running it again with a newer export updates them without duplicates.
3. `streamlit run app.py`, choose **My data** and select **Walk**.

If Strava also records your walks, they will appear twice: the two sources are not matched.

`.env`, everything in `data/` and your own `docs/ml_results.*` are git-ignored, so your credentials, activities,
health export and personal scores never get committed.

## Tests

```bash
pytest -q
ruff check .
```

## Ideas / roadmap

- Per-second HR and pace streams (`/activities/{id}/streams`) for exact zone time, best efforts and
  grade-adjusted efficiency
- Heatmap of routes from activity polylines
- SQLite storage plus a scheduled sync (GitHub Actions cron)

## Credits

Coded with the help of [Claude Code](https://claude.com/claude-code).

## License

MIT
