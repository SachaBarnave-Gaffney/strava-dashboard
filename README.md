# Strava Training Dashboard

[![CI](https://github.com/SachaBarnave-Gaffney/strava-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/SachaBarnave-Gaffney/strava-dashboard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**[Live demo](https://strava-dashboard-brxwebtykxcm9fdjzipfbn.streamlit.app/)** (synthetic data, no account needed)

A training dashboard for Strava activities and Apple Watch walks, built to answer one question:
**can my recent training predict how efficient my next session will be?**

## Result: not on my walks

Efficiency is metres covered per heartbeat. I trained on 108 of my Apple Watch walks and tested on the 37 that came
after them:

| What the model knows | Error on later walks |
|---|---|
| Only the walk's own pace | **7.3%** |
| Pace, distance, climbing, season and training history (best such model) | 7.4% |
| Only past training load (best such model) | 14.8% |
| Nothing: always predict the average | 15.5% |

Past training alone is barely better than guessing the average, and adding it to pace does not help. Pace does well
partly by construction, because efficiency is speed divided by heart rate.

This is one person and a small test set, and everyday walks are not structured training. The same question on runs
is still open: the repository only includes synthetic runs.

![Dashboard on synthetic demo data](docs/screenshot.png)

## Quick start (demo data)

```bash
git clone https://github.com/SachaBarnave-Gaffney/strava-dashboard.git
cd strava-dashboard
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
```

## Features

- **Training metrics**: weekly distance, pace trend, heart-rate zones, fitness / fatigue / form, and race-time
  predictions for runs, with sport and date filters.
- **Apple Health import**: streams the export, so a 600 MB file needs about 40 MB of memory, and restores the local
  time zone of each walk.
- **Strava sync**: OAuth 2.0, pagination, incremental updates and back-off on rate limits. Tested against simulated
  API responses.
- **Model comparison**: 12 models and baselines, scored on sessions later than any they were trained on.
- **Demo mode**: synthetic activities in the Strava format, so everything runs without an account.

## How the prediction is tested

- **Inputs:** training load from before that day, recent efficiency, time of year, and the session's own distance,
  duration, pace and climbing. The full models therefore answer "how efficient will I be *at this pace*?".
- **Models:** simple baselines, a Banister fitness/fatigue model with all five parameters fitted, ridge regression,
  random forest and gradient boosting. Some see only training load, to isolate what history adds.
- **No look-ahead:** train on the first 75% of sessions and test on the last 25%. The best model is chosen by
  5-fold expanding-window cross-validation inside the training period.
- **Uncertainty:** a paired bootstrap gives a 95% interval for the improvement over Banister.

```bash
python -m stravadash.ml --demo         # synthetic runs, see docs/ml_results_demo.md
python -m stravadash.ml --sport Walk   # your own walks
python -m stravadash.ml                # your own runs
```

## Use your own data

**Apple Watch walks**

1. On the iPhone: **Health → profile picture → Export All Health Data**. Save the file as `data/export.zip`.
2. Run `python -m stravadash.apple_health`. Running it again with a newer export does not create duplicates.

**Strava**

1. Create an API application at <https://www.strava.com/settings/api>, with **Authorization Callback Domain** set to
   `localhost`.
2. `cp .env.example .env` and paste your **Client ID** and **Client Secret**.
3. Run `python scripts/get_token.py`, authorise in the browser and paste the redirect URL.
4. Run `python -m stravadash.sync`.

Then run `streamlit run app.py` and choose **My data**. Walks recorded by both Strava and the Apple Watch appear
twice. Credentials, activities, health exports and personal scores are git-ignored.

## Code

```
app.py                   Streamlit page
stravadash/
├── client.py, sync.py   Strava download and local cache
├── apple_health.py      Apple Health import
├── metrics.py           training metrics (pure functions)
├── ml.py                features, models and evaluation
├── charts.py            Plotly figures
└── demo.py              synthetic activities
tests/                   pytest, run with ruff on Python 3.11 and 3.12 in CI
```

Run the checks with `pytest -q` and `ruff check .`.

## Next steps

- Per-second heart rate, for exact zone times
- Importing cycling and strength workouts from Apple Health

## Credits

Coded with the help of [Claude Code](https://claude.com/claude-code). [MIT License](LICENSE).
