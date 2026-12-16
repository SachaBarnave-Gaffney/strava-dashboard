"""Streamlit dashboard: run with `streamlit run app.py`."""

from __future__ import annotations

import os
from datetime import date, timedelta

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from stravadash import charts, demo, ml
from stravadash import metrics as m
from stravadash.client import (
    DEFAULT_CACHE,
    StravaClient,
    StravaCredentials,
    StravaError,
    load_cache,
    merge_activities,
    save_cache,
)
from stravadash.sync import latest_timestamp

st.set_page_config(page_title="Training dashboard", page_icon="🏃", layout="wide")
load_dotenv()

# On Streamlit Community Cloud, credentials come from st.secrets instead of .env.
try:
    for key in ("STRAVA_CLIENT_ID", "STRAVA_CLIENT_SECRET", "STRAVA_REFRESH_TOKEN"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except FileNotFoundError:
    pass

HAS_CREDS = all(os.getenv(k) for k in ("STRAVA_CLIENT_ID", "STRAVA_CLIENT_SECRET", "STRAVA_REFRESH_TOKEN"))


@st.cache_data(show_spinner=False)
def load_demo() -> pd.DataFrame:
    return m.to_dataframe(demo.generate(weeks=104, end=date.today()))


@st.cache_data(show_spinner=False)
def load_mine(_mtime: float) -> pd.DataFrame:  # mtime busts the cache after a sync
    return m.to_dataframe(load_cache())


def sync() -> int:
    client = StravaClient(StravaCredentials.from_env())
    cached = load_cache()
    new = client.activities(after=latest_timestamp(cached))
    save_cache(merge_activities(cached, new))
    return len(new)


# --- sidebar -----------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    sources = ["Demo data", "My data"]
    source = st.radio("Data source", sources, index=1 if DEFAULT_CACHE.exists() else 0)

    if source == "My data":
        if HAS_CREDS and st.button("Sync with Strava", width="stretch"):
            with st.spinner("Downloading activities…"):
                try:
                    st.success(f"Fetched {sync()} new activities")
                except StravaError as e:
                    st.error(str(e))
        if not DEFAULT_CACHE.exists():
            st.info("No local data yet. Follow the README to connect Strava or import Apple Health walks. "
                    "Showing demo data meanwhile.")
            source = "Demo data"
        elif not HAS_CREDS:
            st.caption("Add Strava credentials to `.env` to enable syncing.")

    df_all = load_mine(DEFAULT_CACHE.stat().st_mtime) if source == "My data" else load_demo()
    if df_all.empty:
        st.warning("No activities found.")
        st.stop()

    sport_options = sorted(df_all.sport.dropna().unique())
    default_sports = ["Run"] if "Run" in sport_options else sport_options[:1]
    sports = st.multiselect("Sports", sport_options, default=default_sports)

    first, last = df_all.date.min().date(), df_all.date.max().date()
    default_start = max(first, last - timedelta(days=365))
    picked = st.date_input("Date range", (default_start, last), min_value=first, max_value=last)
    start, end = (picked if isinstance(picked, tuple) and len(picked) == 2 else (default_start, last))

    st.subheader("Heart rate")
    hr_max = st.number_input("Max HR (bpm)", 150, 220, 195)
    hr_rest = st.number_input("Resting HR (bpm)", 30, 90, 50)

df = m.filter_activities(df_all, sports, start, end)

# --- header & KPIs -----------------------------------------------------------
st.title("Training dashboard")
st.caption(f"{source} · {', '.join(sports) or 'all sports'} · {start:%d %b %Y} – {end:%d %b %Y}")

if df.empty:
    st.warning("No activities match these filters.")
    st.stop()

tot = m.totals(df)
weekly = m.weekly_summary(df)
latest_week, change = m.week_over_week(weekly)
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Distance", f"{tot['distance_km']:,.0f} km")
k2.metric("Activities", f"{tot['activities']}")
k3.metric("Moving time", f"{tot['hours']:,.0f} h")
k4.metric("Average pace", f"{m.format_pace(tot['avg_pace'])} /km")
# Named by date: the latest week with activities is not always the current one.
k5.metric(f"Week of {weekly.week.iloc[-1]:%d %b}", f"{latest_week:.1f} km",
          None if change is None else f"{change:+.0f}% vs week before")

# --- charts --------------------------------------------------------------------
st.plotly_chart(charts.weekly_distance(weekly), width="stretch")

left, right = st.columns(2)
left.plotly_chart(charts.pace_trend(df), width="stretch")
right.plotly_chart(charts.hr_zones(m.hr_zone_minutes(df, hr_max)), width="stretch")

# Compute on the full history, then cut: otherwise the 42-day average would restart at the chosen start date.
load = m.training_load(m.filter_activities(df_all, sports, end=end), hr_rest, hr_max, until=pd.Timestamp(end))
load = load[load.date >= pd.Timestamp(start)]
st.plotly_chart(charts.fitness_fatigue(load), width="stretch")
st.plotly_chart(charts.form(load), width="stretch")

if (df.sport == "Run").any():
    left, right = st.columns([2, 3])
    with left:
        st.subheader("Race predictor")
        preds = m.race_predictions(df, today=pd.Timestamp(end))
        if preds.empty:
            st.caption("Needs at least one run of 3 km+ in the last 90 days.")
        else:
            st.dataframe(preds[["race", "time", "pace", "based_on"]], hide_index=True,
                         width="stretch",
                         column_config={"pace": "pace /km", "based_on": "based on"})
else:
    right = st.container()      # no race times from walks or rides: use the full width
with right:
    st.subheader("Recent activities")
    recent = df.sort_values("date", ascending=False).head(10).assign(
        pace=lambda d: d.pace.map(m.format_pace),
        time=lambda d: (d.moving_min * 60).map(m.format_duration),
    )
    st.dataframe(recent[["date", "name", "distance_km", "time", "pace", "avg_hr", "elev_m"]],
                 hide_index=True, width="stretch", column_config={
                     "date": st.column_config.DatetimeColumn("date", format="DD MMM YYYY"),
                     "distance_km": st.column_config.NumberColumn("km", format="%.1f"),
                     "avg_hr": st.column_config.NumberColumn("avg HR", format="%.0f"),
                     "elev_m": st.column_config.NumberColumn("elev m", format="%.0f"),
                 })

@st.cache_data(show_spinner=False)
def run_ml(activities: pd.DataFrame, hr_rest: float, hr_max: float, source: str, sport: str):
    try:
        return ml.evaluate(activities, hr_rest, hr_max, n_boot=1000, source=source, sport=sport), None
    except ValueError as e:
        return None, str(e)


ml_sport = "Walk" if "Walk" in sports and "Run" not in sports else "Run"
st.subheader(f"Can training history predict how efficient a {ml_sport.lower()} will be?")
st.caption(f"Predicts each {ml_sport.lower()}'s aerobic efficiency (metres per heartbeat) from the training before it "
           "and the session's own pace, distance and climbing. "
           "Models are trained on earlier sessions and scored on the most recent 25 % they never saw.")
with st.spinner("Training models…"):
    res, err = run_ml(df_all, hr_rest, hr_max, source, ml_sport)
if err:
    st.info(err)
else:
    if source == "Demo data":
        st.warning("Demo data is synthetic, so these scores only show the method works. "
                   "Switch to your own data for real results.")
    st.markdown(f"**{res.headline()}**")
    st.caption(res.decomposition())
    left, right = st.columns(2)
    left.plotly_chart(charts.model_comparison(res.holdout, res.best_model), width="stretch")
    right.plotly_chart(charts.prediction_trace(res.predictions, res.best_model), width="stretch")
    table = res.holdout.merge(res.cv, on="model")[
        ["model", "mae_pct", "r2", "vs_banister_pct", "vs_baseline_pct", "cv_mae_pct", "cv_sd"]]
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "model": "model",
        "mae_pct": st.column_config.NumberColumn("hold-out MAE %", format="%.2f"),
        "r2": st.column_config.NumberColumn("R²", format="%.2f"),
        "vs_banister_pct": st.column_config.NumberColumn("vs Banister", format="%+.0f%%"),
        "vs_baseline_pct": st.column_config.NumberColumn("vs mean baseline", format="%+.0f%%"),
        "cv_mae_pct": st.column_config.NumberColumn("CV MAE %", format="%.2f"),
        "cv_sd": st.column_config.NumberColumn("CV sd", format="%.2f"),
    })

with st.expander("How the numbers are computed"):
    st.markdown("""
- **Training load** uses Banister's TRIMP: `minutes × HRR × 0.64 × e^(1.92 × HRR)`, where
  HRR = (avg HR − resting HR) / (max HR − resting HR). Activities without HR assume HRR = 0.6.
- **Fitness / fatigue** are exponentially weighted averages of daily load with 42-day and
  7-day time constants (the "performance management chart" model). **Form** is their difference.
- **Race predictor** applies Riegel's formula `T₂ = T₁ × (D₂ / D₁)^1.06` to every run of 3 km+
  in the last 90 days and keeps the best prediction.
- **HR zones** assign each activity's moving time to the zone of its average HR (% of max HR:
  <60, 60–70, 70–80, 80–90, >90). Per-second HR streams would be more precise.
- **Efficiency prediction** uses prior training load, recent efficiency, time of year, and the session's own
  distance, duration, pace and climbing. Pace is part of the definition of efficiency, so compare every
  model with "Pace only": training history helps only if it beats that. The fitted
  Banister model is `p0 + k1·fitness − k2·fatigue` with both time constants fitted by least squares.
  The best model is picked by 5-fold expanding-window cross-validation on the training period, then
  scored once on the held-out sessions; the 95 % interval comes from a paired bootstrap.
""")
