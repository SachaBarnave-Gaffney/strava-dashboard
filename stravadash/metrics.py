"""Pure functions that turn raw Strava activities into training metrics.

Everything here is side-effect free so it is easy to unit-test.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

RACE_DISTANCES_KM = {"5K": 5.0, "10K": 10.0, "Half marathon": 21.0975, "Marathon": 42.195}
RIEGEL_EXPONENT = 1.06
ZONE_BOUNDS = (0.60, 0.70, 0.80, 0.90)  # fraction of max HR between Z1|Z2|Z3|Z4|Z5
ZONE_LABELS = ("Z1 Recovery", "Z2 Endurance", "Z3 Tempo", "Z4 Threshold", "Z5 VO2max")


# --- formatting -----------------------------------------------------------
def pace_min_per_km(distance_m: float, moving_s: float) -> float:
    """Average pace in minutes per km (NaN if distance is 0)."""
    if not distance_m or distance_m <= 0:
        return math.nan
    return (moving_s / 60) / (distance_m / 1000)


def format_pace(minutes_per_km: float) -> str:
    if minutes_per_km is None or math.isnan(minutes_per_km):
        return "–"
    total = round(minutes_per_km * 60)
    return f"{total // 60}:{total % 60:02d}"


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


# --- dataframe ------------------------------------------------------------
def to_dataframe(activities: list[dict]) -> pd.DataFrame:
    """Normalise raw API activities into a tidy DataFrame (one row per activity)."""
    cols = ["id", "name", "sport", "date", "distance_km", "moving_min", "elev_m",
            "avg_hr", "max_hr", "pace", "speed_kmh"]
    if not activities:
        return pd.DataFrame(columns=cols)
    raw = pd.DataFrame(activities)
    df = pd.DataFrame({
        "id": raw["id"],
        "name": raw.get("name", ""),
        "sport": raw.get("sport_type", raw.get("type")).fillna(raw.get("type")),
        "date": pd.to_datetime(raw["start_date_local"]).dt.tz_localize(None),
        "distance_km": raw["distance"].astype(float) / 1000,
        "moving_min": raw["moving_time"].astype(float) / 60,
        "elev_m": raw.get("total_elevation_gain", 0.0),
        "avg_hr": pd.to_numeric(raw.get("average_heartrate"), errors="coerce"),
        "max_hr": pd.to_numeric(raw.get("max_heartrate"), errors="coerce"),
    })
    df["pace"] = [pace_min_per_km(km * 1000, mins * 60)
                  for km, mins in zip(df.distance_km, df.moving_min, strict=True)]
    df["speed_kmh"] = df.distance_km / (df.moving_min / 60)
    return df.sort_values("date").reset_index(drop=True)[cols]


def filter_activities(df: pd.DataFrame, sports=None, start=None, end=None) -> pd.DataFrame:
    out = df
    if sports:
        out = out[out.sport.isin(sports)]
    if start is not None:
        out = out[out.date >= pd.Timestamp(start)]
    if end is not None:
        out = out[out.date < pd.Timestamp(end) + pd.Timedelta(days=1)]
    return out


# --- volume ---------------------------------------------------------------
def weekly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Distance, time, count and long run per ISO week (Monday start). Empty weeks = 0."""
    if df.empty:
        return pd.DataFrame(columns=["week", "distance_km", "hours", "activities", "long_km"])
    week = df.date.dt.to_period("W-SUN").dt.start_time
    g = df.groupby(week).agg(distance_km=("distance_km", "sum"), hours=("moving_min", "sum"),
                             activities=("id", "count"), long_km=("distance_km", "max"))
    g["hours"] = g["hours"] / 60
    full = pd.date_range(g.index.min(), g.index.max(), freq="W-MON")
    g = g.reindex(full, fill_value=0)
    g.index.name = "week"
    return g.reset_index()


def week_over_week(weekly: pd.DataFrame) -> tuple[float, float | None]:
    """(km in the latest week, change vs the week before in %, or None if that week was empty)."""
    if weekly.empty:
        return 0.0, None
    this = float(weekly.distance_km.iloc[-1])
    prev = float(weekly.distance_km.iloc[-2]) if len(weekly) > 1 else 0.0
    change = (this - prev) / prev * 100 if prev else None
    return this, change


# --- training load ----------------------------------------------------------
def trimp(moving_min: float, avg_hr: float, hr_rest: float, hr_max: float) -> float:
    """Banister TRIMP. Without heart-rate data, assume moderate effort (HRR = 0.6)."""
    if avg_hr is None or (isinstance(avg_hr, float) and math.isnan(avg_hr)):
        hrr = 0.6
    else:
        hrr = (avg_hr - hr_rest) / (hr_max - hr_rest)
    hrr = min(max(hrr, 0.0), 1.0)
    return moving_min * hrr * 0.64 * math.exp(1.92 * hrr)


def training_load(df: pd.DataFrame, hr_rest: float, hr_max: float,
                  until: pd.Timestamp | None = None) -> pd.DataFrame:
    """Daily load with fitness (CTL, 42-day EWMA), fatigue (ATL, 7-day) and form (TSB)."""
    if df.empty:
        return pd.DataFrame(columns=["date", "load", "fitness", "fatigue", "form"])
    loads = df.apply(lambda r: trimp(r.moving_min, r.avg_hr, hr_rest, hr_max), axis=1)
    daily = loads.groupby(df.date.dt.normalize()).sum()
    end = max(daily.index.max(), pd.Timestamp(until).normalize() if until is not None else daily.index.max())
    daily = daily.reindex(pd.date_range(daily.index.min(), end, freq="D"), fill_value=0.0)
    out = pd.DataFrame({"load": daily})
    out["fitness"] = daily.ewm(alpha=1 / 42, adjust=False).mean()
    out["fatigue"] = daily.ewm(alpha=1 / 7, adjust=False).mean()
    out["form"] = out.fitness - out.fatigue
    out.index.name = "date"
    return out.reset_index()


# --- heart rate --------------------------------------------------------------
def hr_zone_minutes(df: pd.DataFrame, hr_max: float) -> pd.Series:
    """Minutes per HR zone, assigning each activity's moving time to its average-HR zone."""
    hr = df.dropna(subset=["avg_hr"])
    idx = np.digitize(hr.avg_hr / hr_max, ZONE_BOUNDS)
    minutes = pd.Series(hr.moving_min.values).groupby(idx).sum()
    return pd.Series([float(minutes.get(i, 0.0)) for i in range(5)], index=list(ZONE_LABELS))


# --- race predictor ----------------------------------------------------------
def riegel(time_s: float, from_km: float, to_km: float, exponent: float = RIEGEL_EXPONENT) -> float:
    """Predict a time over `to_km` from a performance over `from_km` (Riegel, 1977)."""
    return time_s * (to_km / from_km) ** exponent


def race_predictions(df: pd.DataFrame, lookback_days: int = 90, min_km: float = 3.0,
                     today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Best predicted time for each race distance from recent runs of at least `min_km`.

    Other sports are ignored: a bike ride or a walk says nothing about race pace.
    """
    df = df[df.sport == "Run"]
    today = pd.Timestamp(today) if today is not None else df.date.max()
    recent = df[(df.date > today - pd.Timedelta(days=lookback_days)) & (df.distance_km >= min_km)]
    rows = []
    for race, km in RACE_DISTANCES_KM.items():
        if recent.empty:
            break
        preds = riegel(recent.moving_min * 60, recent.distance_km, km)  # vectorised over runs
        best = recent.loc[preds.idxmin()]
        secs = float(preds.min())
        rows.append({"race": race, "time": format_duration(secs), "seconds": secs,
                     "pace": format_pace(secs / 60 / km),
                     "based_on": f"{best['name']} ({best.date:%d %b}, {best.distance_km:.1f} km)"})
    return pd.DataFrame(rows, columns=["race", "time", "seconds", "pace", "based_on"])


# --- headline numbers ---------------------------------------------------------
def totals(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"activities": 0, "distance_km": 0.0, "hours": 0.0, "elev_m": 0.0, "avg_pace": math.nan}
    return {
        "activities": int(len(df)),
        "distance_km": float(df.distance_km.sum()),
        "hours": float(df.moving_min.sum() / 60),
        "elev_m": float(df.elev_m.sum()),
        "avg_pace": pace_min_per_km(df.distance_km.sum() * 1000, df.moving_min.sum() * 60),
    }
