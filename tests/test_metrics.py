import math

import pandas as pd
import pytest

from stravadash import demo
from stravadash import metrics as m


def act(id_, day, km, minutes, hr=None, sport="Run", name="Run"):
    return {"id": id_, "name": name, "sport_type": sport, "type": sport,
            "start_date_local": f"{day}T08:00:00Z", "distance": km * 1000,
            "moving_time": minutes * 60, "total_elevation_gain": 10.0,
            "average_heartrate": hr, "max_heartrate": None}


@pytest.fixture
def df():
    return m.to_dataframe([
        act(1, "2026-09-07", 10, 50, hr=150),   # Monday
        act(2, "2026-09-09", 5, 30, hr=140),
        act(3, "2026-09-21", 20, 110, hr=145),  # two weeks later (one empty week between)
        act(4, "2026-09-22", 40, 90, sport="Ride", name="Ride"),
    ])


# --- formatting --------------------------------------------------------------
def test_pace_basic():
    assert m.pace_min_per_km(10_000, 3000) == pytest.approx(5.0)


def test_pace_zero_distance_is_nan():
    assert math.isnan(m.pace_min_per_km(0, 600))


@pytest.mark.parametrize("pace, expected", [(5.0, "5:00"), (4.5, "4:30"), (5.999, "6:00"), (math.nan, "–")])
def test_format_pace(pace, expected):
    assert m.format_pace(pace) == expected


@pytest.mark.parametrize("secs, expected", [(59, "0:59"), (3600, "1:00:00"), (5025, "1:23:45")])
def test_format_duration(secs, expected):
    assert m.format_duration(secs) == expected


# --- dataframe -----------------------------------------------------------------
def test_to_dataframe_units_and_order(df):
    assert list(df.id) == [1, 2, 3, 4]
    first = df.iloc[0]
    assert first.distance_km == 10 and first.moving_min == 50
    assert first.pace == pytest.approx(5.0)
    assert first.speed_kmh == pytest.approx(12.0)


def test_to_dataframe_empty():
    assert m.to_dataframe([]).empty


def test_filter_by_sport_and_dates(df):
    assert set(m.filter_activities(df, ["Run"]).id) == {1, 2, 3}
    assert set(m.filter_activities(df, None, "2026-09-09", "2026-09-21").id) == {2, 3}


# --- weekly ----------------------------------------------------------------------
def test_weekly_summary_fills_empty_weeks(df):
    w = m.weekly_summary(m.filter_activities(df, ["Run"]))
    assert list(w.week.dt.strftime("%Y-%m-%d")) == ["2026-09-07", "2026-09-14", "2026-09-21"]
    assert list(w.distance_km) == [15, 0, 20]
    assert list(w.activities) == [2, 0, 1]
    assert w.long_km.iloc[0] == 10


def test_week_over_week(df):
    w = m.weekly_summary(m.filter_activities(df, ["Run"]))
    this, change = m.week_over_week(w)
    assert this == 20 and change is None  # previous week was 0 km -> no % change
    assert m.week_over_week(w.iloc[:2]) == (0.0, -100.0)


# --- load ---------------------------------------------------------------------------
def test_trimp_increases_with_intensity():
    easy = m.trimp(60, 130, hr_rest=50, hr_max=190)
    hard = m.trimp(60, 170, hr_rest=50, hr_max=190)
    assert 0 < easy < hard


def test_trimp_without_hr_uses_default():
    assert m.trimp(60, math.nan, 50, 190) == pytest.approx(60 * 0.6 * 0.64 * math.exp(1.92 * 0.6))


def test_trimp_clamps_hrr():
    assert m.trimp(60, 250, 50, 190) == m.trimp(60, 190, 50, 190)


def test_training_load_is_daily_and_extends_to_until(df):
    load = m.training_load(df, 50, 190, until=pd.Timestamp("2026-09-30"))
    assert load.date.iloc[0] == pd.Timestamp("2026-09-07")
    assert load.date.iloc[-1] == pd.Timestamp("2026-09-30")
    assert len(load) == 24
    assert (load.form == load.fitness - load.fatigue).all()
    # Both start at the first day's load; on the rest day after, fatigue decays faster.
    assert load.fatigue.iloc[0] == load.fitness.iloc[0]
    assert load.load.iloc[1] == 0
    assert load.fatigue.iloc[1] < load.fitness.iloc[1]


# --- zones & predictions ----------------------------------------------------------
def test_hr_zone_minutes():
    zdf = m.to_dataframe([act(1, "2026-09-01", 5, 30, hr=100),   # 50 % -> Z1
                          act(2, "2026-09-02", 5, 40, hr=130),   # 65 % -> Z2
                          act(3, "2026-09-03", 5, 20, hr=190),   # 95 % -> Z5
                          act(4, "2026-09-04", 5, 99)])          # no HR -> ignored
    zones = m.hr_zone_minutes(zdf, hr_max=200)
    assert list(zones) == [30, 40, 0, 0, 20]


def test_riegel_same_distance_is_identity():
    assert m.riegel(1200, 5, 5) == pytest.approx(1200)


def test_riegel_known_value():
    # 20:00 5K -> ~41:42 10K with exponent 1.06
    assert m.riegel(1200, 5, 10) == pytest.approx(1200 * 2 ** 1.06)


def test_race_predictions_use_best_recent_run(df):
    preds = m.race_predictions(m.filter_activities(df, ["Run"]), today=pd.Timestamp("2026-09-30"))
    assert list(preds.race) == list(m.RACE_DISTANCES_KM)
    five_k = preds.set_index("race").loc["5K"]
    # Best is the 10 km in 50:00 run (5:00/km) -> 5K ≈ 50 * 0.5^1.06 min
    assert five_k.seconds == pytest.approx(3000 * 0.5 ** 1.06)


def test_race_predictions_ignore_old_runs(df):
    assert m.race_predictions(df, today=pd.Timestamp("2027-06-01")).empty


def test_race_predictions_ignore_other_sports(df):
    today = pd.Timestamp("2026-09-30")          # df also holds a 40 km ride, far faster than any run
    runs_only = m.race_predictions(m.filter_activities(df, ["Run"]), today=today)
    pd.testing.assert_frame_equal(m.race_predictions(df, today=today), runs_only)
    walks = m.to_dataframe([act(9, "2026-09-20", 5, 60, hr=110, sport="Walk")])
    assert m.race_predictions(walks, today=today).empty


def test_totals(df):
    t = m.totals(m.filter_activities(df, ["Run"]))
    assert t["activities"] == 3 and t["distance_km"] == 35
    assert t["avg_pace"] == pytest.approx(190 / 35)


# --- demo data ---------------------------------------------------------------------
def test_demo_is_deterministic_and_plausible():
    a = demo.generate(weeks=12, end=pd.Timestamp("2026-10-01").date(), seed=1)
    b = demo.generate(weeks=12, end=pd.Timestamp("2026-10-01").date(), seed=1)
    assert a == b
    runs = m.filter_activities(m.to_dataframe(a), ["Run"])
    assert 25 <= len(runs) <= 60
    assert runs.pace.between(3.5, 7.5).all()
    assert runs.avg_hr.between(100, 195).all()
