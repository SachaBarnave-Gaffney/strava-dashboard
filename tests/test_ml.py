"""ML module tests: no look-ahead leakage, Banister fit recovers known dynamics, honest evaluation."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from stravadash import demo, ml
from stravadash import metrics as m


@pytest.fixture(scope="module")
def demo_df():
    return m.to_dataframe(demo.generate(weeks=40, end=date(2026, 11, 27), seed=3))


def test_features_use_only_the_past(demo_df):
    """Changing a later run must not change the features of any earlier run."""
    before = ml.build_dataset(demo_df)
    changed = demo_df.copy()
    last_run = changed[changed.sport == "Run"].index[-1]
    changed.loc[last_run, ["avg_hr", "moving_min"]] = [190, 300]
    after = ml.build_dataset(changed)
    pd.testing.assert_frame_equal(before[ml.FEATURES].iloc[:-1], after[ml.FEATURES].iloc[:-1])


def test_same_day_load_is_excluded(demo_df):
    data = ml.build_dataset(demo_df)
    load = ml.daily_load(demo_df.dropna(subset=["avg_hr"]), 50, 195)
    first = data.iloc[0]
    prior = load[load.index < first.date.normalize()]
    assert first.load_7d == pytest.approx(prior.iloc[-7:].sum())


def test_dataset_shape_and_target(demo_df):
    data = ml.build_dataset(demo_df)
    assert set(ml.FEATURES) <= set(data.columns)
    assert data[ml.FEATURES].notna().all().all()
    assert data.date.is_monotonic_increasing
    assert data.ef.between(0.8, 2.0).all()          # metres per heartbeat for runners


def test_banister_recovers_known_model():
    rng = np.random.default_rng(0)
    days = pd.date_range("2025-01-01", periods=400, freq="D")
    load = pd.Series(rng.uniform(0, 120, len(days)) * (rng.random(len(days)) < 0.6), index=days)
    true = [1.3, 0.0010, 0.0020, 40, 8]
    b = ml.Banister(load=load)
    day_idx = np.arange(30, 400, 2)
    y = b.predict_raw(day_idx, true)
    fit = ml.Banister().fit(day_idx, y, load)
    assert np.corrcoef(fit.predict(day_idx), y)[0, 1] > 0.999


def test_evaluate_is_chronological_and_complete(demo_df):
    res = ml.evaluate(demo_df, n_boot=200)
    assert list(res.holdout.model) == ml.MODEL_ORDER
    assert res.best_model in ml.MODEL_ORDER
    assert res.n_train + res.n_test == res.n_sessions
    assert res.predictions.date.min() > ml.build_dataset(demo_df).date.iloc[res.n_train - 1]
    lo, hi = res.improvement_ci
    assert lo <= hi
    assert res.holdout.set_index("model").loc["Banister (fitted)", "vs_banister_pct"] == 0
    assert "held-out sessions" in res.headline()
    assert "same inputs" in res.decomposition()


def test_load_only_models_see_only_load_features():
    assert set(ml.LOAD_FEATURES).isdisjoint(ml.CONTEXT_FEATURES)
    assert set(ml.LOAD_FEATURES) | set(ml.CONTEXT_FEATURES) == set(ml.FEATURES)
    assert not {"speed_m_min", "distance_km", "elev_per_km", "ef_last"} & set(ml.LOAD_FEATURES)


def test_too_little_data_raises(demo_df):
    with pytest.raises(ValueError, match="at least"):
        ml.evaluate(demo_df.iloc[:30])


def test_walks_are_evaluated_separately_from_runs(demo_df):
    """Relabel half the runs as walks: each sport must only see its own sessions."""
    mixed = demo_df.copy()
    runs = mixed.index[mixed.sport == "Run"]
    mixed.loc[runs[::2], "sport"] = "Walk"
    walks, rest = ml.build_dataset(mixed, sport="Walk"), ml.build_dataset(mixed, sport="Run")
    assert set(walks.date).isdisjoint(rest.date)
    res = ml.evaluate(mixed, n_boot=50, sport="Walk")
    assert res.n_sessions == len(walks)
    assert "walks with heart rate" in ml.to_markdown(res)
