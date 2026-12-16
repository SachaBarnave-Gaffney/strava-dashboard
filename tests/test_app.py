"""Smoke test: the whole Streamlit app renders on demo data without errors."""

from datetime import date, timedelta

from streamlit.testing.v1 import AppTest


def demo_app() -> AppTest:
    """The app on demo data, even on a machine that has personal data in data/activities.json."""
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    return at.radio[0].set_value("Demo data").run()


def subheaders(at: AppTest) -> list[str]:
    return [s.value for s in at.subheader]


def test_app_renders_demo_data():
    at = demo_app()
    assert not at.exception
    assert at.title[0].value == "Training dashboard"
    assert len(at.metric) == 5
    assert at.metric[0].label == "Distance"
    assert "Race predictor" in subheaders(at)


def test_changing_sport_filter_rerenders():
    at = demo_app()
    at.multiselect[0].set_value(["Ride"]).run()
    assert not at.exception
    assert "Ride" in at.caption[0].value
    assert "Race predictor" not in subheaders(at)      # race times only make sense for runs


def test_changing_dates_changes_distance_and_count():
    at = demo_app()
    before = [at.metric[0].value, at.metric[1].value]
    at.date_input[0].set_value((date.today() - timedelta(days=60), at.date_input[0].value[1])).run()
    assert not at.exception
    after = [at.metric[0].value, at.metric[1].value]
    assert int(after[1]) < int(before[1]) and after[0] != before[0]
