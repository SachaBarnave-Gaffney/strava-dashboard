"""Smoke test: the whole Streamlit app renders on demo data without errors."""

from streamlit.testing.v1 import AppTest


def test_app_renders_demo_data():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Training dashboard"
    assert len(at.metric) == 5
    assert at.metric[0].label == "Distance"


def test_changing_sport_filter_rerenders():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    at.multiselect[0].set_value(["Ride"]).run()
    assert not at.exception
    assert "Ride" in at.caption[0].value
