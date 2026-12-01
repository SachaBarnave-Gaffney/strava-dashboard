"""Client tests with a fake HTTP session - no network, no real credentials."""

import time

import pytest

from stravadash import client as c


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code, self._payload, self.text = status, payload, str(payload)

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, pages, token_status=200, rate_limit_first=False):
        self.pages, self.token_status = pages, token_status
        self.rate_limit_first = rate_limit_first
        self.posts, self.gets = 0, []

    def post(self, url, data, timeout):
        self.posts += 1
        return FakeResponse(self.token_status, {"access_token": f"tok{self.posts}",
                                                "expires_at": time.time() + 3600,
                                                "refresh_token": "new-refresh"})

    def get(self, url, params, timeout, headers):
        self.gets.append(params)
        if self.rate_limit_first:
            self.rate_limit_first = False
            return FakeResponse(429, "slow down")
        return FakeResponse(200, self.pages.get(params["page"], []))


def creds():
    return c.StravaCredentials("id", "secret", "refresh")


def make_acts(n, start=0):
    return [{"id": start + i, "start_date_local": f"2026-01-{i % 28 + 1:02d}T07:00:00Z",
             "distance": 5000, "moving_time": 1500, "extra_field": "dropped"} for i in range(n)]


def test_paginates_until_short_page():
    s = FakeSession({1: make_acts(2), 2: make_acts(1, 100)})
    out = c.StravaClient(creds(), s).activities(per_page=2)
    assert [a["id"] for a in out] == [0, 1, 100]
    assert [g["page"] for g in s.gets] == [1, 2]
    assert "extra_field" not in out[0]


def test_token_is_cached_and_refresh_token_rotated():
    s = FakeSession({1: []})
    cl = c.StravaClient(creds(), s)
    cl.activities()
    cl.activities()
    assert s.posts == 1
    assert cl.creds.refresh_token == "new-refresh"


def test_after_param_forwarded():
    s = FakeSession({1: []})
    c.StravaClient(creds(), s).activities(after=123)
    assert s.gets[0]["after"] == 123


def test_bad_token_raises():
    with pytest.raises(c.StravaError):
        c.StravaClient(creds(), FakeSession({}, token_status=401)).activities()


def test_retries_on_rate_limit(monkeypatch):
    monkeypatch.setattr(c.time, "sleep", lambda s: None)
    s = FakeSession({1: make_acts(1)}, rate_limit_first=True)
    assert len(c.StravaClient(creds(), s).activities()) == 1
    assert len(s.gets) == 2


def test_missing_env_raises(monkeypatch):
    for k in ("STRAVA_CLIENT_ID", "STRAVA_CLIENT_SECRET", "STRAVA_REFRESH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(c.StravaError, match="STRAVA_CLIENT_ID"):
        c.StravaCredentials.from_env()


def test_merge_and_cache_roundtrip(tmp_path):
    old = [{"id": 1, "start_date_local": "2026-01-02", "v": "old"},
           {"id": 2, "start_date_local": "2026-01-01", "v": "old"}]
    new = [{"id": 1, "start_date_local": "2026-01-02", "v": "new"},
           {"id": 3, "start_date_local": "2026-01-03", "v": "new"}]
    merged = c.merge_activities(old, new)
    assert [a["id"] for a in merged] == [2, 1, 3]
    assert merged[1]["v"] == "new"
    path = tmp_path / "cache.json"
    c.save_cache(merged, path)
    assert c.load_cache(path) == merged
    assert c.load_cache(tmp_path / "missing.json") == []
