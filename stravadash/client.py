"""Minimal Strava API client: token refresh, paginated activity fetch, local cache."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests

TOKEN_URL = "https://www.strava.com/oauth/token"
API_BASE = "https://www.strava.com/api/v3"
DEFAULT_CACHE = Path("data/activities.json")
APPLE_ID_PREFIX = "apple-"          # marks activities imported from Apple Health rather than Strava

# Only the fields the dashboard uses, so the cache stays small and private-ish.
KEEP_FIELDS = (
    "id", "name", "sport_type", "type", "start_date_local", "distance",
    "moving_time", "elapsed_time", "total_elevation_gain", "average_speed",
    "max_speed", "has_heartrate", "average_heartrate", "max_heartrate",
)


class StravaError(RuntimeError):
    pass


@dataclass
class StravaCredentials:
    client_id: str
    client_secret: str
    refresh_token: str

    @classmethod
    def from_env(cls) -> StravaCredentials:
        missing = [k for k in ("STRAVA_CLIENT_ID", "STRAVA_CLIENT_SECRET", "STRAVA_REFRESH_TOKEN")
                   if not os.getenv(k)]
        if missing:
            raise StravaError(f"Missing environment variables: {', '.join(missing)} (see .env.example)")
        return cls(os.environ["STRAVA_CLIENT_ID"], os.environ["STRAVA_CLIENT_SECRET"],
                   os.environ["STRAVA_REFRESH_TOKEN"])


class StravaClient:
    def __init__(self, creds: StravaCredentials, session: requests.Session | None = None):
        self.creds = creds
        self.session = session or requests.Session()
        self._access_token: str | None = None
        self._expires_at: int = 0

    # --- auth -------------------------------------------------------------
    def access_token(self) -> str:
        """Return a valid access token, refreshing it if it expires within 60 s."""
        if self._access_token and self._expires_at - 60 > time.time():
            return self._access_token
        resp = self.session.post(TOKEN_URL, data={
            "client_id": self.creds.client_id,
            "client_secret": self.creds.client_secret,
            "refresh_token": self.creds.refresh_token,
            "grant_type": "refresh_token",
        }, timeout=15)
        if resp.status_code != 200:
            raise StravaError(f"Token refresh failed ({resp.status_code}): {resp.text[:200]}")
        payload = resp.json()
        self._access_token = payload["access_token"]
        self._expires_at = int(payload["expires_at"])
        # Strava may rotate the refresh token; keep the newest one in memory.
        self.creds.refresh_token = payload.get("refresh_token", self.creds.refresh_token)
        return self._access_token

    # --- data -------------------------------------------------------------
    def _get(self, path: str, params: dict, max_retries: int = 3) -> list | dict:
        for attempt in range(max_retries + 1):
            resp = self.session.get(f"{API_BASE}{path}", params=params, timeout=30,
                                    headers={"Authorization": f"Bearer {self.access_token()}"})
            if resp.status_code == 429 and attempt < max_retries:
                # Rate limited (100 req / 15 min): back off and retry.
                time.sleep(min(60, 2 ** attempt * 5))
                continue
            if resp.status_code != 200:
                raise StravaError(f"GET {path} failed ({resp.status_code}): {resp.text[:200]}")
            return resp.json()
        raise StravaError(f"GET {path} still rate-limited after {max_retries} retries")

    def activities(self, after: int | None = None, per_page: int = 200) -> list[dict]:
        """Fetch all activities (optionally only those after a Unix timestamp)."""
        out: list[dict] = []
        page = 1
        while True:
            params = {"per_page": per_page, "page": page}
            if after:
                params["after"] = after
            batch = self._get("/athlete/activities", params)
            if not batch:
                break
            out.extend({k: a.get(k) for k in KEEP_FIELDS} for a in batch)
            if len(batch) < per_page:
                break
            page += 1
        return out


# --- cache --------------------------------------------------------------
def load_cache(path: Path = DEFAULT_CACHE) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text())


def save_cache(activities: list[dict], path: Path = DEFAULT_CACHE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(activities, indent=1))


def is_apple(activity: dict) -> bool:
    return str(activity["id"]).startswith(APPLE_ID_PREFIX)


def merge_activities(old: list[dict], new: list[dict]) -> list[dict]:
    """Merge by activity id (new wins), sorted oldest first."""
    by_id = {a["id"]: a for a in old}
    by_id.update({a["id"]: a for a in new})
    return sorted(by_id.values(), key=lambda a: a["start_date_local"])
