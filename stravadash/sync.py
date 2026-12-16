"""Download new Strava activities into data/activities.json.

Usage:  python -m stravadash.sync          # incremental
        python -m stravadash.sync --full   # re-download everything
"""

from __future__ import annotations

import argparse
from datetime import datetime

from dotenv import load_dotenv

from .client import (
    DEFAULT_CACHE,
    StravaClient,
    StravaCredentials,
    is_apple,
    load_cache,
    merge_activities,
    save_cache,
)


def latest_timestamp(activities: list[dict]) -> int | None:
    """Where to resume the Strava download. Apple walks are ignored: they say nothing about Strava."""
    activities = [a for a in activities if not is_apple(a)]
    if not activities:
        return None
    last = max(a["start_date_local"] for a in activities)
    # start_date_local looks like "2026-09-30T07:12:00Z"; step back a day to be safe with time zones.
    return int(datetime.fromisoformat(last.replace("Z", "+00:00")).timestamp()) - 86_400


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="ignore the cache and re-download all")
    args = parser.parse_args()

    load_dotenv()
    client = StravaClient(StravaCredentials.from_env())
    cached = load_cache()
    if args.full:
        cached = [a for a in cached if is_apple(a)]      # Strava can't give these back
    new = client.activities(after=latest_timestamp(cached))
    merged = merge_activities(cached, new)
    save_cache(merged)
    print(f"Fetched {len(new)} activities; {len(merged)} total in {DEFAULT_CACHE}")


if __name__ == "__main__":
    main()
