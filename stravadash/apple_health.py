"""Import walking workouts from an Apple Health export into data/activities.json.

On the iPhone: Health app -> profile picture -> Export All Health Data, then save the file as data/export.zip.

Usage:  python -m stravadash.apple_health                  # reads data/export.zip
        python -m stravadash.apple_health path/to/export.zip
"""

from __future__ import annotations

import argparse
import zipfile
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import IO
from xml.etree.ElementTree import Element, iterparse
from zoneinfo import ZoneInfo

from .client import APPLE_ID_PREFIX, DEFAULT_CACHE, load_cache, merge_activities, save_cache

DEFAULT_EXPORT = Path("data/export.zip")
WALKING = "HKWorkoutActivityTypeWalking"
DISTANCE = "HKQuantityTypeIdentifierDistanceWalkingRunning"
HEART_RATE = "HKQuantityTypeIdentifierHeartRate"

TO_METRES = {"m": 1.0, "cm": 0.01, "km": 1000.0, "mi": 1609.344, "ft": 0.3048}
TO_SECONDS = {"s": 1.0, "min": 60.0, "hr": 3600.0}


def read_walks(export: Path = DEFAULT_EXPORT) -> list[dict]:
    """All usable walks in the export, oldest first, in the same format as the Strava activities."""
    with zipfile.ZipFile(export) as archive:
        # The zip also holds export_cda.xml (a medical format) and GPS routes, which are not needed.
        name = next((n for n in archive.namelist() if n.rsplit("/", 1)[-1] == "export.xml"), None)
        if name is None:
            raise ValueError(f"No export.xml inside {export}: is it an Apple Health export?")
        with archive.open(name) as file:
            walks = [_to_activity(w) for w in _workouts(file) if w.get("workoutActivityType") == WALKING]
    return sorted((w for w in walks if w is not None), key=lambda w: w["start_date_local"])


def _workouts(file: IO[bytes]) -> Iterator[Element]:
    """Yield each <Workout>, forgetting everything already read so that memory use stays flat."""
    events = iterparse(file, events=("start", "end"))
    _, root = next(events)
    for event, element in events:
        if event == "end":
            if element.tag == "Workout":
                yield element
            root.clear()


def _to_activity(workout: Element) -> dict | None:
    """Convert one <Workout>. Returns None if it has no distance or no duration."""
    stats = {s.get("type"): s for s in workout.iter("WorkoutStatistics")}
    meta = {e.get("key"): e.get("value") for e in workout.iter("MetadataEntry")}

    distance = stats.get(DISTANCE)
    metres = float(distance.get("sum", 0)) * TO_METRES[distance.get("unit")] if distance is not None else 0.0
    # `duration` excludes pauses, so it is the moving time; end minus start is the elapsed time.
    moving = float(workout.get("duration", 0)) * TO_SECONDS[workout.get("durationUnit", "min")]
    if metres <= 0 or moving <= 0:
        return None

    start, end = _parse_date(workout.get("startDate")), _parse_date(workout.get("endDate"))
    # Apple writes every date in the phone's *current* time zone; HKTimeZone says where the walk happened.
    local = start.astimezone(ZoneInfo(meta["HKTimeZone"])) if "HKTimeZone" in meta else start
    climb, climb_unit = meta.get("HKElevationAscended", "0 m").split()      # e.g. "1316 cm"
    hr = stats.get(HEART_RATE)

    return {
        # Built from the UTC start time, so importing a newer export updates walks instead of duplicating them.
        "id": f"{APPLE_ID_PREFIX}{start.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}",
        "name": "Walk", "sport_type": "Walk", "type": "Walk",
        "start_date_local": local.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "distance": round(metres, 1), "moving_time": round(moving),
        "elapsed_time": round((end - start).total_seconds()),
        "total_elevation_gain": round(float(climb) * TO_METRES[climb_unit], 1),
        "average_speed": round(metres / moving, 3), "max_speed": None,
        "has_heartrate": hr is not None,
        "average_heartrate": round(float(hr.get("average")), 1) if hr is not None else None,
        "max_heartrate": round(float(hr.get("maximum"))) if hr is not None else None,
    }


def _parse_date(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S %z")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", nargs="?", type=Path, default=DEFAULT_EXPORT)
    args = parser.parse_args()
    if not args.export.exists():
        raise SystemExit(f"{args.export} not found. Export it from the Health app first (see the README).")
    walks = read_walks(args.export)
    merged = merge_activities(load_cache(), walks)      # keeps any Strava activities already there
    save_cache(merged)
    print(f"Imported {len(walks)} walks; {len(merged)} activities total in {DEFAULT_CACHE}")


if __name__ == "__main__":
    main()
