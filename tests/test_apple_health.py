"""Apple Health import, tested on a tiny fake export (no real health data)."""

import zipfile

import pytest

from stravadash import apple_health as ah
from stravadash import client as c
from stravadash import metrics as m
from stravadash import sync

EXPORT_XML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE HealthData [<!ELEMENT HealthData (Record|Workout)*>]>
<HealthData locale="en_US">
 <Record type="HKQuantityTypeIdentifierStepCount" value="12"/>
 <Workout workoutActivityType="HKWorkoutActivityTypeWalking" duration="20" durationUnit="min"
          startDate="2026-01-04 23:50:00 -0700" endDate="2026-01-05 00:15:00 -0700">
  <MetadataEntry key="HKTimeZone" value="Europe/Zurich"/>
  <MetadataEntry key="HKElevationAscended" value="1316 cm"/>
  <WorkoutStatistics type="HKQuantityTypeIdentifierDistanceWalkingRunning" sum="1.5" unit="km"/>
  <WorkoutStatistics type="HKQuantityTypeIdentifierHeartRate" average="121.342" maximum="133" unit="count/min"/>
  <Record type="HKQuantityTypeIdentifierEstimatedWorkoutEffortScore" value="2"/>
 </Workout>
 <Workout workoutActivityType="HKWorkoutActivityTypeRunning" duration="30" durationUnit="min"
          startDate="2026-01-03 08:00:00 -0700" endDate="2026-01-03 08:30:00 -0700">
  <WorkoutStatistics type="HKQuantityTypeIdentifierDistanceWalkingRunning" sum="5" unit="km"/>
 </Workout>
 <Workout workoutActivityType="HKWorkoutActivityTypeWalking" duration="30" durationUnit="min"
          startDate="2026-01-02 08:00:00 -0700" endDate="2026-01-02 08:30:00 -0700">
  <WorkoutStatistics type="HKQuantityTypeIdentifierDistanceWalkingRunning" sum="1" unit="mi"/>
 </Workout>
 <Workout workoutActivityType="HKWorkoutActivityTypeWalking" duration="5" durationUnit="min"
          startDate="2026-01-01 08:00:00 -0700" endDate="2026-01-01 08:05:00 -0700"/>
</HealthData>
"""


@pytest.fixture
def export(tmp_path):
    path = tmp_path / "export.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("apple_health_export/export_cda.xml", "<ClinicalDocument/>")
        archive.writestr("apple_health_export/export.xml", EXPORT_XML)
    return path


def test_keeps_only_walks_with_a_distance_oldest_first(export):
    walks = ah.read_walks(export)
    assert [w["start_date_local"][:10] for w in walks] == ["2026-01-02", "2026-01-05"]
    assert {w["sport_type"] for w in walks} == {"Walk"}


def test_converts_units(export):
    walk = ah.read_walks(export)[1]
    assert walk["distance"] == 1500 and walk["total_elevation_gain"] == 13.2
    assert walk["moving_time"] == 20 * 60           # without the pause
    assert walk["elapsed_time"] == 25 * 60          # with it
    assert walk["average_heartrate"] == 121.3 and walk["max_heartrate"] == 133


def test_uses_the_time_zone_of_the_walk(export):
    # 23:50 in the phone's zone (-0700) was really 07:50 the next morning in Zurich.
    assert ah.read_walks(export)[1]["start_date_local"] == "2026-01-05T07:50:00Z"


def test_walk_in_miles_without_heart_rate(export):
    walk = ah.read_walks(export)[0]
    assert walk["distance"] == 1609.3
    assert walk["has_heartrate"] is False and walk["average_heartrate"] is None


def test_same_fields_as_strava_and_readable_by_the_dashboard(export):
    walks = ah.read_walks(export)
    assert set(walks[0]) == set(c.KEEP_FIELDS)
    df = m.to_dataframe(walks)
    assert list(df.sport) == ["Walk", "Walk"]
    assert df.pace.iloc[1] == pytest.approx(20 / 1.5)


def test_import_is_repeatable_and_keeps_strava_activities(export, tmp_path):
    run = {"id": 1, "start_date_local": "2026-01-01T07:00:00Z"}
    once = c.merge_activities([run], ah.read_walks(export))
    twice = c.merge_activities(once, ah.read_walks(export))
    assert len(once) == 3 and twice == once
    # A walk that is newer than the last run must not make the Strava sync skip runs in between.
    assert sync.latest_timestamp(twice) == sync.latest_timestamp([run])


def test_zip_without_export_xml_is_rejected(tmp_path):
    path = tmp_path / "other.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("notes.txt", "hello")
    with pytest.raises(ValueError, match="export.xml"):
        ah.read_walks(path)
