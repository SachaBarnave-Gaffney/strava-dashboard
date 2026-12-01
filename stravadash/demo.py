"""Synthetic, realistic-looking activities so the dashboard works without a Strava account.

Produces the same JSON shape as the Strava API, so the demo exercises the real pipeline.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np

WORKOUTS = {
    # name: (distance range km, pace at start min/km, avg HR fraction of max)
    "Easy Run": ((7, 11), 5.75, 0.68),
    "Recovery Jog": ((5, 7), 6.20, 0.62),
    "Tempo Run": ((9, 12), 4.85, 0.85),
    "Intervals 6x800m": ((8, 10), 5.00, 0.88),
    "Long Run": ((15, 24), 5.90, 0.73),
}
# Sessions per week -> which workouts (always keeps the long run).
WEEK_PLANS = {
    3: ["Easy Run", "Tempo Run", "Long Run"],
    4: ["Easy Run", "Intervals 6x800m", "Recovery Jog", "Long Run"],
    5: ["Easy Run", "Intervals 6x800m", "Recovery Jog", "Tempo Run", "Long Run"],
}


def generate(weeks: int = 52, end: date | None = None, hr_max: int = 195, seed: int = 7) -> list[dict]:
    rng = np.random.default_rng(seed)
    end = end or date.today()
    start = end - timedelta(weeks=weeks)
    activities, next_id = [], 10_000_000_000
    for w in range(weeks):
        progress = w / max(weeks - 1, 1)              # 0 -> 1 over the year
        fitness_gain = 1 - 0.08 * progress            # ~8 % faster by the end
        volume = 1 + 0.35 * progress                  # ~35 % more distance
        if w % 4 == 3:                                # every 4th week is a recovery week
            volume *= 0.7
        plan = WEEK_PLANS[int(rng.integers(3, 6))]
        days = sorted(rng.choice(7, size=len(plan), replace=False))
        for workout, day in zip(plan, days, strict=True):
            if rng.random() < 0.07:                   # skipped session
                continue
            (lo, hi), base_pace, hr_frac = WORKOUTS[workout]
            dist = rng.uniform(lo, hi) * volume
            pace = base_pace * fitness_gain * rng.normal(1, 0.025)
            moving = dist * pace * 60
            hr = min(hr_max * (hr_frac + rng.normal(0, 0.02)), hr_max - 3)
            when = datetime.combine(start + timedelta(weeks=w, days=int(day)), datetime.min.time())
            when += timedelta(hours=int(rng.choice([7, 12, 18])), minutes=int(rng.integers(0, 60)))
            activities.append(_activity(next_id, workout, "Run", when, dist, moving,
                                        elev=dist * rng.uniform(5, 18), hr=hr,
                                        max_hr=min(hr_max, hr + rng.uniform(8, 18))))
            next_id += 1
        if rng.random() < 0.4:                        # occasional bike ride for the sport filter
            saturday = start + timedelta(weeks=w, days=5)
            when = datetime.combine(saturday, datetime.min.time()) + timedelta(hours=9)
            dist = rng.uniform(30, 70)
            activities.append(_activity(next_id, "Weekend Ride", "Ride", when, dist,
                                        dist / rng.uniform(24, 29) * 3600, elev=dist * rng.uniform(8, 15),
                                        hr=hr_max * 0.68, max_hr=hr_max - 20))
            next_id += 1
    return _add_performance_signal(activities, hr_max, rng)


# Running economy per workout type (relative), used only by the demo's hidden "true" model.
_ECONOMY = {"Easy Run": 1.00, "Recovery Jog": 0.98, "Tempo Run": 1.03,
            "Intervals 6x800m": 1.01, "Long Run": 0.99}


def _add_performance_signal(activities: list[dict], hr_max: int, rng) -> list[dict]:
    """Rewrite each run's average HR so that aerobic efficiency (metres per heartbeat) follows a
    hidden, deliberately non-linear fitness/fatigue process plus terrain, duration and heat effects.

    This gives the demo a learnable signal for the ML module. It is synthetic: model scores on demo
    data say nothing about real-world accuracy.
    """
    runs = sorted((a for a in activities if a["sport_type"] == "Run"), key=lambda a: a["start_date_local"])
    if not runs:
        return activities
    days = np.array([datetime.strptime(a["start_date_local"][:10], "%Y-%m-%d").toordinal() for a in runs])
    minutes = np.array([a["moving_time"] / 60 for a in runs])
    intensity = np.array([a["average_heartrate"] / hr_max for a in runs])
    load = minutes * intensity ** 3 * 2.5                      # simple hidden load per session
    fit = fat = 0.0
    last_day = days[0]
    for a, d, mins, ld in zip(runs, days, minutes, load, strict=True):
        gap = d - last_day
        fit *= np.exp(-gap / 38)                               # hidden time constants differ from 42/7
        fat *= np.exp(-gap / 9)
        last_day = d
        speed = a["distance"] / (a["moving_time"] / 60)        # m/min
        elev_per_km = a["total_elevation_gain"] / (a["distance"] / 1000)
        doy = datetime.strptime(a["start_date_local"][:10], "%Y-%m-%d").timetuple().tm_yday
        heat = max(0.0, np.cos((doy - 200) / 365 * 2 * np.pi))  # peaks in mid-July
        ef = (1.30 * _ECONOMY[a["name"]]
              * (1 + 0.09 * np.tanh((fit - 45) / 20))          # fitness helps, with saturation
              * (1 - 0.06 * np.tanh(max(fat - 0.9 * fit, 0) / 15))  # only *excess* fatigue hurts
              * (1 - 0.0025 * max(elev_per_km - 8, 0))          # hilly runs cost more beats
              * (1 - 0.0006 * max(mins - 75, 0))                # cardiac drift on long runs
              * (1 - 0.035 * heat ** 2)                         # summer heat
              * rng.normal(1, 0.012))                           # day-to-day noise
        hr = float(np.clip(speed / ef, 100, hr_max - 3))
        a["average_heartrate"] = round(hr, 1)
        a["max_heartrate"] = round(min(hr_max, hr + rng.uniform(8, 18)))
        fit += ld
        fat += ld
    return activities


def _activity(id_, name, sport, when, dist_km, moving_s, elev, hr, max_hr) -> dict:
    return {
        "id": id_, "name": name, "sport_type": sport, "type": sport,
        "start_date_local": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "distance": round(dist_km * 1000, 1), "moving_time": int(moving_s),
        "elapsed_time": int(moving_s * 1.04), "total_elevation_gain": round(elev, 1),
        "average_speed": round(dist_km * 1000 / moving_s, 3), "max_speed": None,
        "has_heartrate": True, "average_heartrate": round(hr, 1), "max_heartrate": round(max_hr),
    }
