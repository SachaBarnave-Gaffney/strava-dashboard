"""Predict how efficient a run (or walk) will be from training history, and compare models honestly.

Target: aerobic efficiency of a run = metres covered per heartbeat
        (distance / moving time / average HR). Higher = fitter / fresher.

Models compared (all trained only on the past, evaluated on later sessions):
  - Mean baseline          : average efficiency of the training sessions
  - Recent form            : average efficiency of the previous 5 sessions
  - Pace only              : linear model on the session's own speed (see note)
  - Banister (fitted)      : p0 + k1·fitness − k2·fatigue, with both time constants fitted
  - Ridge regression       : linear model on all features
  - Random forest
  - Gradient boosting
  - Banister + boosting    : gradient boosting that also gets the fitted Banister prediction

Note: efficiency is speed / heart rate, and the session's own speed is an input of the context models. They
answer "how efficient will I be if I go at this pace?". Beating "Pace only" is what shows that training
history adds something; the "load only" models use nothing but training load from before the day.

Run it:  python -m stravadash.ml            # your data in data/activities.json
         python -m stravadash.ml --sport Walk   # walks instead of runs
         python -m stravadash.ml --demo     # synthetic demo data (numbers are NOT real results)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import metrics as m

MIN_SESSIONS = 40
# Shorter sessions are skipped (average HR is mostly warm-up). Everyday walks are short, hence the lower bar.
MIN_DISTANCE_KM = {"Run": 2.0, "Walk": 1.0}
FEATURES = [
    "fitness42", "fatigue7", "form", "ewma14", "ewma28",
    "load_3d", "load_7d", "load_28d", "days_since_last", "runs_last_7d",
    "distance_km", "moving_min", "elev_per_km", "speed_m_min",
    "ef_last", "ef_mean5", "doy_sin", "doy_cos",
]
# Same information Banister gets: nothing but the history of daily training load.
LOAD_FEATURES = ["fitness42", "fatigue7", "form", "ewma14", "ewma28",
                 "load_3d", "load_7d", "load_28d", "days_since_last", "runs_last_7d"]
# Everything else: the run itself, recent efficiency, season.
CONTEXT_FEATURES = [f for f in FEATURES if f not in LOAD_FEATURES]


# --- dataset ------------------------------------------------------------------
def daily_load(df: pd.DataFrame, hr_rest: float, hr_max: float) -> pd.Series:
    """TRIMP summed per calendar day, with zero-load days filled in."""
    loads = df.apply(lambda r: m.trimp(r.moving_min, r.avg_hr, hr_rest, hr_max), axis=1)
    daily = loads.groupby(df.date.dt.normalize()).sum()
    return daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"), fill_value=0.0)


def _ewm_prior(load: pd.Series, tau: float) -> pd.Series:
    """Impulse-response sum of loads on *previous* days: F[d] = F[d-1]·e^(-1/tau) + load[d-1]."""
    decay = np.exp(-1.0 / tau)
    out = np.zeros(len(load))
    vals = load.to_numpy()
    for i in range(1, len(vals)):
        out[i] = out[i - 1] * decay + vals[i - 1]
    return pd.Series(out, index=load.index)


def build_dataset(activities: pd.DataFrame, hr_rest: float = 50, hr_max: float = 195,
                  sport: str = "Run") -> pd.DataFrame:
    """One row per session of `sport` with heart rate. Every load feature uses only data from before that day.

    Runs and walks are never mixed: their efficiency is on different scales.
    """
    runs = activities[(activities.sport == sport) & activities.avg_hr.notna()
                      & (activities.distance_km >= MIN_DISTANCE_KM[sport])]
    runs = runs.sort_values("date").reset_index(drop=True)
    if runs.empty:
        return pd.DataFrame(columns=["date", "name", "ef", *FEATURES])
    # Load from ALL sports (a hard ride also tires you), but only `sport` is predicted.
    with_hr = activities.dropna(subset=["avg_hr"])
    load = daily_load(with_hr, hr_rest, hr_max)
    load = load.reindex(pd.date_range(load.index.min(), runs.date.max().normalize(), freq="D"), fill_value=0.0)
    prior = load.shift(1, fill_value=0.0)
    feats = pd.DataFrame({
        "fitness42": _ewm_prior(load, 42), "fatigue7": _ewm_prior(load, 7),
        "ewma14": _ewm_prior(load, 14), "ewma28": _ewm_prior(load, 28),
        "load_3d": prior.rolling(3, min_periods=1).sum(), "load_7d": prior.rolling(7, min_periods=1).sum(),
        "load_28d": prior.rolling(28, min_periods=1).sum(),
    })
    feats["form"] = feats.fitness42 - feats.fatigue7

    day = runs.date.dt.normalize()
    out = feats.reindex(day).reset_index(drop=True)
    out.insert(0, "date", runs.date)
    out.insert(1, "name", runs.name)
    out["distance_km"] = runs.distance_km
    out["moving_min"] = runs.moving_min
    out["elev_per_km"] = runs.elev_m.fillna(0) / runs.distance_km
    out["speed_m_min"] = runs.distance_km * 1000 / runs.moving_min
    out["ef"] = out.speed_m_min / runs.avg_hr
    prev_day = day.shift(1)
    out["days_since_last"] = (day - prev_day).dt.days.fillna(7).clip(upper=30)
    out["runs_last_7d"] = [((day < d) & (day >= d - pd.Timedelta(days=7))).sum() for d in day]
    out["ef_last"] = out.ef.shift(1)
    out["ef_mean5"] = out.ef.shift(1).rolling(5, min_periods=1).mean()
    doy = runs.date.dt.day_of_year
    out["doy_sin"], out["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    out["_day_index"] = (day - load.index.min()).dt.days      # for the Banister model
    return out.dropna(subset=["ef_last"]).reset_index(drop=True)


# --- Banister impulse-response model -------------------------------------------
@dataclass
class Banister:
    """perf = p0 + k1·Σ load·e^(−Δt/τ1) − k2·Σ load·e^(−Δt/τ2), all five parameters fitted."""
    params: np.ndarray | None = None
    load: pd.Series | None = None

    def _components(self, day_index: np.ndarray, tau1: float, tau2: float):
        fit = _ewm_prior(self.load, tau1).to_numpy()[day_index]
        fat = _ewm_prior(self.load, tau2).to_numpy()[day_index]
        return fit, fat

    def predict_raw(self, day_index, p):
        fit, fat = self._components(np.asarray(day_index), p[3], p[4])
        return p[0] + p[1] * fit - p[2] * fat

    def fit(self, day_index, y, load: pd.Series):
        self.load = load
        y = np.asarray(y)
        best = None
        for tau1, tau2 in [(42, 7), (30, 5), (60, 12), (20, 3)]:   # several starts, keep the best
            x0 = [y.mean(), 1e-4, 1e-4, tau1, tau2]
            res = least_squares(lambda p: self.predict_raw(day_index, p) - y, x0,
                                bounds=([-np.inf, 0, 0, 7, 1], [np.inf, 1, 1, 120, 30]))
            if best is None or res.cost < best.cost:
                best = res
        self.params = best.x
        return self

    def predict(self, day_index):
        return self.predict_raw(day_index, self.params)


# --- models ---------------------------------------------------------------------
def sklearn_models(seed: int = 0) -> dict:
    return {
        "Ridge regression": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "Random forest": RandomForestRegressor(n_estimators=400, min_samples_leaf=3, random_state=seed, n_jobs=-1),
        "Gradient boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=2,
                                                       subsample=0.8, random_state=seed),
    }


MODEL_ORDER = ["Mean baseline", "Recent form (last 5 sessions)", "Pace only (linear)", "Banister (fitted)",
               # same information as Banister (training load only) -> isolates the effect of model structure
               "Ridge (load only)", "Random forest (load only)", "Gradient boosting (load only)",
               # Banister's linear structure + extra context -> isolates the effect of extra information
               "Banister + context (linear)",
               # extra information AND flexible structure
               "Ridge regression", "Random forest", "Gradient boosting", "Banister + gradient boosting"]


def fit_predict_all(train: pd.DataFrame, test: pd.DataFrame, load: pd.Series, seed: int = 0) -> dict:
    """Fit every model on `train` only and return its predictions for `test`."""
    preds = {
        "Mean baseline": np.full(len(test), train.ef.mean()),
        "Recent form (last 5 sessions)": test.ef_mean5.to_numpy(),
    }
    pace = clone(sklearn_models(seed)["Ridge regression"]).fit(train[["speed_m_min"]], train.ef)
    preds["Pace only (linear)"] = pace.predict(test[["speed_m_min"]])
    ban = Banister().fit(train._day_index, train.ef, load)
    preds["Banister (fitted)"] = ban.predict(test._day_index)
    for name, model in sklearn_models(seed).items():
        preds[name] = clone(model).fit(train[FEATURES], train.ef).predict(test[FEATURES])
        short = "Ridge" if name == "Ridge regression" else name
        preds[f"{short} (load only)"] = (clone(model).fit(train[LOAD_FEATURES], train.ef)
                                         .predict(test[LOAD_FEATURES]))
    lin = clone(sklearn_models(seed)["Ridge regression"])
    ctx_train = train[CONTEXT_FEATURES].assign(banister=ban.predict(train._day_index))
    ctx_test = test[CONTEXT_FEATURES].assign(banister=preds["Banister (fitted)"])
    preds["Banister + context (linear)"] = lin.fit(ctx_train, train.ef).predict(ctx_test)
    hyb_train = train[FEATURES].assign(banister=ban.predict(train._day_index))
    hyb_test = test[FEATURES].assign(banister=preds["Banister (fitted)"])
    gb = clone(sklearn_models(seed)["Gradient boosting"])
    preds["Banister + gradient boosting"] = gb.fit(hyb_train, train.ef).predict(hyb_test)
    return preds


# --- evaluation -------------------------------------------------------------------
@dataclass
class Results:
    n_sessions: int
    n_train: int
    n_test: int
    test_start: str
    test_end: str
    holdout: pd.DataFrame                 # one row per model
    cv: pd.DataFrame                      # mean/sd MAE across folds
    best_model: str                       # chosen by cross-validation, not by the test set
    improvement_ci: tuple[float, float]   # 95% bootstrap CI of MAE reduction vs Banister (holdout)
    predictions: pd.DataFrame = field(repr=False)
    source: str = "your data"
    sport: str = "Run"

    def decomposition(self) -> str:
        """Split the Banister -> best-model gain into 'extra information' vs 'flexible structure'."""
        mae = self.holdout.set_index("model").mae_pct
        ban, ctx, best = mae["Banister (fitted)"], mae["Banister + context (linear)"], mae[self.best_model]
        gb_load = mae["Gradient boosting (load only)"]
        gap = ban - best
        info = 100 * (ban - ctx) / gap if gap > 0 else float("nan")
        if info > 100:
            split = "extra information explains the whole gap to the best model"
        else:
            split = (f"about {info:.0f}% of the gap to the best model ({best:.2f}%) comes from extra information "
                     f"and {100 - info:.0f}% from model structure")
        pace = mae["Pace only (linear)"]
        verdict = ("so flexible structure alone did not help" if gb_load >= ban else
                   f"so structure alone cut error by {100 * (ban - gb_load) / ban:.0f}%")
        return (f"Fair comparison (same inputs): with training load only, gradient boosting scored {gb_load:.2f}% "
                f"vs Banister's {ban:.2f}%, {verdict}. Giving Banister's linear "
                f"structure the extra context (the session's distance, pace, climbing, season, recent efficiency) "
                f"brought it to {ctx:.2f}%: {split}. Knowing only the session's own pace already gives {pace:.2f}%, "
                f"so only an error below that is evidence that training history helps.")

    def headline(self) -> str:
        b = self.holdout.set_index("model")
        best, ban = b.loc[self.best_model], b.loc["Banister (fitted)"]
        lo, hi = self.improvement_ci
        return (f"{self.best_model} cut prediction error by {best.vs_banister_pct:.0f}% vs the fitted Banister "
                f"model (MAE {best.mae_pct:.2f}% vs {ban.mae_pct:.2f}% of mean efficiency; 95% CI of the "
                f"reduction {lo:.0f}% to {hi:.0f}%) and by {best.vs_baseline_pct:.0f}% vs simply predicting "
                f"the average, on {self.n_test} held-out sessions ({self.test_start} to {self.test_end}) "
                f"after training on {self.n_train} earlier ones.")


def _scores(y, pred, mean_y):
    return {"mae": mean_absolute_error(y, pred), "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": r2_score(y, pred), "mae_pct": 100 * mean_absolute_error(y, pred) / mean_y}


def evaluate(activities: pd.DataFrame, hr_rest: float = 50, hr_max: float = 195, test_frac: float = 0.25,
             n_folds: int = 5, n_boot: int = 2000, seed: int = 0, source: str = "your data",
             sport: str = "Run") -> Results:
    data = build_dataset(activities, hr_rest, hr_max, sport)
    if len(data) < MIN_SESSIONS:
        raise ValueError(f"Need at least {MIN_SESSIONS} {sport.lower()}s with heart rate, found {len(data)}.")
    with_hr = activities.dropna(subset=["avg_hr"])
    load = daily_load(with_hr, hr_rest, hr_max)
    load = load.reindex(pd.date_range(load.index.min(), data.date.max().normalize(), freq="D"), fill_value=0.0)

    # 1) Chronological hold-out: train on the first 75 % of sessions, test on the last 25 %.
    split = int(len(data) * (1 - test_frac))
    train, test = data.iloc[:split], data.iloc[split:]
    preds = fit_predict_all(train, test, load, seed)
    mean_y = test.ef.mean()
    rows = [{"model": k, **_scores(test.ef, preds[k], mean_y)} for k in MODEL_ORDER]
    holdout = pd.DataFrame(rows)
    ban_mae = holdout.set_index("model").loc["Banister (fitted)", "mae"]
    holdout["vs_banister_pct"] = 100 * (ban_mae - holdout.mae) / ban_mae
    base_mae = holdout.set_index("model").loc["Mean baseline", "mae"]
    holdout["vs_baseline_pct"] = 100 * (base_mae - holdout.mae) / base_mae

    # 2) Expanding-window cross-validation on the training part only -> pick the model.
    fold_rows = []
    for k, (tr, te) in enumerate(TimeSeriesSplit(n_splits=n_folds).split(train)):
        p = fit_predict_all(train.iloc[tr], train.iloc[te], load, seed)
        y = train.ef.iloc[te]
        fold_rows += [{"fold": k, "model": name, "mae_pct": 100 * mean_absolute_error(y, p[name]) / y.mean()}
                      for name in MODEL_ORDER]
    cv = (pd.DataFrame(fold_rows).groupby("model").mae_pct.agg(["mean", "std"]).reindex(MODEL_ORDER)
          .rename(columns={"mean": "cv_mae_pct", "std": "cv_sd"}).reset_index())
    best = cv.loc[cv.cv_mae_pct.idxmin(), "model"]

    # 3) Paired bootstrap on hold-out errors: how sure are we the best model beats Banister?
    rng = np.random.default_rng(seed)
    e_best = np.abs(test.ef.to_numpy() - preds[best])
    e_ban = np.abs(test.ef.to_numpy() - preds["Banister (fitted)"])
    idx = rng.integers(0, len(test), size=(n_boot, len(test)))
    red = 100 * (e_ban[idx].mean(1) - e_best[idx].mean(1)) / e_ban[idx].mean(1)
    ci = (float(np.percentile(red, 2.5)), float(np.percentile(red, 97.5)))

    pred_df = pd.DataFrame({"date": test.date.to_numpy(), "name": test.name.to_numpy(),
                            "actual": test.ef.to_numpy(), **{k: v for k, v in preds.items()}})
    return Results(len(data), len(train), len(test), f"{test.date.min():%d %b %Y}", f"{test.date.max():%d %b %Y}",
                   holdout, cv, best, ci, pred_df, source, sport)


def to_markdown(r: Results) -> str:
    t = r.holdout.merge(r.cv, on="model")
    lines = [f"# {r.sport}-efficiency prediction ({r.source})", "",
             f"**Headline:** {r.headline()}", "",
             f"**Was it fair?** {r.decomposition()}", "",
             f"Sessions: {r.n_sessions} {r.sport.lower()}s with heart rate · train {r.n_train} · "
             f"held-out test {r.n_test} ({r.test_start} – {r.test_end}). Target: metres per heartbeat. "
             "Best model chosen by 5-fold expanding-window cross-validation on the training period only.", "",
             "| Model | Hold-out MAE (% of mean) | RMSE | R² | vs Banister | vs mean baseline | CV MAE % (± sd) |",
             "|---|---|---|---|---|---|---|"]
    for _, row in t.iterrows():
        mark = " **(best by CV)**" if row.model == r.best_model else ""
        lines.append(f"| {row.model}{mark} | {row.mae_pct:.2f}% | {row.rmse:.4f} | {row.r2:.2f} | "
                     f"{row.vs_banister_pct:+.0f}% | {row.vs_baseline_pct:+.0f}% | "
                     f"{row.cv_mae_pct:.2f} ± {row.cv_sd:.2f} |")
    lines += ["", "*Coded with the help of Claude Code.*"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", action="store_true", help="use synthetic demo data")
    parser.add_argument("--sport", choices=sorted(MIN_DISTANCE_KM), default="Run")
    parser.add_argument("--hr-max", type=float, default=195)
    parser.add_argument("--hr-rest", type=float, default=50)
    parser.add_argument("--out", default="docs/ml_results.md")
    args = parser.parse_args()
    if args.demo:
        from datetime import date

        from . import demo
        acts, source = demo.generate(weeks=104, end=date(2026, 11, 27)), "synthetic demo data – not real results"
    else:
        from .client import load_cache
        acts, source = load_cache(), "my data"
        if not acts:
            raise SystemExit("No data/activities.json yet: run `python -m stravadash.sync` or "
                             "`python -m stravadash.apple_health` first (or use --demo).")
    res = evaluate(m.to_dataframe(acts), args.hr_rest, args.hr_max, source=source, sport=args.sport)
    md = to_markdown(res)
    print(md)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(md)
    Path(args.out).with_suffix(".json").write_text(json.dumps({
        "source": source, "headline": res.headline(), "best_model": res.best_model,
        "holdout": res.holdout.to_dict("records"), "cv": res.cv.to_dict("records"),
        "improvement_ci_pct": res.improvement_ci}, indent=1, default=float))


if __name__ == "__main__":
    main()
