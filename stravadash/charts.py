"""Plotly figures for the dashboard. One job per chart, one y-axis per chart."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

# Validated categorical slots (light mode) + a blue sequential ramp for ordered zones.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RED = "#e34948"
MUTED = "#86b6ef"
ZONE_RAMP = ["#b7d3f6", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e8e7e3"


def _layout(fig: go.Figure, title: str, y_title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left"),
        height=height, margin=dict(l=8, r=8, t=48, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", size=12, color=INK_2),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None),
        hoverlabel=dict(bgcolor="white", font_color=INK, bordercolor=GRID),
        bargap=0.25,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, ticks="")
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def weekly_distance(weekly: pd.DataFrame) -> go.Figure:
    rolling = weekly.distance_km.rolling(4, min_periods=1).mean()
    fig = go.Figure()
    fig.add_bar(x=weekly.week, y=weekly.distance_km, name="Weekly distance", marker_color=BLUE,
                marker_cornerradius=4, customdata=weekly[["activities", "hours", "long_km"]],
                hovertemplate="Week of %{x|%d %b %Y}<br><b>%{y:.1f} km</b> · %{customdata[0]} activities"
                              "<br>%{customdata[1]:.1f} h · longest %{customdata[2]:.1f} km<extra></extra>")
    fig.add_scatter(x=weekly.week, y=rolling, name="4-week average", mode="lines",
                    line=dict(color=ORANGE, width=2), hovertemplate="4-wk avg %{y:.1f} km<extra></extra>")
    return _layout(fig, "Weekly distance", "km")


def pace_trend(df: pd.DataFrame) -> go.Figure:
    d = df.dropna(subset=["pace"]).set_index("date").sort_index()
    trend = d.pace.rolling("30D", min_periods=4).mean()
    fig = go.Figure()
    fig.add_scatter(x=d.index, y=d.pace, mode="markers", name="Activity",
                    marker=dict(color=MUTED, size=8, line=dict(color="white", width=1)),
                    customdata=d[["name", "distance_km"]],
                    hovertemplate="%{customdata[0]} · %{x|%d %b}<br>%{customdata[1]:.1f} km at "
                                  "<b>%{y:.2f} min/km</b><extra></extra>")
    fig.add_scatter(x=trend.index, y=trend, mode="lines", name="30-day average",
                    line=dict(color=BLUE, width=2), hovertemplate="30-day avg %{y:.2f} min/km<extra></extra>")
    fig = _layout(fig, "Pace trend (higher = faster)", "min/km")
    fig.update_yaxes(autorange="reversed")
    return fig


def hr_zones(zone_minutes: pd.Series) -> go.Figure:
    hours = zone_minutes / 60
    share = (zone_minutes / zone_minutes.sum() * 100).fillna(0)
    fig = go.Figure(go.Bar(
        x=hours.values, y=hours.index, orientation="h", marker_color=ZONE_RAMP, marker_cornerradius=4,
        text=[f"{p:.0f}%" for p in share], textposition="outside", textfont=dict(color=INK_2),
        hovertemplate="%{y}<br><b>%{x:.1f} h</b><extra></extra>", showlegend=False))
    fig = _layout(fig, "Time in heart-rate zone", "")
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(title="hours", showgrid=True, gridcolor=GRID, range=[0, max(hours.max(), 0.1) * 1.15])
    return fig


def fitness_fatigue(load: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=load.date, y=load.fitness, name="Fitness (42-day)", mode="lines",
                    line=dict(color=BLUE, width=2))
    fig.add_scatter(x=load.date, y=load.fatigue, name="Fatigue (7-day)", mode="lines",
                    line=dict(color=ORANGE, width=2))
    fig = _layout(fig, "Fitness vs fatigue", "training load (TRIMP/day)")
    fig.update_layout(hovermode="x unified")
    fig.update_traces(hovertemplate="%{y:.0f}")
    return fig


def form(load: pd.DataFrame) -> go.Figure:
    colors = [BLUE if v >= 0 else RED for v in load.form]
    fig = go.Figure(go.Bar(x=load.date, y=load.form, marker_color=colors, marker_line_width=0,
                           hovertemplate="%{x|%d %b}<br>Form <b>%{y:+.0f}</b><extra></extra>",
                           showlegend=False))
    fig = _layout(fig, "Form = fitness − fatigue (positive = fresh, negative = tired)", "", height=220)
    fig.update_layout(bargap=0)
    fig.update_yaxes(zeroline=True, zerolinecolor=INK_2, zerolinewidth=1)
    return fig


def model_comparison(holdout: pd.DataFrame, best: str) -> go.Figure:
    """Hold-out error per model (lower is better); the CV-chosen model and Banister are highlighted."""
    d = holdout.sort_values("mae_pct", ascending=False)
    colors = [BLUE if mdl == best else ORANGE if mdl == "Banister (fitted)" else MUTED for mdl in d.model]
    fig = go.Figure(go.Bar(
        x=d.mae_pct, y=d.model, orientation="h", marker_color=colors, marker_cornerradius=4,
        text=[f"{v:.2f}%" for v in d.mae_pct], textposition="outside", textfont=dict(color=INK_2),
        customdata=d[["vs_banister_pct", "r2"]],
        hovertemplate="%{y}<br>MAE <b>%{x:.2f}%</b> of mean efficiency<br>%{customdata[0]:+.0f}% vs Banister"
                      " · R² %{customdata[1]:.2f}<extra></extra>", showlegend=False))
    fig = _layout(fig, "Prediction error on held-out sessions (lower is better)", "")
    fig.update_xaxes(title="mean error (% of average)", showgrid=True, gridcolor=GRID,
                     range=[0, d.mae_pct.max() * 1.35])
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return fig


def prediction_trace(pred: pd.DataFrame, best: str) -> go.Figure:
    """Actual efficiency of each held-out session vs the best model and the fitted Banister model."""
    fig = go.Figure()
    fig.add_scatter(x=pred.date, y=pred.actual, mode="markers", name="Actual",
                    marker=dict(color=MUTED, size=8, line=dict(color="white", width=1)),
                    customdata=pred[["name"]], hovertemplate="%{customdata[0]} · %{x|%d %b}<br>actual "
                    "<b>%{y:.3f}</b> m/beat<extra></extra>")
    fig.add_scatter(x=pred.date, y=pred[best], mode="lines", name=best, line=dict(color=BLUE, width=2),
                    hovertemplate=f"{best} %{{y:.3f}}<extra></extra>")
    fig.add_scatter(x=pred.date, y=pred["Banister (fitted)"], mode="lines", name="Banister (fitted)",
                    line=dict(color=ORANGE, width=2), hovertemplate="Banister %{y:.3f}<extra></extra>")
    fig = _layout(fig, "Held-out sessions: actual vs predicted efficiency", "metres per heartbeat")
    fig.update_layout(legend=dict(y=-0.15, yanchor="top", x=0, xanchor="left"))    # long names: keep off the title
    return fig
