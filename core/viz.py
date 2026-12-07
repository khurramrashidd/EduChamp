"""Plotly figures for the UI and Matplotlib PNGs for reports."""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from .branding import BRAND  # noqa: E402
from .data import RESULT_COLORS, RESULTS  # noqa: E402

LEVEL_COLORS = {"High": "#C8423B", "Medium": "#E0A030", "Low": "#3E9B5B"}
GRID = "#e5e7eb"


def _layout(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=44 if title else 12, b=10),
        title=dict(text=title, x=0.01, font=dict(size=15)) if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, Noto Sans, sans-serif", color=BRAND["ink"]),
    )
    return fig


def risk_gauge(risk: float, title: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(risk * 100, 1), number={"suffix": "%", "font": {"size": 40}},
        title={"text": title, "font": {"size": 15}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": BRAND["primary"], "thickness": 0.28},
               "steps": [{"range": [0, 35], "color": "#DDF1E2"}, {"range": [35, 65], "color": "#FBEBC8"},
                         {"range": [65, 100], "color": "#F6D2CF"}]},
    ))
    return _layout(fig, height=260)


def proba_bars(probs: dict, labels: dict, title: str) -> go.Figure:
    order = [r for r in ["Distinction", "Pass", "Fail", "Withdrawn"] if r in probs]
    fig = go.Figure(go.Bar(
        x=[probs[r] * 100 for r in order], y=[labels[r] for r in order], orientation="h",
        marker_color=[RESULT_COLORS[r] for r in order], text=[f"{probs[r] * 100:.0f}%" for r in order],
        textposition="outside", hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_xaxes(range=[0, 105], gridcolor=GRID, ticksuffix="%")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height=250, title=title)


def reasons_figure(rows: pd.DataFrame, title: str) -> go.Figure:
    """rows: label, effect (risk fraction). Positive = raises risk."""
    rows = rows.iloc[::-1]
    colors = ["#C8423B" if e > 0 else "#3E9B5B" for e in rows["effect"]]
    fig = go.Figure(go.Bar(
        x=rows["effect"] * 100, y=rows["label"], orientation="h", marker_color=colors,
        text=[f"{e * 100:+.0f}" for e in rows["effect"]], textposition="outside",
        hovertemplate="%{y}: %{x:+.1f} pts<extra></extra>"))
    lim = max(5.0, float(rows["effect"].abs().max() * 100) * 1.25)
    fig.update_xaxes(range=[-lim, lim], gridcolor=GRID, zeroline=True, zerolinecolor="#888")
    return _layout(fig, height=max(260, 42 * len(rows) + 80), title=title)


def curve_figure(x, y, x_title: str, y_title: str, current_x=None, current_y=None,
                 title: str | None = None) -> go.Figure:
    fig = go.Figure(go.Scatter(x=list(x), y=np.asarray(y) * 100, mode="lines",
                               line=dict(color=BRAND["primary"], width=3),
                               hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
    fig.add_hrect(y0=65, y1=100, fillcolor="#F6D2CF", opacity=0.35, line_width=0)
    fig.add_hrect(y0=35, y1=65, fillcolor="#FBEBC8", opacity=0.35, line_width=0)
    fig.add_hrect(y0=0, y1=35, fillcolor="#DDF1E2", opacity=0.35, line_width=0)
    if current_x is not None:
        fig.add_trace(go.Scatter(x=[current_x], y=[current_y * 100], mode="markers",
                                 marker=dict(size=14, color=BRAND["accent"], line=dict(width=2, color="white")),
                                 hoverinfo="skip", showlegend=False))
    fig.update_xaxes(title=x_title, gridcolor=GRID)
    fig.update_yaxes(title=y_title, range=[0, 100], gridcolor=GRID, ticksuffix="%")
    fig.update_layout(showlegend=False)
    return _layout(fig, height=320, title=title)


def confusion_figure(cm: np.ndarray, labels: list[str], x_title: str, y_title: str) -> go.Figure:
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(cm.sum(1, keepdims=True) > 0, cm / cm.sum(1, keepdims=True) * 100, 0)
    text = [[f"{z[i, j]:.0f}%<br>({cm[i, j]})" for j in range(len(labels))] for i in range(len(labels))]
    fig = go.Figure(go.Heatmap(z=z, x=labels, y=labels, colorscale="Blues", zmin=0, zmax=100, text=text,
                               texttemplate="%{text}", showscale=False,
                               hovertemplate=f"{y_title}: %{{y}}<br>{x_title}: %{{x}}<extra></extra>"))
    fig.update_xaxes(title=x_title, side="bottom")
    fig.update_yaxes(title=y_title, autorange="reversed")
    return _layout(fig, height=400)


def metrics_figure(table: pd.DataFrame, cols: list[str], names: dict, title: str) -> go.Figure:
    palette = [BRAND["primary"], BRAND["accent"], BRAND["green"], "#8E6CC0"]
    fig = go.Figure()
    for c, color in zip(cols, palette):
        fig.add_trace(go.Bar(name=names.get(c, c), x=table["Model"], y=table[c] * 100, marker_color=color,
                             text=[f"{v * 100:.0f}" for v in table[c]], textposition="outside"))
    fig = _layout(fig, height=400, title=title)
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.15, x=0),
                      margin=dict(l=10, r=10, t=44, b=70))
    fig.update_yaxes(range=[0, 105], gridcolor=GRID, ticksuffix="%")
    return fig


def importance_figure(df: pd.DataFrame, title: str, x_title: str) -> go.Figure:
    d = df.iloc[::-1]
    fig = go.Figure(go.Bar(x=d["importance"] * 100, y=d["label"], orientation="h",
                           error_x=dict(type="data", array=d["std"] * 100, color="#999"),
                           marker_color=BRAND["primary"], hovertemplate="%{y}: %{x:.1f} pts<extra></extra>"))
    fig.update_xaxes(title=x_title, gridcolor=GRID)
    return _layout(fig, height=max(320, 30 * len(d) + 90), title=title)


def fairness_figure(table: pd.DataFrame, cols: list[str], names: dict, title: str) -> go.Figure:
    palette = [BRAND["primary"], "#C8423B", BRAND["accent"], BRAND["green"]]
    fig = go.Figure()
    for c, color in zip(cols, palette):
        fig.add_trace(go.Bar(name=names.get(c, c), x=table["Group"], y=table[c] * 100, marker_color=color,
                             hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
    fig = _layout(fig, height=420, title=title)
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.22, x=0),
                      margin=dict(l=10, r=10, t=44, b=90))
    fig.update_yaxes(gridcolor=GRID, ticksuffix="%", range=[0, 100])
    return fig


def level_counts_figure(counts: dict, labels: dict, title: str) -> go.Figure:
    order = ["High", "Medium", "Low"]
    fig = go.Figure(go.Bar(x=[labels[o] for o in order], y=[counts.get(o, 0) for o in order],
                           marker_color=[LEVEL_COLORS[o] for o in order],
                           text=[counts.get(o, 0) for o in order], textposition="outside"))
    fig.update_yaxes(gridcolor=GRID)
    return _layout(fig, height=300, title=title)


def risk_hist_figure(risk: np.ndarray, title: str, x_title: str) -> go.Figure:
    fig = go.Figure(go.Histogram(x=np.asarray(risk) * 100, xbins=dict(start=0, end=100, size=5),
                                 marker_color=BRAND["primary"], opacity=0.85))
    for x0, x1, c in [(0, 35, "#DDF1E2"), (35, 65, "#FBEBC8"), (65, 100, "#F6D2CF")]:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=c, opacity=0.4, line_width=0, layer="below")
    fig.update_xaxes(title=x_title, range=[0, 100], ticksuffix="%", gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    return _layout(fig, height=300, title=title)


def footprint_figure(df: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=df["CO₂ (mg)"], y=df["Balanced acc."] * 100, mode="markers+text", text=df["Model"],
        textposition="top center", marker=dict(size=16 + df["Model size (MB)"].clip(0, 20),
                                               color=BRAND["primary"], opacity=0.8),
        hovertemplate="%{text}<br>%{x:.3f} mg CO₂<br>%{y:.1f}%<extra></extra>"))
    fig.update_xaxes(title="CO₂ (mg, estimated)", gridcolor=GRID)
    fig.update_yaxes(title="Balanced accuracy", ticksuffix="%", gridcolor=GRID)
    return _layout(fig, height=380, title=title)


def legacy_figure(df: pd.DataFrame, title: str) -> go.Figure:
    names = df["Agent Task"].str.replace("_Training", "").str.replace("_", " ")
    fig = go.Figure(go.Bar(x=df["CO₂ (g)"], y=names, orientation="h",
                           marker_color=["#C8423B" if "LSTM" in n else BRAND["green"] for n in names],
                           text=[f"{v:g} g" for v in df["CO₂ (g)"]], textposition="outside"))
    fig.update_xaxes(type="log", title="CO₂ (g, log scale)", gridcolor=GRID)
    return _layout(fig, height=280, title=title)


# ---------------------------------------------------------------- matplotlib PNGs for reports
def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def level_counts_png(counts: dict) -> bytes:
    order = ["High", "Medium", "Low"]
    fig, ax = plt.subplots(figsize=(5, 2.8))
    vals = [counts.get(o, 0) for o in order]
    ax.bar(order, vals, color=[LEVEL_COLORS[o] for o in order])
    for i, v in enumerate(vals):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    ax.set_title("Students by risk level", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    return _png(fig)


def risk_hist_png(risk: np.ndarray) -> bytes:
    fig, ax = plt.subplots(figsize=(6, 2.8))
    for x0, x1, c in [(0, 35, "#DDF1E2"), (35, 65, "#FBEBC8"), (65, 100, "#F6D2CF")]:
        ax.axvspan(x0, x1, color=c, alpha=0.6, lw=0)
    ax.hist(np.asarray(risk) * 100, bins=np.arange(0, 105, 5), color=BRAND["primary"])
    ax.set_xlabel("Risk of Fail or Withdrawn (%)")
    ax.set_ylabel("Students")
    ax.spines[["top", "right"]].set_visible(False)
    return _png(fig)


def proba_png(probs: dict) -> bytes:
    order = [r for r in ["Distinction", "Pass", "Fail", "Withdrawn"] if r in probs]
    fig, ax = plt.subplots(figsize=(5, 2.2))
    ax.barh(order[::-1], [probs[r] * 100 for r in order[::-1]], color=[RESULT_COLORS[r] for r in order[::-1]])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probability (%)")
    ax.spines[["top", "right"]].set_visible(False)
    return _png(fig)


__all__ = [n for n in dir() if not n.startswith("_")] + ["RESULTS"]
