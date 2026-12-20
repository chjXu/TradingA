"""研究图表，输入均为已计算好的序列。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLORS = ("#2DD4BF", "#739FF5", "#EEB369", "#B6A2FA", "#FF717B", "#48B9EB")
LOSS = "#38D299"
GAIN = "#FF737C"
GRID = "#293A4B"


def _style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height,
        margin=dict(l=12, r=16, t=32, b=10), hovermode="x unified",
        legend=dict(orientation="h", y=1.015, yanchor="bottom", x=0),
        colorway=COLORS, font=dict(size=12, color="#9FB2C6"),
        hoverlabel=dict(bgcolor="#1B2938", font_size=13, font_color="#E5EDF7"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#485D73", automargin=True)
    return fig


def line_chart(frame: pd.DataFrame, *, percent=True, height=330, stacked=False):
    fig = go.Figure()
    for name, series in frame.items():
        fig.add_scatter(x=frame.index, y=series, name=name, mode="lines",
                        stackgroup="holdings" if stacked else None,
                        line=dict(width=1 if stacked else 2),
                        hovertemplate="%{y:.2%}<extra></extra>" if percent else
                                      "%{y:,.2f}<extra></extra>")
    if percent:
        fig.update_yaxes(tickformat=".0%")
    return _style(fig, height)


def performance(daily: pd.DataFrame, benchmark: str, *, amount: bool = False):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        row_heights=[0.72, 0.28])
    series = daily.equity if amount else daily.nav - 1
    fig.add_trace(go.Scatter(
        x=daily.index, y=series, name="组合资产" if amount else "策略收益",
        mode="lines", line=dict(width=2.4, color=COLORS[0]),
        hovertemplate="¥%{y:,.2f}<extra></extra>" if amount else "%{y:+.2%}<extra></extra>",
    ), 1, 1)
    if "benchmark" in daily and not amount:
        fig.add_trace(go.Scatter(
            x=daily.index, y=daily.benchmark - 1, name=benchmark,
            mode="lines", line=dict(width=1.7, color=COLORS[1], dash="dot"),
            hovertemplate="%{y:+.2%}<extra></extra>",
        ), 1, 1)
    fig.add_trace(go.Scatter(
        x=daily.index, y=daily.drawdown, name="策略回撤", mode="lines",
        line=dict(color=LOSS, width=1.4), fill="tozeroy", fillcolor="rgba(56,210,153,.14)",
        hovertemplate="%{y:.2%}<extra></extra>",
    ), 2, 1)
    fig.update_layout(hoversubplots="axis")
    fig.update_yaxes(tickformat=",.0f" if amount else ".0%", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1, rangemode="tozero")
    fig.update_xaxes(hoverformat="%Y-%m-%d", tickformat="%Y-%m")
    return _style(fig, 435)


def heatmap(matrix, x, y, *, percent=True, lower=False, centered=True):
    values = np.asarray(matrix, dtype=float)
    labels = [[("—" if not np.isfinite(v) else (f"{v:.1%}" if percent else f"{v:.2f}"))
               for v in row] for row in values]
    palette = ["#15644F", "#243548", "#92394A"]
    fig = go.Figure(go.Heatmap(
        z=values, x=x, y=y, colorscale=palette[::-1] if lower else palette,
        zmid=0 if centered else None, xgap=3, ygap=3, showscale=False,
        text=labels, texttemplate="%{text}", hoverongaps=False,
        hovertemplate="%{y} · %{x}　%{text}<extra></extra>",
    ))
    _style(fig, min(760, max(155, 42 * len(y) + 72)))
    fig.update_xaxes(type="category", side="top")
    fig.update_yaxes(type="category", autorange="reversed", showgrid=False)
    fig.update_layout(hovermode="closest")
    return fig
