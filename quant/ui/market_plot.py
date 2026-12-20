"""本地日线及合成周期的价量图。全历史预热，可见区间独立定标。"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from . import market, presets
from .charts import GAIN as UP_COLOR, LOSS as DOWN_COLOR

MA_COLORS = {5: "#E7EAF5", 10: "#FFCC51", 20: "#EF87F4", 30: "#5DDAE9", 60: "#FF975B"}
BOLL_COLORS = {"upper": "#EF87F4", "mid": "#FFCC51", "lower": "#5DDAE9"}
CONFIG = dict(displayModeBar=False, scrollZoom=True, doubleClick="reset",
              responsive=True, displaylogo=False)


def validate_bars(frame, *, adjusted: bool = False) -> None:
    """合并周线前先检查原始日线，避免合并掩盖异常。"""
    if frame is None or frame.empty:
        raise ValueError("没有可显示的本地行情。")
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique or frame.index.hasnans:
        raise ValueError("日线日期需要按交易日递增且不重复。")
    prices = frame[["open", "high", "low", "close"]]
    invalid = (~np.isfinite(prices).all(axis=1)
               | (prices.high < prices.max(axis=1)) | (prices.low > prices.min(axis=1))
               | ~np.isfinite(frame.volume) | (frame.volume < 0))
    # 前复权缓存可能包含低于零的早期价格；只在未复权序列上要求严格正数。
    if not adjusted:
        invalid |= (prices <= 0).any(axis=1)
    if invalid.any():
        raise ValueError(f"{frame.index[invalid][0]:%Y-%m-%d} 的开高低收或成交量异常，请检查本地缓存。")


def _overlays(view):
    if view.overlay == presets.OVERLAY_BOLL:
        return [(f"BOLL-{k}", s, BOLL_COLORS[k])
                for k, s in market.bollinger_bands(view.frame).items()]
    return [(f"MA{n}", s, MA_COLORS[n]) for n, s in market.moving_averages(view.frame).items()]


def _limits(low, high, lines, window):
    # 只取窗口内的影线和实际绘制的指标。预热期 NaN 不参与，真实极值不截尾。
    floor, ceiling = float(low.iloc[window].min()), float(high.iloc[window].max())
    for series in lines:
        part = series.iloc[window].dropna()
        if not part.empty:
            floor, ceiling = min(floor, float(part.min())), max(ceiling, float(part.max()))
    pad = (ceiling - floor) * .085 or max(abs(ceiling) * .005, .001)
    return [floor - pad, ceiling + pad]


def build(view: market.PanelView) -> go.Figure:
    frame = view.frame
    validate_bars(frame, adjusted=view.fqt == 1)
    start, end = market.view_indices(frame, view.period)
    window = slice(start, end + 1)
    overlays = _overlays(view)
    volumes = market.volume_moving_averages(frame)
    price_range = _limits(frame.low, frame.high, [s for _, s, _ in overlays], window)
    peak = max([float(frame.volume.iloc[window].max())] +
               [float(s.iloc[window].max()) for s in volumes.values()])
    volume_range = [0, peak * 1.12 or 1]
    dates = frame.index.strftime("%Y-%m-%d").tolist()
    # 显式列表保留分类日期与每条曲线的逐项对应，悬停无需解码二进制数组。
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[.76, .24], vertical_spacing=.09)
    candle = go.Candlestick(
        x=dates, **{c: frame[c].tolist() for c in ("open", "high", "low", "close")},
        increasing=dict(line=dict(color=UP_COLOR, width=1.4), fillcolor="#15212E"),
        decreasing=dict(line=dict(color=DOWN_COLOR, width=1.25), fillcolor=DOWN_COLOR),
        whiskerwidth=0, name=f"{view.code} {view.name}",
    )
    fig.add_trace(candle, row=1, col=1)

    def line(name, series, color, row):
        fig.add_trace(go.Scatter(
            x=dates, y=series.tolist(), mode="lines", connectgaps=False,
            line=dict(color=color, width=1.3 if row == 1 else 1.1), name=name,
        ), row=row, col=1)

    for name, series, color in overlays:
        line(name, series, color, 1)
    colors = np.where(frame.close >= frame.open, UP_COLOR, DOWN_COLOR).tolist()
    fig.add_trace(go.Bar(x=dates, y=frame.volume.tolist(), name="成交量",
                         marker=dict(color=colors, line_width=0)), row=2, col=1)
    for n, series in volumes.items():
        line(f"量MA{n}", series, MA_COLORS[n], 2)

    # Plotly 的 autorange 会取全历史。交互后由同页脚本按可见范围更新价轴和量轴。
    fig.update_traces(showlegend=False, hoverinfo="none")
    fig.update_xaxes(type="category", range=[start - .5, end + .5], autorange=False,
                     rangeslider_visible=False, showgrid=True, gridcolor="#233446",
                     tickangle=0, tickfont_size=11, showline=True, linecolor="#425364",
                     showspikes=False, zeroline=False)
    fig.update_yaxes(type="linear", fixedrange=True, autorange=False, side="right",
                     ticklabelposition="outside", ticks="outside", ticklen=5, tickcolor="#415369",
                     gridcolor="#314253", griddash="dot", zeroline=False, showspikes=False)
    fig.update_layout(
        template="none", showlegend=False, hovermode="x", dragmode="pan", bargap=.36,
        font=dict(family="Segoe UI, Microsoft YaHei, sans-serif", size=12, color="#B5C5D6"),
        margin=dict(l=9, r=78, t=7, b=30, autoexpand=False),
        paper_bgcolor="#15212E", plot_bgcolor="#15212E",
        yaxis=dict(range=price_range, nticks=8),
        yaxis2=dict(range=volume_range, nticks=4, rangemode="tozero"),
        meta=dict(etf=view.panel.title == "ETF", period=view.period.label, defaultWindow=[start, end]),
    )
    return fig


@lru_cache(maxsize=1)
def _template():
    # 使用已安装的 Plotly，离线运行。脚本只包含本工程代码和固定的库文件。
    template = Path(__file__).with_name("market_plot.html").read_text(encoding="utf-8")
    script = Path(__file__).with_name("market_plot.js").read_text(encoding="utf-8")
    return template.replace("/* PLOTLY */", get_plotlyjs()).replace("/* CHART */", script)


def chart_html(fig):
    # HTML 中行情数据只放在 JSON 节点，不允许名称中的特殊字符结束 script。
    payload = fig.to_json().replace("<", r"\u003c")
    return _template().replace("CONFIG_JSON", json.dumps(CONFIG)).replace("FIGURE_JSON", payload)
