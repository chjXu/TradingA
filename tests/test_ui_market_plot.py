"""针对行情图的离线回归。测试数据覆盖窗口外的极值和窗口内的异常量。"""
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("plotly")
from quant.ui import market, market_plot, presets


def sample(n=180):
    days = pd.bdate_range("2025-01-02", periods=n)
    return pd.DataFrame({"open": 11.5, "high": 12., "low": 11., "close": 11.75,
                         "volume": 1000.}, index=days)


def view(frame, overlay=presets.OVERLAY_MA):
    panel = presets.MarketPanel("个股", (("000001", "本地样本"),))
    return market.PanelView(panel, "000001", "本地样本", market.DEFAULT_PERIOD,
                            overlay, frame, None, None, 1)


def test_axes_use_only_the_visible_span_and_preserve_every_bar():
    f = sample()
    f.iloc[0] = [8, 120, 1, 9, 1e10]
    f.iloc[-2] = [11.8, 12.51, 11.13, 11.5, 2200]
    f.iloc[-1] = [11, 12.2, 10.85, 11.8, 200]
    start, end = market.view_indices(f)
    fig = market_plot.build(view(f))
    p, v = fig.layout.yaxis, fig.layout.yaxis2
    assert p.range[0] < 10.85 and p.range[1] > 12.51
    assert p.range[0] > 10 and p.range[1] < 13
    assert v.range[0] == 0 and 2200 < v.range[1] < 3000
    assert not p.autorange and not v.autorange and p.fixedrange and v.fixedrange
    assert p.domain[0] > v.domain[1]
    assert fig.layout.xaxis.range == fig.layout.xaxis2.range == (start-.5, end+.5)
    assert fig.layout.xaxis.matches == "x2"
    assert fig.layout.meta["defaultWindow"] == [start, end]
    candle = fig.data[0]
    assert list(candle.x) == f.index.strftime("%Y-%m-%d").tolist()
    for key in ["open", "high", "low", "close"]:
        np.testing.assert_array_equal(getattr(candle, key), f[key])
    for t in fig.data:
        assert t.x == candle.x
        if t.type == "bar" or t.name.startswith("量MA"):
            assert (t.xaxis, t.yaxis) == ("x2", "y2")
        else:
            assert (t.xaxis, t.yaxis) == ("x", "y")
    bar = next(t for t in fig.data if t.type == "bar")
    np.testing.assert_array_equal(bar.y, f.volume)
    assert list(bar.marker.color[-2:]) == [market_plot.DOWN_COLOR, market_plot.UP_COLOR]


@pytest.mark.parametrize("overlay", presets.OVERLAYS)
def test_visible_indicators_include_history_before_first_candle(overlay):
    f = sample()
    start = market.view_indices(f)[0]
    f.iloc[start-1] = [90, 105, 80, 95, 1_000_000]
    fig = market_plot.build(view(f, overlay))
    for trace in fig.data:
        if trace.type != "scatter":
            continue
        y = np.asarray(trace.y)[start:]
        assert np.isfinite(y[0])
        axis = fig.layout.yaxis if trace.yaxis == "y" else fig.layout.yaxis2
        assert axis.range[0] <= y.min() <= y.max() <= axis.range[1]
    assert fig.layout.yaxis2.range[1] < 1_000_000
    if overlay == presets.OVERLAY_MA:
        ma60 = next(t for t in fig.data if t.name == "MA60")
        assert ma60.y[start] == pytest.approx(f.close.iloc[start-59:start+1].mean())


def test_one_flat_bar_and_zero_volume_have_non_degenerate_axes():
    f = sample(1)
    f.iloc[0] = [1.033, 1.033, 1.033, 1.033, 0.]
    fig = market_plot.build(view(f))
    assert fig.layout.xaxis.range == (-.5, .5)
    assert 1 < fig.layout.yaxis.range[0] < 1.033 < fig.layout.yaxis.range[1] < 1.1
    assert fig.layout.yaxis2.range == (0, 1)
    assert json.loads(fig.to_json())["data"][1]["y"] == [None]


@pytest.mark.parametrize("frame", [None, sample(0)])
def test_empty_does_not_build_a_chart(frame):
    with pytest.raises(ValueError, match="没有可显示"):
        market_plot.build(view(frame))


@pytest.mark.parametrize(("key", "value"), [
    ("open", 12.2), ("low", 11.6), ("high", 11.4), ("close", 0),
    ("low", np.nan), ("high", np.inf), ("volume", -1), ("volume", np.inf),
])
def test_bad_prices_or_volume_are_flagged_with_the_source_date(key, value):
    f = sample(3)
    f.loc[f.index[1], key] = value
    with pytest.raises(ValueError, match="2025-01-03"):
        market_plot.validate_bars(f)


def test_browser_interaction_logic_matches_server_axes_and_ohlcv():
    node = shutil.which("node")
    if not node:
        pytest.skip("交互逻辑测试需要本机已有的 Node")
    f = sample()
    f.iloc[0] = [8, 120, 1, 9, 1e10]
    f.iloc[-2] = [12.1, 12.5, 11.4, 12., 10000]
    f.iloc[-1] = [11.5, 11.9, 11.3, 11.7, 5.]
    fig = market_plot.build(view(f))
    result = subprocess.run([node, str(Path(__file__).with_name("market_interactions.cjs"))],
                            input=fig.to_json(), capture_output=True, text=True, encoding="utf-8",
                            timeout=15)
    assert result.returncode == 0, result.stderr


def test_adjusted_nonpositive_prices_are_preserved_without_misleading_change():
    f = sample(3)
    f.iloc[0] = [-1., -.4, -1.2, -.5, 800.]
    f.iloc[1] = [.1, .2, -.1, 0., 900.]
    with pytest.raises(ValueError):
        market_plot.validate_bars(f)
    item = view(f)
    fig = market_plot.build(replace(item, fqt=1))
    assert fig.data[0].low[0] == -1.2
    assert fig.layout.yaxis.range[0] < -1.2
    assert market.last_quote(f.iloc[:2]).change is None
    assert market.last_quote(f).change is None
