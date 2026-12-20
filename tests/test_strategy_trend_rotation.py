"""趋势分散轮动的决策、预热、缺行情和成交时点。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant.data.calendar import TradingCalendar
from quant.strategy import TrendRotation, build
from quant.ui.schema import default_params


def path(drift=.002, phase=0., variation=.003, n=150):
    dates = pd.bdate_range("2024-01-02", periods=n)
    steps = np.arange(n)
    return pd.Series(10 * np.cumprod(1 + drift + variation * np.sin(steps + phase)), index=dates)


def context(series, held=(), suspended=()):
    today = max(s.index[-1] for s in series.values())
    # 回测首日的并集日历不包含预热历史。
    return SimpleNamespace(date=today, prev_date=None, held=held, codes=tuple(series),
                           calendar=TradingCalendar.from_sessions(pd.DatetimeIndex([today])),
                           close=lambda code, n: series[code].tail(n),
                           bar=lambda code: {"volume": 0 if code in suspended else 30000})


def test_score_uses_true_sixty_day_returns_and_prestart_history():
    prices = path()
    strategy = build(dict(name="trend_rotation", codes=["A"], **default_params("trend_rotation", ["A"])))
    ctx = context({"A": prices})
    signal, = strategy.select(ctx)
    expected = prices.iloc[-1] / prices.iloc[-61] - 1
    assert signal.momentum == pytest.approx(expected)
    assert signal.score == pytest.approx(expected / prices.pct_change().tail(60).std())
    order, = strategy.on_bar(ctx)
    assert order.code == "A" and order.target_weight == .5


def test_correlation_filter_skips_a_duplicate_and_fills_another_slot():
    prices = {"B": path(), "A": path(), "C": path(.001, phase=2)}
    strategy = TrendRotation(list(prices))
    for values in [prices, dict(reversed(prices.items()))]:
        orders = strategy.on_bar(context(values, held=("B",)))
        assert [(o.code, o.target_weight) for o in orders] == [("B", 0), ("A", .5), ("C", .5)]


def test_missing_session_suspension_or_insufficient_history_is_not_a_signal():
    s = path()
    prices = {"missing": s.drop(s.index[-15]), "stale": s.iloc[:-1], "short": s.tail(119),
              "suspended": s, "flat": s*0+8, "negative": path(-.002)}
    strategy = TrendRotation(list(prices))
    orders = strategy.on_bar(context(prices, held=("negative",), suspended=("suspended",)))
    assert [(o.code, o.target_weight) for o in orders] == [("negative", 0)]


def test_short_reversal_and_long_downtrend_block_otherwise_positive_scores():
    reversal = path()
    reversal.iloc[-1] = reversal.iloc[-21] * .99
    below_ma = path()
    below_ma.iloc[:-61] *= 3
    assert TrendRotation(["A", "B"]).select(context({"A": reversal, "B": below_ma})) == []


def test_higher_absolute_return_can_lose_to_lower_volatility():
    prices = {"risky": path(.003, variation=.020), "stable": path(.001, variation=.002)}
    orders = TrendRotation(list(prices), slots=1).on_bar(context(prices))
    assert [(o.code, o.target_weight) for o in orders] == [("stable", 1.)]


def test_non_rebalance_day_does_not_clear():
    s = path(-.002)
    ctx = context({"A": s}, held=("A",))
    ctx.date, ctx.prev_date = pd.Timestamp("2025-02-06"), pd.Timestamp("2025-02-05")
    ctx.calendar = TradingCalendar()
    assert TrendRotation(["A"]).on_bar(ctx) == []


@pytest.mark.parametrize("options", [{"slots": 0}, {"slots": 1.2}, {"slots": True},
                                     {"lookback": 20}, {"lookback": 120}, {"cycle": "sometimes"}])
def test_invalid_parameters(options):
    with pytest.raises(ValueError):
        TrendRotation(["A"], **options)
