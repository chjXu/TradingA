from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant.ui import vix_grid as grid


def test_integer_ranges_and_equivalent_thresholds():
    closes = np.array([14., 35., 15., 38.57, 24., 17., 15.])
    groups = grid.signal_groups(closes)
    pairs = [p for group in groups for p in group]
    assert len(pairs) == len(set(pairs)) == 19900
    assert all(1 <= s < b <= 200 for b, s in pairs)
    for group in groups:
        b, s = group[0]
        if b > closes.max():
            assert all(buy > closes.max() for buy, _ in group)
            continue
        for buy, sell in group:
            assert np.array_equal(closes >= buy, closes >= b)
            assert np.array_equal(closes <= sell, closes <= s)
    assert (35, 15) not in next(group for group in groups if (36, 15) in group)
    with pytest.raises(ValueError):
        grid.signal_groups([12., np.nan, 33.])


def test_limit_enforced_before_ranking_at_full_precision():
    frame = pd.DataFrame({
        "买入": [20, 21, 22, 23, 24, 25], "卖出": [10] * 6,
        "累计收益": [.89, .99, .4, .4, .39, .4000001],
        "最大回撤": [-.100000001, 0., -.1, -.08, -.07, -.1],
        "成交笔数": [4, 0, 5, 2, 1, 2],
    })
    assert grid.rank(frame)["买入"].tolist() == [25, 23, 22, 24]
    assert grid.rank(frame, limit=.05).empty


def test_all_ties_are_reported_and_recent_no_trade_remains_visible():
    full = pd.DataFrame({
        "买入": [35, 36, 37], "卖出": [15, 14, 14], "累计收益": [.3, .6, .6],
        "最大回撤": [-.04, -.06, -.06], "成交笔数": [5, 4, 4], "完整买卖": [2, 2, 2],
        "达标": [True, True, True],
    })
    recent = full.copy()
    recent.loc[[1, 2], ["累计收益", "最大回撤", "成交笔数", "完整买卖"]] = 0
    recent.loc[[1, 2], "达标"] = False
    assert grid.winners(full) == [(36, 14), (37, 14)]
    assert grid.winners(recent) == [(35, 15)]
    assert grid.winners(recent.iloc[1:]) == []
    comparison = grid.combined(full, recent)
    assert comparison["买入"].tolist() == [36, 37, 35]
    assert comparison["成交笔数（后段）"].tolist() == [0, 0, 5]


def test_early_period_ignores_later_exits_and_future_drawdown():
    days = pd.date_range("2025-09-11", periods=5)
    result = SimpleNamespace(
        nav=pd.Series([1., 1.25, 1.15, 1.3, .7], index=days),
        weights=pd.DataFrame({grid.CODE: [0., 1., 1., 0., 1.]}, index=days),
        fills=pd.DataFrame(dict(date=days[[1, 3, 4]], side=["buy", "sell", "buy"])),
    )
    train = grid._metrics(result, 3)
    assert train["最大回撤"] == pytest.approx(-.08)
    assert train["累计收益"] == pytest.approx(.15)
    assert train["成交笔数"] == 1 and train["完整买卖"] == 0 and train["期末持仓"]
    assert grid._metrics(result, 5)["最大回撤"] == pytest.approx(.7 / 1.3 - 1)
