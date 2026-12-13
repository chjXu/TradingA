from __future__ import annotations

import pytest

from quant.backtest.order import Side
from quant.paper import PaperAccount


def _bar(*, open_: float = 10.0, high: float = 10.4, low: float = 9.8,
         close: float = 10.0, volume: float = 10_000.0) -> dict[str, float]:
    return {
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume,
    }


def test_paper_account_persists_and_enforces_t_plus_one(tmp_path):
    path = tmp_path / "account.json"
    account = PaperAccount(path)
    account.initialize(100_000)

    buy = account.submit(
        "600519", Side.BUY, 100, date="2024-01-02", bar=_bar(), prev_close=9.9,
    )
    assert len(buy.fills) == 1
    assert buy.fills[0].shares == 100
    assert buy.fills[0].cost.explicit_total > 0

    restored = PaperAccount(path)
    assert restored.initialized
    assert restored.portfolio.positions["600519"].shares == 100
    assert restored.portfolio.positions["600519"].available_shares == 0
    assert restored.portfolio.cash == pytest.approx(account.portfolio.cash)

    same_day_sell = restored.submit(
        "600519", Side.SELL, 100, date="2024-01-02", bar=_bar(), prev_close=9.9,
    )
    assert not same_day_sell.fills
    assert "T+1" in same_day_sell.rejections[0].reason

    next_day_sell = restored.submit(
        "600519", Side.SELL, 100, date="2024-01-03",
        bar=_bar(open_=10.5, high=10.7, low=10.3, close=10.5), prev_close=10.0,
    )
    assert len(next_day_sell.fills) == 1
    assert next_day_sell.fills[0].shares == 100
    assert "600519" not in restored.portfolio.positions

    final = PaperAccount(path)
    assert final.portfolio.positions == {}
    assert [row["status"] for row in final.history] == ["成交", "拒单", "成交"]
    final.portfolio.check_invariant()


def test_paper_account_rejects_index_symbols(tmp_path):
    account = PaperAccount(tmp_path / "account.json")
    account.initialize(100_000)

    with pytest.raises(ValueError, match="指数没有可交易份额"):
        account.submit(
            "sh000300", Side.BUY, 100, date="2024-01-02", bar=_bar(), prev_close=9.9,
        )
