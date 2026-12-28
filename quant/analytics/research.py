"""从日终快照和逐笔成交独立还原现金流、风险与收益贡献。"""

from __future__ import annotations

import pandas as pd

from ..backtest.recorder import BacktestResult
from .returns import PERIODS_PER_YEAR


def cash_flows(fills: pd.DataFrame) -> pd.Series:
    """成交价已包含滑点，因此现金只再扣显性费用。"""
    fees = fills[["commission", "stamp_duty", "transfer_fee"]].sum(axis=1)
    return fills["gross"] * fills["side"].map({"buy": -1, "sell": 1}) - fees


def cash_ledger(result: BacktestResult) -> pd.DataFrame:
    frame = pd.DataFrame(index=result.equity.index)
    frame["opening"] = result.cash.shift(1, fill_value=result.initial_cash)
    fills = result.fills
    if fills.empty:
        frame["flow"] = 0.0
    else:
        daily = cash_flows(fills).groupby(fills["date"]).sum()
        frame["flow"] = daily.reindex(frame.index, fill_value=0.0)
    frame["closing"] = result.cash
    frame["difference"] = frame.closing - frame.opening - frame.flow
    if not result.dividends.empty:
        payments = result.dividends.groupby("pay_date").amount.sum()
        frame["dividend"] = payments.reindex(frame.index, fill_value=0.)
        frame["difference"] -= frame.dividend
    return frame


def attribution(result: BacktestResult) -> pd.DataFrame:
    """净贡献 = 期末市值 + 按标的汇总的净现金流。包含已全部卖出的标的。"""
    fills = result.fills
    if fills.empty:
        return pd.DataFrame()
    amounts = fills.assign(flow=cash_flows(fills), fees=fills[
        ["commission", "stamp_duty", "transfer_fee"]].sum(axis=1))
    totals = amounts.groupby("code")[["gross", "fees", "slippage", "flow"]].sum()
    weights = result.weights.reindex(columns=totals.index, fill_value=0.0)
    totals["weight"] = weights.iloc[-1]
    totals["market_value"] = totals.weight * result.final_equity
    totals["pnl"] = totals.market_value + totals.flow
    if not result.dividends.empty:
        income = result.dividends.groupby("code").amount.sum()
        totals["dividend"] = income.reindex(totals.index, fill_value=0.)
        totals["pnl"] += totals.dividend
    totals["contribution"] = totals.pnl / result.initial_cash
    return totals.sort_values("contribution", ascending=False)


def daily_report(result: BacktestResult, window: int = 60) -> pd.DataFrame:
    nav = result.nav
    returns = result.equity / result.equity.shift(1, fill_value=result.initial_cash) - 1
    frame = pd.DataFrame({
        "equity": result.equity, "nav": nav, "return": returns,
        "drawdown": nav / nav.cummax().clip(lower=1.0) - 1,
        "cash": result.cash, "market_value": result.market_value,
        "exposure": result.market_value / result.equity,
        "turnover": result.turnover, "fees": result.fees, "slippage": result.slippage,
        "volatility": returns.iloc[1:].rolling(window).std() * PERIODS_PER_YEAR ** 0.5,
    })
    if result.benchmark is not None:
        frame["benchmark"] = result.benchmark.reindex(nav.index)
    if not result.dividends.empty:
        frame["receivable"] = result.receivable
    return frame.rename_axis("date")


def monthly_returns(daily: pd.DataFrame) -> pd.DataFrame:
    monthly = (1 + daily["return"]).groupby(
        [daily.index.year.rename("年"), daily.index.month.rename("月")]
    ).prod() - 1
    return monthly.unstack().reindex(columns=range(1, 13))
