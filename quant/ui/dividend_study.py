"""标普 500 空仓期转投红利 ETF 的离线对照。运行 python -m quant.ui.dividend_study。"""
from dataclasses import replace
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..analytics.summary import sanity_checks, with_metrics
from ..backtest.engine import BacktestEngine
from ..backtest.order import Order
from ..data import treasury
from ..data.snapshot import DailySnapshot
from ..data.vix import validate_vix
from ..strategy.base import Strategy
from ..strategy.vix_sp500 import ExtremePanicVix
from . import runner
from .vix_study import ROOT as VIX_ROOT, profile_example

ROOT = VIX_ROOT / "dividend_idle"
END = "2026-12-15"
CASES = (("2017-08-24", "513500"), ("2024-04-15", "513500"),
         ("2024-04-15", "159655"), ("2015-07-01", "513500"))


class Rotation(ExtremePanicVix):
    name = "极端恐慌型 · 卖出后转入红利"

    def __init__(self, code, idle):
        super().__init__([code], buy_threshold=36, sell_threshold=14)
        self.idle = idle
        self.codes = (code, idle)
        self.cash_dividend_codes = (idle,)

    def _signal(self, ctx, close, reason, buy, sell):
        orders = super()._signal(ctx, close, reason, buy, sell)
        if not orders:
            return []
        if ctx.is_held(self.code):
            return [*orders, Order.target_weight(self.idle, 1., reason=reason + " · 转入红利")]
        if ctx.is_held(self.idle):
            return [Order.clear(self.idle, reason=reason + " · 卖出红利"), *orders]
        return orders


class Hold(Strategy):
    name = "首日开盘买入持有"

    def __init__(self, code):
        super().__init__([code])
        self.opening_orders = (Order.target_weight(code, 1., reason="期初建仓"),)

    def on_bar(self, ctx):
        return []


def dividend_data(code):
    """以不复权成交价记账，使用同区间的前复权价独立核对派息。"""
    df = pd.read_csv(ROOT / f"{code}_raw.csv", index_col="date", parse_dates=True).loc[:END]
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert (df[["open", "close", "high", "low", "volume"]] > 0).all().all()
    assert (df.high >= df[["open", "close"]].max(axis=1)).all()
    assert (df.low <= df[["open", "close"]].min(axis=1)).all()
    df["cash_dividend"] = 0.
    df["dividend_pay_date"] = 0
    for line in (ROOT / f"{code}_distributions.txt").read_text(encoding="utf8").splitlines():
        _, reg, ex, cash, pay = line.split()
        if pd.Timestamp(ex) < df.index[0] or ex > END:
            continue
        amount = float(re.fullmatch(r"每10份派现金([0-9.]+)元", cash)[1]) / 10.
        assert df.index[df.index.get_loc(ex) - 1] == pd.Timestamp(reg) and pay in df.index
        df.loc[ex, "cash_dividend"] = amount
        df.loc[ex, "dividend_pay_date"] = int(pay.replace("-", ""))
    assert (df.cash_dividend > 0).sum() == {"510880": 12, "159545": 10}[code]
    q = pd.read_csv(runner.DEFAULT_CACHE_ROOT / "d_fqt1" / f"{code}.csv",
                    index_col="date", parse_dates=True).loc[df.index[0]:END]
    assert q.index.equals(df.index)
    offset = df.cash_dividend[::-1].cumsum()[::-1] - df.cash_dividend
    np.testing.assert_allclose(df.close - q.close, offset, atol=.0011, rtol=0)
    return df


def compare(start, code, raw):
    spec = replace(profile_example(code=code, start=start), end=END)
    cash = runner.run(spec)
    bond = runner.run(replace(spec, params={**spec.params, "idle_bond": True},
                              common_start=start >= treasury.LISTED))
    if not cash.ok or not bond.ok:
        raise ValueError(cash.failure or bond.failure)
    primary = cash.sample.source.get_bars(code)
    validate_vix(primary.loc[start:END], close_only=True)

    def backtest(strategy, extra=None):
        panel = {code: primary}
        if extra:
            panel[extra] = raw[extra].loc[start:END]
        engine = BacktestEngine(DailySnapshot(None, panel), strategy, initial_cash=spec.initial_cash,
                                cost=runner.cost_model_for(spec.cost_preset), fill=spec.fill,
                                risk=spec.risk, warmup=spec.warmup)
        return with_metrics(engine.run(start=start, end=END))

    results = {"仅持标普": backtest(Hold(code)), "空仓留现金": cash.result, "空仓转511260": bond.result}
    for idle in raw:
        if pd.Timestamp(start) >= raw[idle].index[0]:
            results["空仓转" + idle] = backtest(Rotation(code, idle), idle)
    return results


def idle_returns(result, idle, last_close):
    """空仓资产单笔收益含买卖费用及持有期间确权分红，末段以收盘价估值。"""
    orders = result.fills.loc[result.fills.code == idle].reset_index(drop=True)
    assert all(r.side == ("buy" if i % 2 == 0 else "sell") for i, r in orders.iterrows())
    for i in range(0, len(orders), 2):
        buy = orders.iloc[i]
        paid = buy.gross + buy.commission + buy.transfer_fee + buy.stamp_duty
        closed = i + 1 < len(orders)
        if closed:
            sell = orders.iloc[i + 1]
            assert sell.shares == buy.shares
            end = sell.date
            final = sell.gross - sell.commission - sell.transfer_fee - sell.stamp_duty
        else:
            end = result.end
            final = buy.shares * last_close
        divs = result.dividends
        payout = divs.loc[(divs.ex_date > buy.date) & (divs.ex_date <= end), "amount"].sum() if len(divs) else 0.
        yield dict(空仓资产=idle, 买入日=buy.date, 卖出或截至日=end, 已卖出=closed, 含费成本=round(paid, 2),
                   净卖出或期末市值=round(final, 2), 持有分红=round(payout, 2), 持有收益率=(final + payout) / paid - 1)


def study(output: Path = ROOT):
    raw = {c: dividend_data(c) for c in ("510880", "159545")}
    last = {c: df.loc[END, "close"] for c, df in raw.items()}
    last[treasury.CODE] = treasury.local_bars(runner.DEFAULT_CACHE_ROOT).loc[END, "close"]
    output.mkdir(parents=True, exist_ok=True)
    rows, fills, divs, periods = [], [], [], []
    for start, code in CASES:
        results = compare(start, code, raw)
        ref = results["空仓留现金"].fills[["date", "side"]].reset_index(drop=True)
        calendar = results["空仓转511260"].nav.index
        curves = {}
        for name, r in results.items():
            assert r.start == calendar[0] and r.end == pd.Timestamp(END)
            assert r.n_rejections == 0 and r.nav.index.difference(calendar).empty
            failed = [c.name for c in sanity_checks(r) if c.ok is False]
            if failed:
                raise ValueError(f"{name} 自检失败 {failed}")
            np.testing.assert_allclose(r.equity, r.cash + r.market_value + r.receivable, atol=1e-6, rtol=0)
            if name != "仅持标普":
                actual = r.fills.loc[r.fills.code == code, ["date", "side"]].reset_index(drop=True)
                pd.testing.assert_frame_equal(ref, actual)
            if name.startswith("空仓转"):
                idle = name[-6:]
                periods.extend(dict(标普代码=code, 回测起点=start, **row)
                               for row in idle_returns(r, idle, last[idle]))
            nav = r.nav.reindex(calendar).ffill()
            curves[name] = nav
            draw = nav / nav.cummax().clip(lower=1.) - 1
            peak = nav.loc[:draw.idxmin()].idxmax()
            rows.append(dict(开始=start, 结束=END, 标普代码=code, 方案=name, 累计收益=r.total_return,
                             最大回撤=draw.min(), 回撤峰值日=peak.date(), 回撤谷底日=draw.idxmin().date(),
                             成交笔数=r.n_fills, 成本=r.total_costs,
                             空仓资产已确认分红=0 if r.dividends.empty else r.dividends.amount.sum(),
                             末日持仓=",".join(r.weights.columns[r.weights.iloc[-1] > .001]),
                             持标普交易日占比=(r.weights[code] > 0).mean()))
            fills.append(r.fills.assign(起始=start, 标普代码=code, 方案=name))
            if not r.dividends.empty:
                divs.append(r.dividends.assign(起始=start, 标普代码=code, 方案=name))
        pd.DataFrame(curves).to_csv(output / f"nav_{code}_{start}.csv", encoding="utf-8-sig", index_label="日期")
    for name, frame in (("summary", pd.DataFrame(rows)), ("fills", pd.concat(fills)),
                        ("dividends", pd.concat(divs)), ("idle_returns", pd.DataFrame(periods))):
        frame.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    study()
