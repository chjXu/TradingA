"""事件驱动回测引擎。

主循环只走**交易日**，每个交易日固定做六件事：

    1. 推进数据游标          portal.advance(dt)     ← 先喂数据，再问策略
    2. 撮合上一批挂单        broker.execute_pending(dt)  ← T 日开盘价
    3. 盯市                  portfolio.mark(closes)     ← T 日收盘价
    4. 问策略                strategy.on_bar(ctx)       ← 只能看到 T 日收盘
    5. 挂单                  broker.submit(orders, dt)  ← T+1 开盘成交
    6. 记录 / 结算 / 校验    recorder.snapshot(dt)

第 2 步与第 4 步的顺序就是**前视偏差的分界线**。旧代码在 T 日收盘算信号、
按 T 日开盘价成交——当日开盘发生在收盘之前，这个价格在决策时刻还不存在。
`fill='next_open'` 把它改成"T 日收盘决策、T+1 开盘成交"，物理上可执行。

非交易日不空转：引擎只跑交易日，输出时再用 `ffill` 补满自然日网格
（见 `recorder._carry_forward`）。数学上与旧代码逐自然日推进等价。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Literal, Mapping, Sequence

import pandas as pd

from ..data.base import DataSource
from ..data.calendar import TradingCalendar, make_calendar
from ..data.instrument import Instrument
from ..data.portal import DataPortal
from ..exceptions import ConfigError
from ..portfolio.cost import CostModel
from ..portfolio.portfolio import Portfolio
from ..strategy.base import MarketSlice, RunContext, Strategy
from ..utils import normalize_date
from .broker import Broker, TradingRules
from .manifest import BacktestSpec, RunManifest
from .recorder import BacktestResult, Recorder
from .risk import RiskLimits, RiskManager

__all__ = ["BacktestEngine", "FillMode"]

FillMode = Literal["next_open", "same_close", "legacy"]

#: 成交模式 → (是否在策略决策**之前**撮合, 用哪个价格字段成交)
#:
#: `next_open` 是默认，也是唯一物理可执行的模式。
#: `legacy` 复刻旧代码"当日收盘算信号、当日开盘成交"的语义，
#: **只用于新旧对账**——它读的是决策时刻还不存在的价格。
_FILL_MODES: dict[str, tuple[bool, str]] = {
    "next_open": (True, "open"),
    "same_close": (False, "close"),
    "legacy": (False, "open"),
}

_BAR_FIELDS = ("open", "high", "low", "close", "volume")


class BacktestEngine:
    """把数据、策略、撮合、记录串起来的那条线。

    典型用法：

    >>> from quant.data.synthetic import SyntheticSource
    >>> from quant.strategy.buy_and_hold import BuyAndHold
    >>> source = SyntheticSource(["A", "B"], "2022-01-01", "2023-12-31")
    >>> engine = BacktestEngine(source, BuyAndHold(["A", "B"]))
    >>> result = engine.run()                       # doctest: +SKIP
    """

    def __init__(
        self,
        source: DataSource | DataPortal,
        strategy: Strategy,
        *,
        initial_cash: float = 1_000_000.0,
        cost: CostModel | None = None,
        rules: TradingRules | None = None,
        calendar: TradingCalendar | None = None,
        calendar_mode: str = "union",
        benchmark: str | None = None,
        risk_free_rate: float = 0.02,
        fill: FillMode = "next_open",
        warmup: int | object = 0,
        verbose: bool = False,
        risk: RiskLimits | None = None,
    ) -> None:
        if fill not in _FILL_MODES:
            raise ConfigError(
                f"未知的成交模式 {fill!r}，可选 {sorted(_FILL_MODES)}"
            )
        if benchmark is not None and benchmark in strategy.codes:
            raise ConfigError(
                f"基准 {benchmark!r} 不能同时是策略交易的标的——它会混进净值里"
            )

        self.source = source
        self.strategy = strategy
        self.initial_cash = float(initial_cash)
        self.cost = cost or CostModel()
        self.rules = rules or TradingRules()
        self.calendar = calendar
        self.calendar_mode = calendar_mode
        self.benchmark = benchmark
        self.risk_free_rate = float(risk_free_rate)
        self.fill = fill
        self.warmup = warmup
        self.verbose = verbose
        self.risk = risk or RiskLimits()

        #: 每日全市场收盘价的最新值（停牌日沿用上一个有效价），
        #: 供涨跌停判定使用——`prev_close` 必须是真正的"前收盘"。
        self._last_closes: dict[str, float] = {}
        #: 标的信息只解析一次。`Instrument` 是 frozen 的，可以安全共享。
        self._instruments: dict[str, Instrument] = {
            code: Instrument.from_code(code) for code in strategy.codes
        }

    # ------------------------------------------------------------ 主循环

    def run(self, start=None, end=None) -> BacktestResult:
        portal = self._make_portal(start, end)
        calendar = portal.calendar
        sessions = portal.sessions

        portfolio = Portfolio(initial_cash=self.initial_cash)
        broker = Broker(portfolio, cost=self.cost, rules=self.rules,
                        fill_field=_FILL_MODES[self.fill][1],
                        instrument_of=self._instrument_of)
        recorder = Recorder(self.initial_cash)
        risk = RiskManager(self.risk, self.initial_cash)
        self._last_closes.clear()
        for code in self.strategy.codes:
            prior = portal.raw(code)
            if not prior.empty:
                prior = prior.loc[prior.index < sessions[0]]
                if not prior.empty:
                    self._last_closes[code] = float(prior["close"].iloc[-1])

        run_ctx = RunContext(
            codes=self.strategy.codes, start=sessions[0], end=sessions[-1],
            calendar=calendar, log=self._log,
        )
        self.strategy.on_start(run_ctx)

        execute_first = _FILL_MODES[self.fill][0]
        # 首次建仓方向与权重在读取行情前已固定。后续信号仍只能在收盘后产生。
        opening = getattr(self.strategy, "opening_orders", ())
        # 仅显式使用不复权价格的标的派息。其余标的继续使用原前复权口径。
        distributions = {}
        for code in getattr(self.strategy, "cash_dividend_codes", ()):
            frame = portal.raw(code)
            for day, row in frame.loc[frame.cash_dividend > 0].iterrows():
                pay = pd.to_datetime(int(row.dividend_pay_date), format="%Y%m%d")
                distributions.setdefault(day, []).append((code, row.cash_dividend, pay))
        dividends = []
        payments = {}
        if opening and self.fill != "next_open":
            raise ConfigError("起始日开盘建仓需使用次日开盘成交模式。")
        prev_date: pd.Timestamp | None = None

        for dt in sessions:
            # 除息日开盘前按昨日持仓确权，随后即使卖出也能在发放日收到现金。
            for code, per_share, pay in distributions.get(dt, ()):
                amount = portfolio.accrue_dividend(code, per_share)
                if amount:
                    dividends.append((code, dt, pay, portfolio.position(code).shares, per_share, amount))
                    payments[pay] = payments.get(pay, 0.) + amount
            if dt in payments:
                portfolio.pay_dividend(payments.pop(dt))
            view = portal.advance(dt)
            bars = self._bars_on(portal, dt)
            closes = {code: float(bar["close"]) for code, bar in bars.items()}

            day_fills = []
            if execute_first:
                if opening and all(o.code in bars and bars[o.code]["volume"] > 0 for o in opening):
                    initial = risk.apply(dt, portfolio.view(), opening)
                    prices = {o.code: bars[o.code]["open"] for o in opening}
                    broker.submit(initial, dt, prices)
                    opening = ()
                day_fills = self._execute(broker, recorder, dt, bars, closes)

            portfolio.mark(closes)

            account = portfolio.view()
            orders = self.strategy.on_bar(MarketSlice(
                date=dt, prev_date=prev_date, history=view,
                portfolio=account, codes=self.strategy.codes,
                calendar=calendar,
            ))
            orders = risk.apply(dt, account, orders or ())

            if orders:
                broker.submit(orders, dt, closes, next_session=execute_first)

            if not execute_first:
                # same_close / legacy：当日决策当日成交。legacy 用的是当日
                # **开盘**价，即决策时刻已经过去的价格——这正是要复刻的偏差。
                day_fills = self._execute(broker, recorder, dt, bars, closes)
                portfolio.mark(closes)

            recorder.snapshot(dt, portfolio, day_fills)
            portfolio.settle()
            portfolio.check_invariant()

            self._last_closes.update(closes)
            prev_date = dt
            if self.verbose:
                self._log(f"{dt:%Y-%m-%d}  净值 {portfolio.equity:>14,.2f}  "
                          f"持仓 {len(portfolio.positions)}  "
                          f"成交 {len(day_fills)}")

        # 最后一批挂单没有下一个交易日可以成交，显式撤掉并留痕，
        # 否则"回测最后一天下的单去哪了"会变成一个查不出来的问题。
        dangling = broker.pending_orders
        if dangling:
            self._log(f"回测结束，撤销 {len(dangling)} 笔无法成交的挂单")
        broker.cancel_all(sessions[-1])

        # 预留金泄漏是**静默**的：它不会让任何一次计算出错，只会让此后每一天的
        # 可用现金都少一截，策略于是系统性地买不足，而回测照常跑完。
        # `reserve()` 的截断保证了 `reserved <= cash` 恒真（所以那条检查没意义），
        # 但"预留到底有没有被释放"只能在这里查——收尾时它必须是 0。
        if abs(portfolio.reserved_cash) > 1e-6:
            raise AssertionError(
                f"回测结束仍有 {portfolio.reserved_cash:,.2f} 预留金未释放，"
                "说明某处只预留不解锁，可用现金会被永久占住"
            )

        self.strategy.on_finish(run_ctx)

        manifest_spec = BacktestSpec.capture(
            strategy=self.strategy,
            start=sessions[0],
            end=sessions[-1],
            initial_cash=self.initial_cash,
            benchmark=self.benchmark,
            risk_free_rate=self.risk_free_rate,
            fill=self.fill,
            warmup=self.warmup,
            calendar_mode=(type(calendar).__qualname__ if self.calendar else self.calendar_mode),
            cost_model=self.cost,
            trading_rules=self.rules,
            risk_limits=self.risk,
        )
        manifest = RunManifest.create(
            spec=manifest_spec,
            portal=portal,
            source=portal.source,
            strategy=self.strategy,
        )

        result = recorder.finish(
            strategy_name=type(self.strategy).__name__,
            start=sessions[0], end=sessions[-1],
            diagnostics=self._diagnostics(portfolio, broker, dangling),
            manifest=manifest,
        )
        result = replace(
            result,
            dividends=pd.DataFrame(dividends, columns=[
                "code", "ex_date", "pay_date", "shares", "per_share", "amount",
            ]),
            orders=pd.DataFrame(broker.order_log, columns=[
                "order_id", "submitted", "date", "code", "side", "requested",
                "filled", "status", "reason", "detail",
            ]),
            risk_events=pd.DataFrame(risk.events, columns=[
                "date", "code", "action", "before", "after",
            ]),
        )
        return self._attach_benchmark(result, portal, sessions)

    # ------------------------------------------------------------ 内部

    def _execute(self, broker, recorder, dt, bars, closes) -> list:
        report = broker.execute_pending(dt, bars, prev_closes=self._last_closes)
        recorder.record_fills(report.fills, report.rejections)
        return report.fills

    def _bars_on(self, portal: DataPortal, dt: pd.Timestamp) -> dict[str, dict]:
        """取 `dt` 当日全部标的的 bar。停牌/未上市的标的不在结果里。"""
        bars: dict[str, dict] = {}
        for code in portal.codes:
            bar = portal.bar_on(dt, code)
            if bar is None:
                continue
            bars[code] = {field: float(bar[field]) for field in _BAR_FIELDS}
        return bars

    def _instrument_of(self, code: str) -> Instrument:
        return self._instruments.get(code) or Instrument.from_code(code)

    def _make_portal(self, start, end) -> DataPortal:
        if isinstance(self.source, DataPortal):
            return self.source

        if start is None or end is None:
            # 数据源没声明区间时，用标的自带的交易日并集兜底——
            # 对任何 DataSource 都成立，不需要为每种源写一个分支。
            fallback_start, fallback_end = self._infer_range()
            start = normalize_date(start) if start is not None else fallback_start
            end = normalize_date(end) if end is not None else fallback_end
        calendar = self.calendar or self._make_calendar(start, end)
        data_start = self._resolve_warmup(start)

        codes = list(self.strategy.codes)
        if self.benchmark and self.benchmark not in codes:
            # 基准只参与取数与对齐，不参与交易——它不在 strategy.codes 里，
            # 所以不会被下单，也不会出现在持仓表里。
            codes = codes + [self.benchmark]

        return DataPortal(self.source, codes, calendar, start, end,
                          warmup=data_start)

    def _resolve_warmup(self, start: pd.Timestamp) -> pd.Timestamp:
        """把预热窗口解析成一个具体日期。

        这里**不能用并集日历**往前推：并集日历的第一天就是数据的第一天，
        再往前一步就越界了（这正是"预热设了却没生效"的原因）。改用节假日表
        日历——它按规则回推，不受已有数据范围的限制。
        """
        if not self.warmup:
            return start
        if isinstance(self.warmup, int):
            if self.warmup <= 0:
                return start
            try:
                return (self.calendar or TradingCalendar()).prev_session(start, self.warmup)
            except (IndexError, ValueError):
                return start
        return min(normalize_date(self.warmup), start)

    def _infer_range(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """从数据源推断回测区间。优先用源自己声明的，其次看实际有哪些交易日。"""
        declared = (getattr(self.source, "start", None), getattr(self.source, "end", None))
        if declared[0] is not None and declared[1] is not None:
            return normalize_date(declared[0]), normalize_date(declared[1])
        sessions = self.source.sessions(list(self.strategy.codes))
        return normalize_date(sessions[0]), normalize_date(sessions[-1])

    def _make_calendar(self, start, end) -> TradingCalendar:
        mode = self.calendar_mode
        if mode == "union":
            # 真实回测里最可靠的日历来源是数据本身的并集：不需要维护节假日表，
            # 也不可能因表过期而出错。
            return make_calendar("union", sessions=self.source.sessions(
                list(self.strategy.codes), start, end))
        return make_calendar(mode)

    def _attach_benchmark(self, result: BacktestResult, portal: DataPortal,
                          sessions) -> BacktestResult:
        """把基准挂到结果上，归一化到起点为 1。

        ★ 归一化的基准必须取**第一个有效值**，不能取 `iloc[0]`。

        基准晚上市是常态——本仓库的三个标的里就有一个从 2023-09 才有数据。
        这时对齐后的序列在开头是一段 NaN，`aligned.iloc[0]` 也是 NaN，
        而任何数除以 NaN 都是 NaN：**整条基准曲线会变成 NaN**，
        阿尔法、贝塔、信息比率随之全变成 `nan`，但每一个都"算完了"，
        不报任何错。基准看起来挂上了，实际上一整列都是空的。

        取第一个有效值归一化，开头那段 NaN 原样保留：那段区间里基准
        根本不存在，"假装它在原地不动"是没有依据的。绩效计算自然会
        只取两者都有的区间（`benchmark._pair` 的 `dropna`）。
        """
        if not self.benchmark:
            return result
        frame = portal.raw(self.benchmark)
        if len(frame) == 0:
            self._log(f"基准 {self.benchmark} 没有数据，跳过对齐")
            return result

        grid = result.equity_natural.index
        series = frame["close"].loc[sessions[0]:sessions[-1]].dropna()
        aligned = series.reindex(grid.union(series.index)).ffill().reindex(grid)
        # 预热行情不能补齐开头，已中断的基准也不能无限延长。
        if not series.empty:
            aligned.loc[aligned.index > series.index[-1]] = float("nan")

        first_valid = aligned.first_valid_index()
        if first_valid is None:
            self._log(f"基准 {self.benchmark} 在整个区间内没有数据，跳过对齐")
            return result
        if first_valid != grid[0]:
            self._log(f"基准 {self.benchmark} 从 {first_valid:%Y-%m-%d} 才有数据，"
                      f"此前的 {int(aligned.isna().sum())} 天不参与绩效对比")

        return replace(result, benchmark=aligned / float(aligned.loc[first_valid]))

    def _diagnostics(self, portfolio, broker, dangling) -> dict:
        """写进报告首页的自检块。

        这些不是装饰——每一条都对应一个旧代码缺失的校验，任一条异常都说明
        回测结果不该被采信。
        """
        return {
            "fill_mode": self.fill,
            "n_fills": len(broker.fills),
            "n_rejections": len(broker.rejections),
            "rejection_reasons": _count_reasons(broker.rejections),
            "dangling_orders": len(dangling),
            "total_fees": portfolio.total_fees,
            "realized_pnl": portfolio.realized_pnl,
            "final_cash": portfolio.cash,
            "final_market_value": portfolio.market_value,
            "reserved_cash": portfolio.reserved_cash,
            "identity_ok": True,          # 走到这里说明逐日校验都通过了
        }

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)


def _count_reasons(rejections) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in rejections:
        key = r.reason.split("：")[0].split("，")[0]
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
