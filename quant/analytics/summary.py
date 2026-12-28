"""把一次回测的全部数字汇总成一张表，外加一份**自检清单**。

## 为什么要有自检清单

因为默认模式（`fill='next_open'` + 真实成本）的结果**没有旧代码可以对**：
旧实现既没有成本、又有前视偏差，两条曲线本来就不该一致。于是验收只能
靠合理性检查——但"合理性检查"如果只是口头约定，就永远没人做。

所以把它写成代码：每条检查知道自己的通过条件，失败时给出**数字和区间**，
而不是一句"看起来不对"。报告首页直接渲染这份清单。

清单刻意分成两类：

* **有牙的（会失败）**：净值恒等式、非交易日平坦、现金不透支、
  权重不超 100%、成本拖累量级。这些都是具体的、可证伪的断言。
* **知情的（只报告）**：换手率、拒单率、未平仓批次。它们没有"正确值"，
  但一个回测如果不报这些，读者就无法判断结果该不该被采信。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import pandas as pd

from ..backtest.recorder import BacktestResult
from . import metrics as _metrics
from . import trades as _trades
from .benchmark import relative_metrics
from .research import attribution, cash_ledger
from .returns import PERIODS_PER_YEAR, to_returns

__all__ = [
    "Check",
    "sanity_checks",
    "summarize",
    "benchmark_metrics",
    "with_metrics",
    "format_summary",
]

#: 现金/预留金允许的浮点误差（元）。
_CASH_TOL = 1e-6


@dataclass(frozen=True)
class Check:
    """一条自检结果。`ok` 为 None 表示"只报告，不判定"。"""

    name: str
    ok: bool | None
    detail: str

    @property
    def symbol(self) -> str:
        return {True: "✓", False: "✗", None: "·"}[self.ok]

    def __repr__(self) -> str:
        return f"{self.symbol} {self.name}：{self.detail}"


# --------------------------------------------------------------------- 自检

def sanity_checks(result: BacktestResult) -> list[Check]:
    """逐条检查这次回测的结果能不能被采信。"""
    checks: list[Check] = []
    equity = result.equity

    # 1. 净值恒等式。这是唯一的、逐日的、无法伪造的账面关系。
    reconstructed = result.cash + result.market_value
    if not result.dividends.empty:
        reconstructed += result.receivable
    gap = float((equity - reconstructed).abs().max()) if len(equity) else 0.0
    checks.append(Check(
        "净值恒等式",
        gap <= 1e-6,
        f"|净值 − (现金 + 市值{'' if result.dividends.empty else ' + 应收红利'})| 最大 {gap:.3e}",
    ))

    # 2. 非交易日净值必须平坦。不平就说明 carry-forward 漏了，
    #    而漏掉的点会直接改变波动率与夏普。
    checks.append(_flatness_check(result))
    if len(equity):
        ledger = cash_ledger(result)
        error = float(ledger["difference"].abs().max())
        checks.append(Check("现金流水", error <= 1e-5,
                            f"逐日成交净现金流与现金变动最大差额 {error:.3g} 元"))
        pnl = attribution(result)
        gap = abs((pnl["pnl"].sum() if not pnl.empty else 0.0)
                  - (result.final_equity - result.initial_cash))
        checks.append(Check("标的损益归因", bool(gap <= 1e-5), f"合计损益差额 {gap:.3g} 元"))

    # 3. 现金不得透支。透支意味着买到了没钱的股票，
    #    在真实市场里是废单，在回测里是凭空多出来的收益。
    min_cash = float(result.cash.min()) if len(result.cash) else 0.0
    checks.append(Check(
        "现金不透支",
        min_cash >= -_CASH_TOL,
        f"期间最低现金 {min_cash:,.2f}",
    ))

    # 4. 权重之和不得超过 100%。超过就是隐性杠杆。
    if not result.weights.empty:
        max_weight = float(result.weights.sum(axis=1).max())
        checks.append(Check(
            "仓位不超过 100%",
            max_weight <= 1.0 + 1e-6,
            f"单日最高总仓位 {max_weight:.2%}",
        ))

    # 5. 成本拖累的量级。**这条检查抓的是"成本到底有没有生效"**——
    #    旧代码的成本恒为 0，那条曲线会在这里报 0.0bp。
    checks.append(_cost_drag_check(result))

    # 6~8. 只报告，不判定。
    checks.append(Check(
        "换手率", None,
        f"每日买卖成交总额除以当日收盘权益，累计 {result.total_turnover:.2f} 倍",
    ))
    rejection_rate = (result.n_rejections / (result.n_fills + result.n_rejections)
                      if result.n_fills + result.n_rejections else 0.0)
    checks.append(Check(
        "订单成交率", None,
        f"{result.n_fills} 笔成交、{result.n_rejections} 笔被拒"
        f"（拒单率 {rejection_rate:.1%}）",
    ))
    opens = _trades.open_lots(result.fills)
    checks.append(Check(
        "未平仓批次", None,
        f"{len(opens)} 个批次、{int(opens['shares'].sum()) if len(opens) else 0} 股"
        "（不计入胜率）",
    ))
    return checks


def _flatness_check(result: BacktestResult) -> Check:
    """非交易日的净值必须与**前一天**相同。

    ★ 这里有个容易写错的地方：必须先在**完整的自然日网格**上求 `diff()`，
    再去挑出非交易日。反过来先挑出非交易日再 `diff()` 是错的——节假日
    会把中间隔着交易日的两个非交易日排到一起（周日 → 周三，中间隔着周一
    周二），两者的净值本来就该不同，于是每一个健康的回测都会被误报。

    这条检查最初就是这么写的，第一次跑真实回测就报了
    "241 个非交易日，净值最大变动 1.668e+05"。如果不深究原因、
    直接把阈值放宽或干脆删掉这条检查，那么"carry-forward 坏了"这件事
    就再也没有任何东西能发现了。
    """
    natural = result.equity_natural
    if len(natural) == 0:
        return Check("非交易日平坦", None, "无净值序列")
    off_days = natural.index.difference(result.equity.index)
    if len(off_days) == 0:
        return Check("非交易日平坦", True, "区间内没有非交易日，无需对齐")

    # 全网格 diff → 再取子集：每个非交易日比的是它**紧接着的前一天**。
    delta = natural.diff().reindex(off_days).abs().dropna()
    if len(delta) == 0:
        return Check("非交易日平坦", None, "非交易日都在区间开头，没有前值可比")
    worst = float(delta.max())
    return Check(
        "非交易日平坦",
        worst <= 1e-6,
        f"{len(off_days)} 个非交易日，净值最大变动 {worst:.3e}",
    )


def _cost_drag_check(result: BacktestResult) -> Check:
    """成本拖累 ÷ 换手率 应当落在几个基点的量级。

    这个区间的来历（默认成本模型、股票口径）：
    佣金 2.5bp + 过户费 0.1bp + 滑点 2bp，双边；印花税 5bp 仅卖出。
    一个完整的买卖回合 ≈ 14.2bp，而换手率把买卖两侧都计入，
    所以**每单位换手**的成本大约是 7bp。ETF 免印花税则降到约 4.6bp。
    区间取 2~12bp：宽到容得下标的差异，窄到能抓住 0（成本没生效）
    和 2 倍（成本被重复计）这两种真实故障。
    """
    drag = result.total_costs / result.initial_cash
    gross = float(result.fills.gross.sum()) if not result.fills.empty else 0.0
    if gross <= 0:
        return Check(
            "成本拖累量级", None,
            f"区间内没有成交，累计成本 {result.total_costs:,.2f}",
        )
    per_unit = result.total_costs / gross
    ok = 2e-4 <= per_unit <= 1.2e-3
    return Check(
        "成本拖累量级",
        ok,
        f"{per_unit * 1e4:.2f} bp / 成交额（参考区间 2~12bp），"
        f"累计成本 {result.total_costs:,.2f}，占初始资金 {drag:.2%}",
    )


# --------------------------------------------------------------------- 汇总

def summarize(result: BacktestResult, *, rf: float = 0.02,
              periods_per_year: int = PERIODS_PER_YEAR,
              with_trades: bool = True) -> dict:
    """一次回测 → 一张扁平的指标表。

    扁平（而不是嵌套）是为了直接变成一行 CSV 或一行报告表格。
    交易层面的指标统一加 `trade_` 前缀，避免和净值层面的 `win_rate`
    （口径完全不同）撞名——两个都叫 `win_rate` 的表只会在对账时坑人。
    """
    nav = result.nav
    # 当日成交模式在第一条快照前就可能产生成本，不能用扣费后的净值作本金。
    if len(nav) and nav.iloc[0] != 1.0:
        opening = pd.Series([1.0], index=[nav.index[0] - pd.Timedelta(nanoseconds=1)])
        nav = pd.concat([opening, nav])
    data: dict = {
        "strategy": result.strategy_name,
        "start": str(result.start.date()),
        "end": str(result.end.date()),
        "n_days": len(result.equity),
        "initial_cash": result.initial_cash,
        "final_equity": result.final_equity,
    }

    if len(nav) > 1:
        data.update(_metrics.all_metrics(nav, rf=rf, periods_per_year=periods_per_year))

    data.update({
        "turnover": result.total_turnover,
        "total_fees": result.total_fees,
        "total_slippage": result.total_slippage,
        "total_costs": result.total_costs,
        "n_fills": result.n_fills,
        "n_rejections": result.n_rejections,
    })

    if with_trades and not result.fills.empty:
        for key, value in _trades.trade_summary(result.fills).items():
            data[f"trade_{key}"] = value

    if result.benchmark is not None and len(result.benchmark):
        common = result.benchmark.reindex(result.equity.index).dropna()
        if len(common) > 1:
            data.update(relative_metrics(result.equity.loc[common.index], common, rf=rf,
                                         periods_per_year=periods_per_year))

    return data


def benchmark_metrics(result: BacktestResult, *, rf: float = 0.02,
                      periods_per_year: int = PERIODS_PER_YEAR) -> dict:
    """基准**自己**的那些数（累计 / 年化 / 夏普 / 最大回撤）。没有基准就是空字典。

    ★ 为什么策略那张表里没有：`summarize` 只把**相对**基准的指标（alpha /
      beta / 信息比率…）并进来，基准自己的收益不在里面。界面上的 KPI 卡要写
      "比基准高多少"，就得在这里算一遍，而不是在视图里现场 `iloc[-1]/iloc[0]`。
      算指标的地方只有一处，和策略用同一套函数。

    ★ 键名刻意与 `all_metrics` **完全一致**：调用方拿着同一套 key 查两边，
      不用记第二套命名。

    使用策略交易日网格，剔除基准行情覆盖区间外的空值。
    """
    if result.benchmark is None:
        return {}
    series = result.benchmark.reindex(result.equity.index).dropna()
    if len(series) <= 1:
        return {}
    return dict(_metrics.all_metrics(series, rf=rf, periods_per_year=periods_per_year))


def with_metrics(result: BacktestResult, *, rf: float = 0.02,
                 periods_per_year: int = PERIODS_PER_YEAR,
                 with_trades: bool = True) -> BacktestResult:
    """把指标写回 `BacktestResult.metrics`，返回新的结果对象。

    `BacktestResult` 是 frozen 的，所以这里是 `replace` 而不是就地赋值——
    一个已经被记录下来的回测结果不该被后来者悄悄改写。
    """
    return replace(result, metrics=summarize(
        result, rf=rf, periods_per_year=periods_per_year, with_trades=with_trades))


# --------------------------------------------------------------------- 呈现

def format_summary(data: Mapping, width: int = 62) -> str:
    """把指标字典渲染成一段等宽文本，供控制台输出。"""
    lines: list[str] = []
    lines.append("─" * width)
    lines.append(f"  {data.get('strategy', '策略')}   "
                 f"{data.get('start', '?')} → {data.get('end', '?')}")
    lines.append("─" * width)

    def pct(key: str) -> str:
        value = data.get(key)
        return "—" if value is None or value != value else f"{value:+.2%}"

    def num(key: str, digits: int = 2) -> str:
        value = data.get(key)
        return "—" if value is None or value != value else f"{value:.{digits}f}"

    lines.append(f"  期末净值        {data.get('final_equity', 0):>16,.2f}")
    lines.append(f"  累计收益        {pct('total_return'):>16}")
    lines.append(f"  年化收益        {pct('annual_return'):>16}")
    lines.append(f"  年化波动        {pct('annual_volatility'):>16}")
    lines.append(f"  夏普比率        {num('sharpe'):>16}")
    lines.append(f"  索提诺比率      {num('sortino'):>16}")
    lines.append(f"  卡玛比率        {num('calmar'):>16}")
    lines.append(f"  最大回撤        {pct('max_drawdown'):>16}")
    lines.append(f"  日胜率          {pct('win_rate'):>16}")
    lines.append("")
    lines.append(f"  成交笔数        {data.get('n_fills', 0):>16,}")
    lines.append(f"  累计成本        {data.get('total_costs', 0):>16,.2f}"
                 f"   占初始资金 {_share(data, 'total_costs')}")

    if "trade_win_rate" in data:
        lines.append(f"  平仓胜率        {pct('trade_win_rate'):>16}"
                     f"   （{data.get('trade_n_trades', 0)} 笔已平仓）")
        lines.append(f"  盈亏比          {num('trade_profit_factor'):>16}")
        lines.append(f"  单笔期望        {num('trade_expectancy'):>16}")

    # 基准区块只在**真有重叠**时才打印。基准晚上市、与回测区间不重叠时
    # 这些指标全是 NaN，打印出一片"—"只会让人以为指标算坏了。
    beta = data.get("beta")
    if beta is not None and beta == beta:
        lines.append("")
        lines.append(f"  阿尔法（年化）  {pct('alpha'):>16}")
        lines.append(f"  贝塔            {num('beta'):>16}")
        lines.append(f"  信息比率        {num('information_ratio'):>16}")
        lines.append(f"  上行/下行捕获   {num('up_capture'):>7} / {num('down_capture')}")

    lines.append("─" * width)
    return "\n".join(lines)


def _share(data: Mapping, key: str) -> str:
    initial = data.get("initial_cash") or 0.0
    value = data.get(key)
    if not initial or value is None or value != value:
        return "—"
    return f"{value / initial:.2%}"
