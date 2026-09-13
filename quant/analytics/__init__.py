"""绩效分析。

四个子模块各管一件事，从粗到细：

    returns.py    收益率序列怎么构造、怎么年化
    metrics.py    净值层面的指标（夏普、回撤、卡玛…）
    trades.py     成交层面的指标（胜率、盈亏比、期望）
    benchmark.py  相对基准的指标（阿尔法、贝塔、信息比率）
    summary.py    汇总成一张表 + 一份自检清单

**净值层面与成交层面必须分开看。** 一个高胜率策略可能因为少数几笔巨亏
而净值很难看，一个低胜率策略可能靠三笔大赚撑起全部收益——只看净值
这两者的区别是看不见的。所以 `summary.summarize()` 同时给出两套，
并且给成交层面的键统一加 `trade_` 前缀，防止两组同名的 `win_rate`
被当成同一个数。

    >>> from quant.analytics import summarize
    >>> data = summarize(result)                    # doctest: +SKIP
"""

from .benchmark import (
    align_benchmark,
    alpha_beta,
    capture_ratios,
    correlation,
    excess_returns,
    information_ratio,
    relative_metrics,
    tracking_error,
)
from .metrics import (
    Drawdown,
    all_metrics,
    average_win_loss,
    best_worst,
    calmar,
    drawdown_series,
    max_drawdown,
    omega,
    sharpe,
    sortino,
    value_at_risk,
    win_rate,
)
from .returns import (
    PERIODS_PER_YEAR,
    annual_return,
    annual_volatility,
    cumulative,
    downside_deviation,
    monthly_returns,
    monthly_table,
    rolling_returns,
    to_nav,
    to_returns,
)
from .summary import Check, format_summary, sanity_checks, summarize, with_metrics
from .trades import (
    OpenLot,
    RoundTrip,
    expectancy,
    open_lots,
    payoff_ratio,
    profit_factor,
    round_trips,
    trade_summary,
)

#: 两处 `win_rate` 口径不同（净值层面 vs 成交层面），导入时不要混用。
#: 本包只导出净值层面那个；成交层面的走 `trades.win_rate` 或
#: `summarize()["trade_win_rate"]`。
__all__ = [
    # returns
    "PERIODS_PER_YEAR", "to_returns", "to_nav", "cumulative", "annual_return",
    "annual_volatility", "downside_deviation", "monthly_returns", "monthly_table",
    "rolling_returns",
    # metrics
    "Drawdown", "max_drawdown", "drawdown_series", "sharpe", "sortino", "calmar",
    "omega", "win_rate", "average_win_loss", "best_worst", "value_at_risk",
    "all_metrics",
    # trades
    "RoundTrip", "OpenLot", "round_trips", "open_lots", "profit_factor",
    "payoff_ratio", "expectancy", "trade_summary",
    # benchmark
    "align_benchmark", "excess_returns", "alpha_beta", "tracking_error",
    "information_ratio", "capture_ratios", "correlation", "relative_metrics",
    # summary
    "Check", "sanity_checks", "summarize", "with_metrics", "format_summary",
]
