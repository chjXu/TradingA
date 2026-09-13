"""与基准的比较：超额收益、贝塔、信息比率、捕获率。

没有基准的绩效报告是不完整的。年化 15% 在沪深300 涨 30% 的年份里是失败，
在沪深300 跌 20% 的年份里是优秀。**同一份净值，评价可以是相反的。**

## 对齐是这里唯一的技术风险

基准序列在 `BacktestResult.benchmark` 里是**自然日**网格（补满了周末），
而策略收益率在**交易日**网格上。回归必须先把两者放到同一条轴上，
否则周末的零收益会在基准那一侧插入观测，把贝塔压低、把信息比率抬高。

对齐方向永远是"自然日 → 交易日"（`reindex` 后 `ffill`）：交易日网格是
自然日子集，这个方向不会引入缺失值。反方向则会在周末凭空造出收益率。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import annual_return  # noqa: F401  (转出给调用方)
from .returns import PERIODS_PER_YEAR, to_returns

__all__ = [
    "align_benchmark",
    "excess_returns",
    "alpha_beta",
    "tracking_error",
    "information_ratio",
    "capture_ratios",
    "correlation",
    "relative_metrics",
]


def align_benchmark(benchmark: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """把基准净值对齐到策略的交易日网格。

    先并集后 `ffill` 再取子集：直接 `reindex(index)` 时，若策略的日期轴
    有基准没有的点（极少见但要防），会得到 NaN 而不是前值。
    """
    if len(benchmark) == 0:
        return benchmark
    grid = index.union(benchmark.index)
    return benchmark.reindex(grid).ffill().reindex(index)


def excess_returns(strategy: pd.Series, benchmark: pd.Series) -> pd.Series:
    """主动收益（策略日收益 − 基准日收益），逐日相减。

    **算术差，不是几何差。** 两者在日频上几乎相同，但算术差满足
    "组合的主动收益 = 权重×各标的主动收益"，做归因时这个性质是必需的。
    """
    aligned = align_benchmark(benchmark, strategy.index)
    return (strategy - aligned).dropna()


def _pair(strategy: pd.Series, benchmark: pd.Series) -> tuple[pd.Series, pd.Series]:
    """把两条净值对齐后转成收益率，并裁到共同的有效区间。"""
    bench = align_benchmark(benchmark, strategy.index)
    frame = pd.DataFrame({"s": to_returns(strategy), "b": to_returns(bench)}).dropna()
    return frame["s"], frame["b"]


def alpha_beta(strategy: pd.Series, benchmark: pd.Series, rf: float = 0.02,
               periods_per_year: int = PERIODS_PER_YEAR) -> tuple[float, float]:
    """年化阿尔法（Jensen's alpha）与贝塔。

    ``beta = Cov(r_s, r_b) / Var(r_b)``，``alpha = mean(r_s − rf) − beta·mean(r_b − rf)``，
    再把日频 alpha 线性年化（× 期数）——注意 alpha 的年化用**线性**，
    因为它是一个均值而不是增长率；对均值取幂会得到没有意义的数字。

    两点必须知道：

    * 样本 < 2 或基准零波动 → 返回 `(nan, nan)`，不做代偿性猜测。
    * 这里的 beta 用的是**日频**原始收益率。低流动性标的的日频 beta 会
      被非同步交易压低（滞后效应）；周频或月频 beta 通常更接近真实敞口。
      本模块不替调用方决定，所以把口径写在文档里而不是偷偷改频率。
    """
    s, b = _pair(strategy, benchmark)
    if len(s) < 2:
        return float("nan"), float("nan")
    var_b = float(b.var(ddof=1))
    if var_b <= 0:
        return float("nan"), float("nan")

    beta = float(s.cov(b) / var_b)
    daily_rf = rf / periods_per_year
    alpha_daily = float((s - daily_rf).mean() - beta * (b - daily_rf).mean())
    return alpha_daily * periods_per_year, beta


def tracking_error(strategy: pd.Series, benchmark: pd.Series,
                   periods_per_year: int = PERIODS_PER_YEAR) -> float:
    """跟踪误差：主动收益的年化标准差。"""
    bench = align_benchmark(benchmark, strategy.index)
    active = excess_returns(to_returns(strategy), to_returns(bench))
    if len(active) < 2:
        return float("nan")
    return float(active.std(ddof=1) * np.sqrt(periods_per_year))


def information_ratio(strategy: pd.Series, benchmark: pd.Series,
                      periods_per_year: int = PERIODS_PER_YEAR) -> float:
    """信息比率 = 年化主动收益 ÷ 跟踪误差（均为年化）。

    与夏普的区别：夏普衡量"相对于无风险利率"的性价比，信息比率衡量
    "相对于基准"的性价比。主动管理产品看后者，绝对收益产品看前者。
    """
    bench = align_benchmark(benchmark, strategy.index)
    active = excess_returns(to_returns(strategy), to_returns(bench))
    if len(active) < 2:
        return float("nan")
    te = float(active.std(ddof=1))
    if te <= 0:
        return float("nan")
    return float(active.mean() / te * np.sqrt(periods_per_year))


def capture_ratios(strategy: pd.Series, benchmark: pd.Series) -> tuple[float, float]:
    """上行捕获率与下行捕获率。

    基准上涨的日子里，策略涨了基准的百分之多少；下跌时同理。

    * 上行 > 1 且下行 < 1 —— 理想形态（涨得多、跌得少）。
    * 上行 < 1 且下行 > 1 —— 结构性劣势，靠择时也很难救。

    基准没有上涨日（或没有下跌日）时对应的比率是 `nan`——
    分母为零意味着这个比率在该样本里**无法定义**，不是"等于 0"。
    """
    s, b = _pair(strategy, benchmark)
    if len(s) == 0:
        return float("nan"), float("nan")

    up = b > 0
    down = b < 0
    up_ratio = float(s[up].mean() / b[up].mean()) if up.any() else float("nan")
    down_ratio = float(s[down].mean() / b[down].mean()) if down.any() else float("nan")
    return up_ratio, down_ratio


def correlation(strategy: pd.Series, benchmark: pd.Series) -> float:
    """日收益相关系数。与 `alpha_beta` 的 R² 是同一个信息的两种表达。"""
    s, b = _pair(strategy, benchmark)
    if len(s) < 2:
        return float("nan")
    return float(s.corr(b))


def relative_metrics(strategy: pd.Series, benchmark: pd.Series,
                     rf: float = 0.02,
                     periods_per_year: int = PERIODS_PER_YEAR) -> dict:
    """所有相对基准的指标，打包成一个字典。"""
    alpha, beta = alpha_beta(strategy, benchmark, rf, periods_per_year)
    up, down = capture_ratios(strategy, benchmark)
    corr = correlation(strategy, benchmark)

    return {
        "alpha": alpha,
        "beta": beta,
        "r_squared": corr ** 2 if corr == corr else float("nan"),
        "correlation": corr,
        "tracking_error": tracking_error(strategy, benchmark, periods_per_year),
        "information_ratio": information_ratio(strategy, benchmark, periods_per_year),
        "up_capture": up,
        "down_capture": down,
    }
