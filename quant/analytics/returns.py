"""收益率序列的构造与年化。

这一层的存在理由只有一个：**收益率序列是绩效计算的唯一输入，而构造它的
方式决定了后面所有数字的含义。**

三条纪律：

1. **一律用交易日序列**。`BacktestResult.equity_natural` 补满了非交易日
   （周末净值不变 = 收益率 0），把它丢进夏普比率会凭空插入约 1/3 的零收益
   观测，波动率被稀释、年化数字随之失真。`equity` 才是合法输入。
2. **年化用几何法，不用算术均值×期数**。日收益恒为 +0.1% 时，
   `0.001 × 243 = 24.3%`，而真实年化是 `1.001**243 - 1 = 27.49%`——
   差距不是舍入，是两个不同的量。算术年化在波动越大时高估越多。
3. **`periods_per_year` 显式传参**。默认 252 是国际惯例，便于对外比较；
   A 股近年实际年交易日在 242~244 天。改它只需要改一个参数，不需要改公式。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "PERIODS_PER_YEAR",
    "to_returns",
    "to_nav",
    "cumulative",
    "total_return",
    "annual_return",
    "annual_volatility",
    "downside_deviation",
    "monthly_returns",
    "monthly_table",
    "rolling_returns",
]

#: 年化期数默认值。国际惯例，便于与外部研报横向比较；
#: A 股实际约 243，需要更贴近本土口径时显式传 `periods_per_year=243`。
PERIODS_PER_YEAR = 252


# --------------------------------------------------------------------- 构造

def to_returns(nav: pd.Series) -> pd.Series:
    """净值序列 → 日收益率序列。

    第一项是 NaN（没有前值可算），直接丢掉而不是填 0——填 0 会让"第一个
    交易日的收益"看起来是 0，而它其实是**未知**。两者在夏普比率里不等价。
    """
    if len(nav) < 2:
        return pd.Series(dtype=float, index=nav.index[:0])
    return nav.pct_change().dropna()


def to_nav(equity: pd.Series, initial: float | None = None) -> pd.Series:
    """净值 → 归一化净值（起点为 1）。"""
    if len(equity) == 0:
        return equity.astype(float)
    base = float(initial) if initial is not None else float(equity.iloc[0])
    if base == 0:
        raise ValueError("归一化基准为 0，无法归一化")
    return equity / base


def cumulative(returns: pd.Series) -> pd.Series:
    """收益率序列 → 累计净值（起点为 1）。

    这是 `to_returns` 的逆运算：`cumulative(to_returns(nav)).iloc[-1]`
    等于 `nav.iloc[-1] / nav.iloc[0]`。往返一致是这一层最基本的性质。
    """
    if len(returns) == 0:
        return pd.Series([1.0], index=returns.index[:1], dtype=float)
    return (1.0 + returns).cumprod()


# --------------------------------------------------------------------- 总量

def total_return(returns: pd.Series) -> float:
    """区间总收益率（几何连乘）。"""
    if len(returns) == 0:
        return 0.0
    return float((1.0 + returns).prod() - 1.0)


def annual_return(returns: pd.Series,
                  periods_per_year: int = PERIODS_PER_YEAR) -> float:
    """几何年化收益率。

    ``(1 + 总收益) ** (期数/年 每年) - 1``，期数取**实际观测数**而非
    "一年有多少个交易日"——样本只有半年时，年化是把这半年的复利效应
    外推到一年，而不是假装有 252 个观测。

    >>> import pandas as pd
    >>> r = pd.Series([0.001] * 243)
    >>> round(annual_return(r, periods_per_year=243), 6)
    0.274914
    >>> round(0.001 * 243, 6)          # 算术年化：相差 3.2 个百分点
    0.243
    """
    n = len(returns)
    if n == 0:
        return 0.0
    growth = float((1.0 + returns).prod())
    if growth <= 0:
        # 净值归零（爆仓）：年化无定义，返回 -100% 比返回 NaN 更有用。
        return -1.0
    return growth ** (periods_per_year / n) - 1.0


def annual_volatility(returns: pd.Series,
                      periods_per_year: int = PERIODS_PER_YEAR) -> float:
    """年化波动率：日标准差 × √期数。

    用样本标准差（`ddof=1`）。观测数 < 2 时无定义，返回 0——
    单点样本没有波动可言，返回 NaN 会让求和类报表整列变 NaN。

    恒定序列也返回 0，**尽管 `std()` 给的是一段浮点残差**（见
    `metrics._VOL_FLOOR`）：不夹这一下，"零波动"的曲线会带着 `1e-19`
    量级的波动率到处跑，让下游的 `vol > 0` 判断全部失效。
    """
    if len(returns) < 2:
        return 0.0
    vol = float(returns.std(ddof=1))
    if vol <= 1e-12:
        return 0.0
    return vol * float(np.sqrt(periods_per_year))


def downside_deviation(returns: pd.Series, target: float = 0.0,
                       periods_per_year: int = PERIODS_PER_YEAR) -> float:
    """下行标准差：只惩罚低于 `target` 的部分。

    **分母是全部观测数，不是"下跌天数"**。这是有意的：只除以下跌天数会让
    一个偶尔大跌、其余时间平稳的策略看起来比实际更糟。目标下行偏差的定义
    是对全样本取下半方差，除以 n 才与波动率可比。

    >>> import pandas as pd
    >>> r = pd.Series([0.01, -0.02, 0.01, -0.02])
    >>> round(downside_deviation(r, periods_per_year=4), 6)
    0.028284
    """
    if len(returns) == 0:
        return 0.0
    shortfall = np.minimum(returns.to_numpy(dtype=float) - target, 0.0)
    return float(np.sqrt(np.mean(shortfall ** 2)) * np.sqrt(periods_per_year))


# --------------------------------------------------------------------- 分期

def monthly_returns(returns: pd.Series,
                    periods_per_year: int = PERIODS_PER_YEAR) -> pd.Series:
    """按自然月复利汇总的月度收益率。

    月末标签用 `ME`（month-end）而不是已废弃的 `M`——pandas 3.0 里
    `'M'` 会被解析成月末但发弃用警告，且与"分钟"的别名冲突。
    月内多次收益必须**连乘**，直接求和会低估（波动越大差得越多）。
    """
    del periods_per_year                   # 月度汇总与年化期数无关
    if len(returns) == 0:
        return pd.Series(dtype=float)
    return (1.0 + returns).resample("ME").prod() - 1.0


def monthly_table(returns: pd.Series) -> pd.DataFrame:
    """年 × 月的收益率矩阵，供热力图使用。

    行索引是年份、列是 1~12 月。**缺失的月份是 NaN 而不是 0**——
    "那个月没交易"和"那个月不赚不亏"是两件事，热力图上应当显示为空白。
    """
    if len(returns) == 0:
        return pd.DataFrame()
    monthly = monthly_returns(returns)
    if len(monthly) == 0:
        return pd.DataFrame()
    frame = pd.DataFrame({
        "year": monthly.index.year,
        "month": monthly.index.month,
        "ret": monthly.to_numpy(),
    })
    table = frame.pivot(index="year", columns="month", values="ret")
    return table.reindex(columns=range(1, 13)).sort_index()


def rolling_returns(returns: pd.Series, window: int,
                    periods_per_year: int = PERIODS_PER_YEAR) -> pd.Series:
    """滚动窗口的年化收益率——"任一时点买入持有 N 天"的收益分布。"""
    if window < 1:
        raise ValueError(f"窗口必须是正数，收到 {window}")
    if len(returns) == 0:
        return pd.Series(dtype=float)
    growth = (1.0 + returns).rolling(window).apply(np.prod, raw=True)
    return growth ** (periods_per_year / window) - 1.0
