"""绩效指标。

旧代码只有最大回撤一个指标，而且是拿净值序列手算的、没有峰谷日期。
判断一个策略好坏需要的不止一个数字，这就是整个模块存在的理由。

## 两条容易搞错的口径

**一、夏普比率的分母是样本标准差（`ddof=1`）。** 用总体标准差（`ddof=0`）
在样本量大时差别可以忽略，在几十个观测的短回测里会明显高估夏普。
这里统一用样本标准差。

**二、最大回撤要给出日期，而不只是一个百分比。**
"-19.88%" 无法回答"这段回撤持续了多久、修复了没有"——而这两个问题
才决定一个策略能不能拿得住。`Drawdown` 因此带上峰、谷、修复日和持续期数。

## 无风险利率怎么进日频计算

按 `rf / periods_per_year` 折算，不是 `(1+rf)**(1/n) - 1`。这是行业惯例，
两种折法在 rf=2% 时相差不到 0.1bp，但混用会让两处算出的夏普对不上。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .returns import (
    PERIODS_PER_YEAR,
    annual_return,
    annual_volatility,
    downside_deviation,
    to_returns,
)

__all__ = [
    "Drawdown",
    "max_drawdown",
    "drawdown_series",
    "sharpe",
    "sortino",
    "calmar",
    "omega",
    "win_rate",
    "average_win_loss",
    "best_worst",
    "value_at_risk",
    "all_metrics",
]

#: 判定"波动率为零"的阈值。
#:
#: **不能用 `std() == 0`。** 一条数学上完全恒定的序列（如 100 个 0.001），
#: pandas 算出来的标准差是 `2.18e-19` 而不是 0——这是两趟均值消去带来的
#: 浮点残差。于是 `vol <= 0` 这条判断永远不成立，除以 2e-19 会得到
#: 一个 `6.7e16` 的夏普比率。那个数字在参数扫描里会**排到第一名**，
#: 而它对应的策略什么都没做。
#:
#: 阈值取 1e-12：比浮点噪声（~1e-19）高七个数量级，比真实日收益的
#: 标准差（~1e-3 到 1e-2）低六个数量级，中间有极宽的无人区。
_VOL_FLOOR = 1e-12


@dataclass(frozen=True)
class Drawdown:
    """一段最大回撤的完整描述。

    `index` 是原净值序列的日期轴。带上它是为了让"持续多少个**交易日**"
    可以算出来——光有峰谷两个日期是数不出来的，中间可能隔着春节长假。
    日期轴不参与比较与打印（`compare=False` / `repr=False`），
    两个 `Drawdown` 是否相等只看深度和三个日期。
    """

    #: 回撤深度，**负数**（-0.1988 表示 -19.88%）。
    depth: float
    peak: pd.Timestamp
    trough: pd.Timestamp
    #: 净值重新回到 `peak` 的那一天；未修复为 None。
    recovery: pd.Timestamp | None
    #: 原净值序列的日期轴，用于把日期差换算成交易日数。
    index: pd.DatetimeIndex = field(repr=False, compare=False)

    @property
    def days_to_trough(self) -> int:
        """峰 → 谷的**交易日**数。"""
        return int(self.index.get_loc(self.trough) - self.index.get_loc(self.peak))

    @property
    def days_to_recover(self) -> int | None:
        """谷 → 修复的交易日数；未修复为 None。"""
        if self.recovery is None:
            return None
        return int(self.index.get_loc(self.recovery) - self.index.get_loc(self.trough))

    @property
    def recovered(self) -> bool:
        return self.recovery is not None

    def describe(self) -> str:
        """一行中文描述，直接进报告的图注。"""
        text = (f"最大回撤 {self.depth:.2%}"
                f"（{self.peak:%Y-%m-%d} → {self.trough:%Y-%m-%d}，"
                f"{self.days_to_trough} 个交易日）")
        if self.recovered:
            text += f"，{self.recovery:%Y-%m-%d} 修复（再 {self.days_to_recover} 个交易日）"
        else:
            text += "，**至今未修复**"
        return text


def _drawdown_frame(nav: pd.Series) -> pd.DataFrame:
    """水下图所需的中间量：运行最高净值与回撤序列。"""
    running_max = nav.cummax()
    depth = nav / running_max - 1.0
    return pd.DataFrame({"nav": nav, "peak": running_max, "depth": depth})


def drawdown_series(nav: pd.Series) -> pd.Series:
    """逐日回撤（≤ 0），用于绘制水下图。"""
    if len(nav) == 0:
        return pd.Series(dtype=float)
    return nav / nav.cummax() - 1.0


def max_drawdown(nav: pd.Series) -> Drawdown:
    """最大回撤及其峰谷日期。

    修复的判定标准是**净值重新回到该段回撤的起点峰值**（前高），而不是
    "回到 0 以上"或"回到起点"。这是回收期的标准定义，也是唯一能让
    "未修复"这个状态有意义的定义。

    >>> import pandas as pd
    >>> nav = pd.Series([1.0, 1.2, 0.96, 1.0, 1.2, 1.3],
    ...                 index=pd.bdate_range("2024-01-01", periods=6))
    >>> dd = max_drawdown(nav)
    >>> round(dd.depth, 4)
    -0.2
    >>> str(dd.peak.date()), str(dd.trough.date())
    ('2024-01-02', '2024-01-03')
    >>> str(dd.recovery.date())
    '2024-01-05'
    >>> dd.days_to_recover
    2
    """
    if len(nav) == 0:
        raise ValueError("净值序列为空，无法计算回撤")
    if len(nav) == 1:
        only = nav.index[0]
        return Drawdown(0.0, only, only, only, nav.index)

    frame = _drawdown_frame(nav)
    trough = frame["depth"].idxmin()
    depth = float(frame.loc[trough, "depth"])

    if depth >= -1e-15:
        # 单调不降：没有回撤。峰谷都取第一天，并且"已修复"——
        # 否则 `recovered` 会是 False，读起来像"策略正在深水区"。
        first = nav.index[0]
        return Drawdown(0.0, first, first, first, nav.index)

    # 峰值取"谷之前净值最高的那一天"里**最后**一个达到最高值的位置，
    # 这样反复触摸同一高点的平台期不会把回撤起点错误地往前推。
    upto = nav.loc[:trough]
    peak_value = float(upto.max())
    peak = upto[upto >= peak_value].index[-1]

    after = nav.loc[trough:]
    peak_again = after[after >= peak_value]
    recovery = peak_again.index[0] if len(peak_again) else None

    return Drawdown(depth, peak, trough, recovery, nav.index)


# --------------------------------------------------------------------- 风险调整

def sharpe(returns: pd.Series, rf: float = 0.02,
           periods_per_year: int = PERIODS_PER_YEAR) -> float:
    """夏普比率。

    波动率为 0 时返回 `nan` 而不是 0 或正无穷：分子分母同时为 0，这个数
    **没有定义**。返回 0 会让"零波动零收益"看起来和"高波动零收益"一样差，
    返回无穷又会让它排到参数扫描的第一名。`nan` 会在排序里自然沉底或
    被显式过滤，是唯一诚实的选项。

    >>> import pandas as pd
    >>> flat = pd.Series([0.001] * 100)
    >>> sharpe(flat)                # 零波动 → 无定义
    nan
    """
    if len(returns) < 2:
        return float("nan")
    vol = float(returns.std(ddof=1))
    if vol <= _VOL_FLOOR:
        return float("nan")
    excess = returns - rf / periods_per_year
    return float(excess.mean() / vol * np.sqrt(periods_per_year))


def sortino(returns: pd.Series, rf: float = 0.02,
            periods_per_year: int = PERIODS_PER_YEAR) -> float:
    """索提诺比率：只用下行波动惩罚。

    与夏普的差别在于"上涨的波动不算风险"。对收益分布明显右偏的策略
    （趋势跟踪常见），索提诺会显著高于夏普，这个差距本身就是信息。
    """
    if len(returns) == 0:
        return float("nan")
    target = rf / periods_per_year
    down = downside_deviation(returns, target=0.0, periods_per_year=1)
    if down <= _VOL_FLOOR:
        return float("nan")
    excess = returns - target
    return float(excess.mean() / down * np.sqrt(periods_per_year))


def calmar(returns: pd.Series,
           periods_per_year: int = PERIODS_PER_YEAR) -> float:
    """卡玛比率 = 年化收益 ÷ |最大回撤|。

    用收益率序列反推净值再算回撤，保证与 `max_drawdown` 用的是同一条曲线。
    """
    if len(returns) == 0:
        return float("nan")
    nav = (1.0 + returns).cumprod()
    dd = max_drawdown(nav)
    if abs(dd.depth) < 1e-15:
        return float("nan")
    return annual_return(returns, periods_per_year) / abs(dd.depth)


def omega(returns: pd.Series, threshold: float = 0.0) -> float:
    """Omega 比率 = 高于阈值的收益之和 ÷ 低于阈值的损失之和。

    不依赖正态假设，也不依赖任何年化。阈值默认 0（即无风险利率为零）。
    """
    gains = float(returns[returns > threshold].sub(threshold).sum())
    losses = float((threshold - returns[returns < threshold]).sum())
    if losses <= 0:
        return float("inf") if gains > 0 else float("nan")
    return gains / losses


# --------------------------------------------------------------------- 分布

def win_rate(returns: pd.Series) -> float:
    """日度胜率 = 上涨日 ÷ 非零收益日。

    **分母排除零收益日**。零收益通常来自停牌或空仓，把它算作"没赢"
    会系统性低估一个大量空仓的策略。这条口径与 `trades.win_rate`
    （按平仓配对）不同，两者不该互相印证——它们回答的是不同问题。

    正因为同名而口径不同，这里对传错的类型做了显式拦截：把成交表
    （`round_trips` 的输出）喂进来时，报错必须指向正确的那个函数，
    而不是在某次字符串比较里抛一句 `'>' not supported between
    instances of 'str' and 'int'`——那种报错不会让人想到"我调错函数了"。
    """
    if isinstance(returns, pd.DataFrame):
        raise TypeError(
            "这是**净值层面**的胜率，输入应当是收益率序列。"
            "成交层面的胜率请用 quant.analytics.trades.win_rate(round_trips(fills))"
        )
    if len(returns) == 0:
        return float("nan")
    nonzero = returns[returns != 0]
    if len(nonzero) == 0:
        return float("nan")
    return float((nonzero > 0).sum() / len(nonzero))


def average_win_loss(returns: pd.Series) -> tuple[float, float]:
    """平均盈利日收益率与平均亏损日收益率。"""
    if len(returns) == 0:
        return float("nan"), float("nan")
    wins, losses = returns[returns > 0], returns[returns < 0]
    return (
        float(wins.mean()) if len(wins) else float("nan"),
        float(losses.mean()) if len(losses) else float("nan"),
    )


def best_worst(returns: pd.Series) -> tuple[float, float]:
    """单日最好与最差的收益率。"""
    if len(returns) == 0:
        return float("nan"), float("nan")
    return float(returns.max()), float(returns.min())


def value_at_risk(returns: pd.Series, level: float = 0.05,
                  periods_per_year: int = PERIODS_PER_YEAR) -> tuple[float, float]:
    """历史模拟法的 VaR 与 CVaR（条件风险价值），均返回**负数**。

    用历史分位数而非正态假设：A 股日收益的尾部比正态厚得多，
    正态 VaR 会系统性低估极端损失。

    CVaR（也叫期望损失）是"超过 VaR 的那些日子里平均亏多少"，
    它比 VaR 更能反映尾部有多长。
    """
    if len(returns) == 0:
        return float("nan"), float("nan")
    var = float(returns.quantile(level))
    tail = returns[returns <= var]
    cvar = float(tail.mean()) if len(tail) else var
    return var, cvar


# --------------------------------------------------------------------- 汇总

def all_metrics(nav: pd.Series, *, rf: float = 0.02,
                periods_per_year: int = PERIODS_PER_YEAR) -> dict:
    """一条净值曲线 → 完整指标字典。

    键名是英文的，直接进 CSV / HTML 表格；单位统一：比率是小数、比率类
    指标是无量纲。调用方不需要做任何换算就能比较两个策略。
    """
    returns = to_returns(nav)
    dd = max_drawdown(nav) if len(nav) else None
    win, loss = average_win_loss(returns)
    best, worst = best_worst(returns)
    var, cvar = value_at_risk(returns)

    return {
        "total_return": float(nav.iloc[-1] / nav.iloc[0] - 1.0) if len(nav) > 1 else 0.0,
        "annual_return": annual_return(returns, periods_per_year),
        "annual_volatility": annual_volatility(returns, periods_per_year),
        "sharpe": sharpe(returns, rf, periods_per_year),
        "sortino": sortino(returns, rf, periods_per_year),
        "calmar": (annual_return(returns, periods_per_year) / abs(dd.depth)
                   if dd and dd.depth < -1e-15 else float("nan")),
        "max_drawdown": dd.depth if dd else float("nan"),
        "max_drawdown_peak": dd.peak if dd else pd.NaT,
        "max_drawdown_trough": dd.trough if dd else pd.NaT,
        "max_drawdown_recovery": (dd.recovery if dd and dd.recovery is not None
                                  else pd.NaT),
        "max_drawdown_days": dd.days_to_trough if dd else 0,
        "win_rate": win_rate(returns),
        "average_win": win,
        "average_loss": loss,
        "best_day": best,
        "worst_day": worst,
        "var_95": var,
        "cvar_95": cvar,
        "n_periods": len(returns),
    }


# 导出给其他子模块复用，避免它们各自 import returns。
__all__ += ["to_returns", "annual_return", "annual_volatility", "downside_deviation"]
