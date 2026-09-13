"""绩效指标：解析解断言 + 构造序列的定点验证。

这个文件刻意**不用随机数据**。指标的测试只有两种可信写法：

1. **解析解**——日收益恒为 +0.1% 时，年化必然是 `1.001**n - 1`，
   一个精确的闭式。任何实现错误（用算术均值、漏掉复利、年化期数用错）
   都会让它差出一个可测量的量。
2. **构造序列**——要验证"最大回撤定位到哪一天"，就造一条已知峰谷的
   净值曲线，断言日期。拿真实行情去测，只能断言"回撤是个负数"。

用随机数据算指标再回头看它对不对，是**无法证伪的**：算错了也看不出来。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.analytics import (
    PERIODS_PER_YEAR,
    annual_return,
    annual_volatility,
    calmar,
    cumulative,
    downside_deviation,
    max_drawdown,
    monthly_table,
    omega,
    round_trips,
    sharpe,
    sortino,
    summarize,
    to_returns,
    trade_summary,
    tracking_error,
    value_at_risk,
    win_rate,
)
from quant.analytics.benchmark import (
    align_benchmark,
    alpha_beta,
    capture_ratios,
    information_ratio,
    relative_metrics,
)
from quant.analytics.metrics import drawdown_series
from quant.analytics.summary import Check, format_summary, sanity_checks, with_metrics
from quant.analytics.trades import open_lots, payoff_ratio, profit_factor
from quant.analytics.trades import win_rate as trade_win_rate
from quant.backtest import BacktestEngine
from quant.portfolio import CostModel, ZERO_COST
from quant.strategy import MomentumStrategy

PPY = 252


def _series(values, start="2024-01-01", freq="B") -> pd.Series:
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq=freq),
                     dtype=float)


def _nav_from_returns(returns: pd.Series) -> pd.Series:
    """收益率序列 → 净值序列（起点为 1）。"""
    return pd.concat([pd.Series([1.0], index=returns.index[:1]), cumulative(returns)])


class TestLazyExports:
    """`quant.__init__` 的惰性导出表必须真的能解析。

    ★ 惰性导出有个特有的失效模式：**写错的路径直到第一次取用才报错**。
    所以 `import quant` 一切正常，`quant.BacktestResult` 却在半年后
    某次交互里抛 `ModuleNotFoundError`。这里把表里每一条都取一遍，
    把"以后会用到的某天"提前到测试里。
    """

    def test_every_lazy_export_resolves(self):
        import quant

        broken = {}
        for name in quant._LAZY_EXPORTS:
            try:
                getattr(quant, name)
            except Exception as exc:                       # noqa: BLE001
                broken[name] = f"{type(exc).__name__}: {exc}"
        assert not broken, f"惰性导出解析失败：{broken}"

    def test_an_unknown_name_still_raises_attribute_error(self):
        import quant

        with pytest.raises(AttributeError, match="has no attribute"):
            quant.definitely_not_a_real_export

    def test_the_analytics_entry_points_are_reachable(self):
        import quant

        assert quant.summarize is summarize
        assert quant.max_drawdown is max_drawdown
        assert quant.sanity_checks is sanity_checks


# ===================================================================== 收益率

class TestReturns:

    def test_nav_and_returns_round_trip(self):
        """`to_returns` 与 `cumulative` 互为逆运算。"""
        nav = _series([1.0, 1.1, 1.05, 1.2, 1.15])
        rebuilt = cumulative(to_returns(nav))
        expected = nav.iloc[1:] / nav.iloc[0]
        pd.testing.assert_series_equal(rebuilt, expected, check_freq=False)

    def test_the_first_return_is_dropped_not_zeroed(self):
        """首个收益率是 NaN，必须丢掉。

        填 0 会让"第一天的收益"看起来等于 0，而它其实是**未知**。
        在 5 个观测的短回测里，这一个假的 0 就能把波动率改掉几个百分点。
        """
        nav = _series([1.0, 1.1, 1.2])
        returns = to_returns(nav)
        assert len(returns) == 2
        assert 0.0 not in returns.to_numpy()

    def test_a_single_point_has_no_returns(self):
        assert len(to_returns(_series([1.0]))) == 0

    def test_total_return_equals_the_last_over_the_first(self):
        nav = _series([1.0, 1.2, 0.9, 1.5])
        assert float(cumulative(to_returns(nav)).iloc[-1]) == pytest.approx(1.5)


class TestAnnualReturn:

    """★ 解析解：日收益恒为 +0.1%。"""

    def test_matches_the_closed_form(self):
        """243 个 +0.1% 的日子 → 年化恰好是 `1.001**243 - 1`。

        这条断言同时钉死三件事：用**几何**连乘、用**实际观测数**而不是
        一年有多少天、以及年化期数与观测数一致时年化等于区间收益。
        """
        returns = pd.Series([0.001] * 243)
        expected = 1.001 ** 243 - 1
        assert annual_return(returns, periods_per_year=243) == pytest.approx(expected,
                                                                           rel=1e-12)

    def test_geometric_is_not_arithmetic(self):
        """算术年化（均值×期数）会明显低估复利效应，两者不是同一个量。

        1.001**243 − 1 = 27.49%，而 0.001 × 243 = 24.3%。
        差 3.2 个百分点——用错公式不会被任何"看起来合理"的检查抓住。
        """
        returns = pd.Series([0.001] * 243)
        geometric = annual_return(returns, periods_per_year=243)
        arithmetic = 0.001 * 243
        assert geometric == pytest.approx(0.2749, abs=1e-4)
        assert arithmetic == pytest.approx(0.243)
        assert geometric > arithmetic

    def test_annualising_to_the_same_horizon_returns_the_total(self):
        """观测数 == 年化期数时，年化 == 区间总收益。"""
        returns = _series([0.01, -0.005, 0.002] * 84)      # 252 个观测
        assert len(returns) == 252
        total = float((1 + returns).prod() - 1)
        assert annual_return(returns, periods_per_year=252) == pytest.approx(total)

    def test_a_half_year_is_extrapolated_not_padded(self):
        """半年样本（126 个观测）年化时，指数是 252/126 = 2，不是 1。"""
        returns = pd.Series([0.002] * 126)
        expected = (1.002 ** 126) ** 2 - 1
        assert annual_return(returns, periods_per_year=252) == pytest.approx(expected,
                                                                           rel=1e-12)

    def test_periods_per_year_is_a_real_dial(self):
        """252 与 243 的差别是**真实存在**的，不该被默认值掩盖。"""
        returns = pd.Series([0.0008] * 500)
        a = annual_return(returns, periods_per_year=252)
        b = annual_return(returns, periods_per_year=243)
        assert a > b
        assert a / b > 1.03, "年化期数差 3.7%，结果只差不到 0.1% 说明指数用错了"

    def test_a_wiped_out_account_returns_minus_one(self):
        returns = pd.Series([-1.0, 0.5])
        assert annual_return(returns) == -1.0


class TestVolatility:

    def test_constant_returns_have_zero_volatility(self):
        """★ 恒定序列的波动率**恰好**是 0，不是 2e-19。

        `std()` 在恒定序列上返回的是浮点残差，不夹一下的话这个 `1e-19`
        会顺着 `annual_volatility` 流下去，让所有 `vol > 0` 的判断失效。
        """
        returns = pd.Series([0.001] * 100)
        assert annual_volatility(returns) == 0.0

    def test_matches_the_closed_form(self):
        """10 个交替的 ±1% → 样本标准差 × √252。"""
        returns = pd.Series([0.01, -0.01] * 5)
        expected = float(returns.std(ddof=1)) * np.sqrt(252)
        assert annual_volatility(returns) == pytest.approx(expected, rel=1e-12)
        # 解析值：std = 0.01×√(10/9) = 0.01054，年化 ≈ 16.73%
        assert annual_volatility(returns) == pytest.approx(0.1673, abs=1e-4)

    def test_uses_the_sample_standard_deviation(self):
        """`ddof=1` 不是 `ddof=0`——短样本上差别可见。"""
        returns = pd.Series([0.01, -0.01] * 3)             # 6 个观测
        ddof1 = float(returns.std(ddof=1)) * np.sqrt(252)
        ddof0 = float(returns.std(ddof=0)) * np.sqrt(252)
        assert annual_volatility(returns) == pytest.approx(ddof1, rel=1e-12)
        assert ddof1 / ddof0 == pytest.approx(np.sqrt(6 / 5), rel=1e-9)

    def test_one_point_has_no_volatility(self):
        assert annual_volatility(pd.Series([0.01])) == 0.0


class TestDownsideDeviation:

    def test_divides_by_all_observations_not_just_losses(self):
        """★ 分母是**全部**观测数。

        只除以下跌天数会让"偶尔大跌、其余平稳"的策略看起来比实际更糟。
        这里 4 个观测、2 个下跌（各 -2%）：

            按全部观测数除：√(0.0004×2 / 4) × √4 = 0.014142 × 2 = 0.028284
            按下跌天数除　：√(0.0004×2 / 2) × √4 = 0.020000 × 2 = 0.040000

        两者差 41%，不是舍入能解释的。
        """
        returns = pd.Series([0.01, -0.02, 0.01, -0.02])
        assert downside_deviation(returns, periods_per_year=4) == pytest.approx(
            0.0282842712474619, rel=1e-12)

    def test_no_losses_gives_zero(self):
        assert downside_deviation(pd.Series([0.01, 0.02, 0.03])) == 0.0


# ===================================================================== 回撤

class TestDrawdown:

    """★ 构造序列：峰 2024-01-02、谷 2024-01-03、修复 2024-01-05。"""

    @pytest.fixture
    def nav(self) -> pd.Series:
        #      1.0   1.2    0.96   1.0    1.2    1.3
        return _series([1.0, 1.20, 0.96, 1.00, 1.20, 1.30])

    def test_the_depth_is_exactly_twenty_percent(self, nav):
        dd = max_drawdown(nav)
        assert dd.depth == pytest.approx(-0.20, rel=1e-12)

    def test_the_peak_and_trough_dates_are_pinned(self, nav):
        dd = max_drawdown(nav)
        assert dd.peak == pd.Timestamp("2024-01-02")
        assert dd.trough == pd.Timestamp("2024-01-03")

    def test_the_recovery_date_is_where_the_peak_is_regained(self, nav):
        """修复的判据是"净值回到**该段回撤的起点峰值**"，不是"回到 0 以上"。

        1.00（01-04）已经高于谷底，但还没回到 1.20，不算修复。
        """
        dd = max_drawdown(nav)
        assert dd.recovery == pd.Timestamp("2024-01-05")
        assert dd.recovered
        assert dd.days_to_trough == 1
        assert dd.days_to_recover == 2

    def test_an_unrecovered_drawdown_says_so(self):
        nav = _series([1.0, 1.5, 1.0, 1.1])
        dd = max_drawdown(nav)
        assert dd.depth == pytest.approx(-1 / 3)
        assert dd.recovery is None
        assert not dd.recovered
        assert dd.days_to_recover is None
        assert "未修复" in dd.describe()

    def test_it_finds_the_deepest_not_the_first(self):
        """两段回撤，取**最深**的那段，而不是最先出现的那段。

        峰谷日期的定位必须跟着最深的那一段走——否则图上标的点和
        报出来的数字是两个不同的回撤。
        """
        #        -10%      -26.5%
        nav = _series([1.0, 0.9, 1.0, 1.02, 0.75, 1.0])
        dd = max_drawdown(nav)
        assert dd.depth == pytest.approx(0.75 / 1.02 - 1)
        assert dd.peak == pd.Timestamp("2024-01-04")
        assert dd.trough == pd.Timestamp("2024-01-05")

    def test_a_plateau_at_the_peak_uses_the_last_day(self):
        """★ 峰值在平台上停留多日时，回撤起点取**最后**一天。

        净值在 1.0 上停了三天才跌下去，那这三天都不算"被套"——
        `days_to_trough` 因此是 1 而不是 3。取第一天会让持续期凭空变长，
        而持续期正是判断"这个回撤拿不拿得住"的依据。
        """
        #       1.0  1.0  1.0  0.9  1.0
        nav = _series([1.0, 1.0, 1.0, 0.90, 1.0])
        dd = max_drawdown(nav)
        assert dd.peak == pd.Timestamp("2024-01-03"), "应取平台上最后一天"
        assert dd.trough == pd.Timestamp("2024-01-04")
        assert dd.days_to_trough == 1

    def test_a_monotonic_curve_has_no_drawdown(self):
        """单调上涨时深度为 0，且**标记为已修复**。

        如果这里把 recovery 留成 None，`recovered` 就是 False，
        读起来像"策略正在深水区"——正好反了。
        """
        dd = max_drawdown(_series([1.0, 1.1, 1.2, 1.3]))
        assert dd.depth == 0.0
        assert dd.recovered
        assert dd.days_to_recover == 0

    def test_drawdown_series_is_the_underwater_chart(self, nav):
        dd = drawdown_series(nav)
        assert dd.iloc[0] == 0.0
        assert (dd <= 1e-12).all(), "回撤序列永远不该为正"
        assert dd.min() == pytest.approx(-0.20)

    def test_an_empty_series_is_refused(self):
        with pytest.raises(ValueError, match="为空"):
            max_drawdown(pd.Series(dtype=float))


# ===================================================================== 风险调整

class TestRiskAdjusted:

    def test_sharpe_matches_the_closed_form(self):
        """已知均值与标准差 → 夏普是精确可算的。"""
        returns = pd.Series([0.01, -0.01] * 50)
        rf, ppy = 0.02, 252
        expected = ((returns - rf / ppy).mean()
                    / float(returns.std(ddof=1)) * np.sqrt(ppy))
        assert sharpe(returns, rf=rf, periods_per_year=ppy) == pytest.approx(
            float(expected), rel=1e-12)

    def test_zero_volatility_is_undefined_not_enormous(self):
        """★ 真正的陷阱：恒定收益序列的夏普必须是 `nan`。

        如果只用 `vol <= 0` 判断，恒定序列的 `std()` 是 `2.18e-19`，
        判断不成立，除以它会得到一个 `6.7e16` 的夏普——那个数字在参数
        扫描里**排第一名**，而它对应的策略一笔都没赚。
        """
        assert np.isnan(sharpe(pd.Series([0.001] * 100)))
        assert np.isnan(sharpe(pd.Series([0.0] * 100)))

    def test_a_noisy_positive_strategy_beats_a_flat_one(self):
        """零波动的"稳定盈利"不该在排序上胜过有波动的真实盈利。"""
        flat = pd.Series([0.002] * 200)
        real = pd.Series([0.004, -0.002] * 100)
        assert np.isnan(sharpe(flat))
        assert sharpe(real) > 0

    def test_higher_risk_free_rate_lowers_sharpe(self):
        returns = pd.Series([0.002, -0.001] * 60)
        assert sharpe(returns, rf=0.0) > sharpe(returns, rf=0.05)

    def test_sortino_ignores_upside_volatility(self):
        """★ 两个序列**均值相同、下跌日完全相同**，只有上涨日的离散度不同。

            平稳：上涨日恒为 +2%，下跌日恒为 −1%
            颠簸：上涨日 +3% / +1% 交替，下跌日同为 −1%

        两者的均值都是 +0.5%，下行标准差都是 1%——所以**索提诺精确相等**：
        上涨端的波动对索提诺完全不可见。而夏普会掉下来，因为它的分母
        `std()` 看得见那些多出来的波动。

        构造时必须让均值相同。如果只把上涨放大（比如 +5%/−0.5%），
        均值也跟着涨，夏普反而会升高——那是"赚得更多"，不是
        "风险调整后更差"，证明不了任何事。
        """
        calm = pd.Series([0.02, -0.01] * 50)
        choppy = pd.Series([0.03, -0.01, 0.01, -0.01] * 25)

        assert float(calm.mean()) == pytest.approx(float(choppy.mean()))
        assert downside_deviation(calm, periods_per_year=1) == pytest.approx(
            downside_deviation(choppy, periods_per_year=1))

        assert sortino(choppy) == pytest.approx(sortino(calm), rel=1e-12)
        assert sharpe(choppy) < sharpe(calm)

    def test_sortino_is_undefined_without_losses(self):
        assert np.isnan(sortino(pd.Series([0.01, 0.02, 0.03])))

    def test_calmar_is_annual_return_over_the_drawdown(self):
        """卡玛 = 年化 ÷ |最大回撤|，两个成分都必须来自同一条曲线。"""
        returns = pd.Series([0.01, -0.02] * 60)
        nav = _nav_from_returns(returns)
        dd = max_drawdown(nav)
        expected = annual_return(returns) / abs(dd.depth)
        assert calmar(returns) == pytest.approx(expected, rel=1e-12)

    def test_omega_counts_gains_against_losses(self):
        """阈值 0 时，Omega = 总盈利 ÷ 总亏损（同为日频收益之和）。"""
        returns = pd.Series([0.02, -0.01, 0.03, -0.02])
        assert omega(returns) == pytest.approx(0.05 / 0.03)

    def test_value_at_risk_is_negative_and_cvar_is_worse(self):
        returns = pd.Series(list(np.linspace(-0.05, 0.05, 101)))
        var, cvar = value_at_risk(returns, level=0.05)
        assert var < 0
        assert cvar <= var, "CVaR 是超过 VaR 之后的平均，必须不高于 VaR"


class TestDistribution:

    def test_win_rate_excludes_flat_days(self):
        """零收益日（停牌、空仓）不算"没赢"。

        把 3 个零收益日算进分母，胜率会从 50% 掉到 20%——一个大量空仓的
        策略会因此被系统性低估。
        """
        returns = pd.Series([0.01, -0.01, 0.0, 0.0, 0.0, 0.02, -0.02])
        assert win_rate(returns) == pytest.approx(0.5)

    def test_all_flat_days_is_undefined(self):
        assert np.isnan(win_rate(pd.Series([0.0] * 10)))


class TestMonthlyTable:

    def test_months_are_compounded_not_summed(self):
        """月内多次收益必须连乘，直接求和会低估（波动越大差得越多）。"""
        jan = [0.10, -0.05, 0.02]
        returns = pd.Series(jan, index=pd.to_datetime(
            ["2024-01-05", "2024-01-15", "2024-01-25"]))
        table = monthly_table(returns)
        expected = 1.10 * 0.95 * 1.02 - 1
        assert table.loc[2024, 1] == pytest.approx(expected)

    def test_missing_months_are_nan_not_zero(self):
        """★ "那个月没交易"与"那个月不赚不亏"是两件事。

        填 0 会在热力图上画出一片假的"持平"，而那正是空仓期。
        """
        returns = pd.Series([0.01], index=pd.to_datetime(["2024-03-04"]))
        table = monthly_table(returns)
        assert table.loc[2024, 3] == pytest.approx(0.01)
        assert np.isnan(table.loc[2024, 1])
        assert np.isnan(table.loc[2024, 12])

    def test_the_table_is_twelve_months_wide(self):
        returns = pd.Series([0.01], index=pd.to_datetime(["2024-03-04"]))
        assert list(monthly_table(returns).columns) == list(range(1, 13))


# ===================================================================== 成交配对

def _fill(date, code, side, shares, price, commission=0.0, stamp=0.0,
          transfer=0.0, reason=""):
    return {"date": pd.Timestamp(date), "code": code, "side": side,
            "shares": shares, "price": price, "commission": commission,
            "stamp_duty": stamp, "transfer_fee": transfer, "reason": reason}


class TestRoundTrips:

    def test_a_simple_round_trip(self):
        """100 股 10 元买入、11 元卖出，费用 10.56 → 净赚 89.44。"""
        fills = pd.DataFrame([
            _fill("2024-01-02", "A", "buy", 100, 10.0, commission=5.0),
            _fill("2024-01-10", "A", "sell", 100, 11.0, commission=5.0,
                  stamp=0.55, transfer=0.01),
        ])
        trips = round_trips(fills)
        assert len(trips) == 1
        row = trips.loc[0]
        assert row["gross_pnl"] == pytest.approx(100.0)
        assert row["costs"] == pytest.approx(10.56)
        assert row["pnl"] == pytest.approx(89.44)
        assert row["holding_days"] == 8

    def test_fifo_pairing_splits_across_lots(self):
        """★ 卖出 150 股，冲销两个买入批次：100 股来自第一批、50 股来自第二批。

        配错方向（LIFO）会让两笔交易的入场价对调，盈亏总额不变但
        **每笔的胜率统计完全不同**——胜率是逐笔算的，总额看不出来。
        """
        fills = pd.DataFrame([
            _fill("2024-01-02", "A", "buy", 100, 10.0),
            _fill("2024-01-03", "A", "buy", 100, 12.0),
            _fill("2024-01-10", "A", "sell", 150, 13.0),
        ])
        trips = round_trips(fills).sort_values("entry_date").reset_index(drop=True)
        assert len(trips) == 2
        assert list(trips["shares"]) == [100, 50]
        assert list(trips["entry_price"]) == [10.0, 12.0]
        assert list(trips["entry_date"]) == [pd.Timestamp("2024-01-02"),
                                             pd.Timestamp("2024-01-03")]
        # 两笔都赚：(13−10)×100 与 (13−12)×50
        assert trips["pnl"].sum() == pytest.approx(300 + 50)

    def test_an_unclosed_lot_is_not_a_trade(self):
        """★ 没卖掉的仓位不算交易，也不算胜率。

        把浮盈算进来会让"买入持有"的胜率虚高到接近 100%——一个
        从头到尾只买不卖的策略会报出 100% 的胜率，而它根本没平过仓。
        """
        fills = pd.DataFrame([
            _fill("2024-01-02", "A", "buy", 300, 12.0),
            _fill("2024-01-10", "A", "sell", 150, 13.0),
        ])
        trips = round_trips(fills)
        assert len(trips) == 1
        assert trips.loc[0, "shares"] == 150, "只算了卖掉的那一半"

        opens = open_lots(fills)
        assert len(opens) == 1
        assert opens.loc[0, "shares"] == 150
        assert opens.loc[0, "entry_price"] == 12.0

    def test_slippage_is_not_charged_twice(self):
        """★ 滑点在成交价里，配对时**不能再减一次**。

        这里买价 10.01、卖价 10.99 就是含滑点的成交价（参考价 10.00/11.00）。
        如果配对时再按滑点扣一遍，成本会凭空翻倍。
        """
        fills = pd.DataFrame([
            _fill("2024-01-02", "A", "buy", 100, 10.01),
            _fill("2024-01-10", "A", "sell", 100, 10.99),
        ])
        trips = round_trips(fills)
        # 只有价差，没有任何显性费用。
        assert trips.loc[0, "costs"] == 0.0
        assert trips.loc[0, "pnl"] == pytest.approx((10.99 - 10.01) * 100)

    def test_separate_codes_do_not_cross_match(self):
        fills = pd.DataFrame([
            _fill("2024-01-02", "A", "buy", 100, 10.0),
            _fill("2024-01-03", "B", "buy", 100, 20.0),
            _fill("2024-01-10", "B", "sell", 100, 22.0),
        ])
        trips = round_trips(fills)
        assert len(trips) == 1
        assert trips.loc[0, "code"] == "B"
        assert open_lots(fills).loc[0, "code"] == "A"

    def test_a_sell_without_a_buy_is_ignored(self):
        """裸卖空不该凭空造出一笔交易（A 股本来也不允许）。"""
        fills = pd.DataFrame([_fill("2024-01-02", "A", "sell", 100, 10.0)])
        assert round_trips(fills).empty


class TestTradeStats:

    @pytest.fixture
    def mixed(self) -> pd.DataFrame:
        """两胜两负：+300、+50、−100、−200。"""
        return pd.DataFrame([
            _fill("2024-01-02", "A", "buy", 100, 10.0),
            _fill("2024-01-05", "A", "sell", 100, 13.0),        # +300
            _fill("2024-02-02", "B", "buy", 100, 20.0),
            _fill("2024-02-05", "B", "sell", 100, 20.5),        # +50
            _fill("2024-03-02", "C", "buy", 100, 30.0),
            _fill("2024-03-05", "C", "sell", 100, 29.0),        # −100
            _fill("2024-04-02", "D", "buy", 100, 40.0),
            _fill("2024-04-05", "D", "sell", 100, 38.0),        # −200
        ])

    def test_win_rate_counts_only_closed_trades(self, mixed):
        """★ 成交层面的胜率，走 `trades.win_rate`——不是 `metrics.win_rate`。

        两者同名但口径完全不同（一个按平仓配对、一个按日收益正负），
        传错的那个会被 `metrics.win_rate` 的显式类型检查拦住。
        """
        trips = round_trips(mixed)
        assert len(trips) == 4
        assert trade_win_rate(trips) == pytest.approx(0.5)

    def test_passing_a_trade_table_to_the_nav_win_rate_says_so(self, mixed):
        """★ 同名函数传错参数时，报错必须指向正确的那个。

        否则会在 pandas 内部抛一句 `'>' not supported between instances
        of 'str' and 'int'`——没人能从这句话想到"我调错函数了"。
        """
        with pytest.raises(TypeError, match="净值层面"):
            win_rate(round_trips(mixed))

    def test_profit_factor_is_gains_over_losses(self, mixed):
        trips = round_trips(mixed)
        assert profit_factor(trips) == pytest.approx(350 / 300)

    def test_payoff_ratio_ignores_the_number_of_trades(self, mixed):
        trips = round_trips(mixed)
        assert payoff_ratio(trips) == pytest.approx(175 / 150)

    def test_expectancy_is_the_mean_pnl(self, mixed):
        trips = round_trips(mixed)
        assert trade_summary(mixed)["expectancy"] == pytest.approx(12.5)

    def test_profit_factor_is_infinite_without_losses(self):
        """一笔没亏 → `inf`，不是某个很大的数。

        换成 999 会让"零亏损"和"盈亏比 999"在排序里混在一起，它们是
        本质不同的两件事。调用方应当显式处理 `inf`。
        """
        fills = pd.DataFrame([
            _fill("2024-01-02", "A", "buy", 100, 10.0),
            _fill("2024-01-05", "A", "sell", 100, 12.0),
        ])
        assert profit_factor(round_trips(fills)) == float("inf")

    def test_summary_reports_open_lots_separately(self):
        """未平仓仓位单独报，不混进 `n_trades`。"""
        fills = pd.DataFrame([
            _fill("2024-01-02", "A", "buy", 100, 10.0),
            _fill("2024-01-05", "A", "sell", 100, 12.0),
            _fill("2024-02-02", "B", "buy", 300, 20.0),
        ])
        data = trade_summary(fills)
        assert data["n_trades"] == 1
        assert data["n_open_lots"] == 1
        assert data["open_shares"] == 300

    def test_empty_fills_gives_nan_not_zero(self):
        """没有交易时，胜率是 `nan` 而不是 0——0 会被读成"全输了"。"""
        summary = trade_summary(pd.DataFrame(columns=["date", "code", "side",
                                                     "shares", "price"]))
        assert summary["n_trades"] == 0
        assert np.isnan(summary["win_rate"])


# ===================================================================== 基准

class TestBenchmark:

    @pytest.fixture
    def linked(self):
        """构造 `r_s = 0.0005 + 1.5 × r_b`：贝塔与阿尔法都是精确已知的。"""
        b = pd.Series([0.01, -0.01, 0.02, -0.02, 0.005, -0.005, 0.015, -0.015])
        s = 0.0005 + 1.5 * b
        return _nav_from_returns(s), _nav_from_returns(b)

    def test_beta_and_alpha_are_recovered_exactly(self, linked):
        """★ 解析解：贝塔 = 1.5，日阿尔法 = 0.05%，年化 = 12.6%。"""
        strategy, benchmark = linked
        alpha, beta = alpha_beta(strategy, benchmark, rf=0.0)
        assert beta == pytest.approx(1.5, rel=1e-9)
        assert alpha == pytest.approx(0.0005 * 252, rel=1e-9)

    def test_alpha_is_annualised_linearly(self, linked):
        """阿尔法是一个**均值**，年化用乘法而不是幂——取幂会得到无意义的数。"""
        strategy, benchmark = linked
        alpha, _ = alpha_beta(strategy, benchmark, rf=0.0)
        daily = 0.0005
        assert alpha == pytest.approx(daily * 252)
        assert alpha != pytest.approx((1 + daily) ** 252 - 1, rel=1e-3)

    def test_tracking_error_is_the_active_volatility(self, linked):
        """主动收益 = 0.0005 + 0.5×r_b → 跟踪误差 = 0.5×std(r_b)×√252。"""
        strategy, benchmark = linked
        expected = 0.5 * float(pd.Series([0.01, -0.01, 0.02, -0.02, 0.005,
                                          -0.005, 0.015, -0.015]).std(ddof=1)) \
            * np.sqrt(252)
        assert tracking_error(strategy, benchmark) == pytest.approx(expected, rel=1e-9)

    def test_information_ratio_matches_its_definition(self, linked):
        strategy, benchmark = linked
        s, b = to_returns(strategy), to_returns(benchmark)
        active = s - b
        expected = float(active.mean() / active.std(ddof=1) * np.sqrt(252))
        assert information_ratio(strategy, benchmark) == pytest.approx(expected,
                                                                      rel=1e-9)

    def test_capture_ratios_split_on_the_benchmark_sign(self):
        """上行/下行捕获率按**基准**的涨跌分组，不是按策略的。"""
        bench = _series([1.0, 1.10, 1.045, 1.15, 1.0925], freq="B")
        strat = _series([1.0, 1.15, 1.0925, 1.20, 1.14], freq="B")
        up, down = capture_ratios(strat, bench)
        # 基准上涨日：策略 +15% 对 +10%、+10.05% 对 +10.05%
        assert up > 1.0
        assert down > 0

    def test_capture_ratio_is_nan_without_a_down_day(self):
        """基准一路上涨 → 下行捕获率**无法定义**，不是 0。"""
        bench = _series([1.0, 1.01, 1.02, 1.03], freq="B")
        strat = _series([1.0, 1.02, 1.04, 1.06], freq="B")
        up, down = capture_ratios(strat, bench)
        assert up > 0
        assert np.isnan(down)

    def test_aligning_never_invents_weekend_returns(self):
        """★ 对齐方向只能是"自然日 → 交易日"。

        反方向（把交易日轴补成自然日）会在每个周末凭空插入一个 0 收益
        观测，把基准的波动率压低约 1/3，贝塔和信息比率随之全错。
        """
        bench = _series([1.0, 1.01, 1.02, 1.03, 1.04], freq="D")     # 含周末
        target = pd.bdate_range("2024-01-01", periods=4)
        aligned = align_benchmark(bench, target)
        assert len(aligned) == len(target)
        assert aligned.index.equals(target)
        assert aligned.notna().all()

    def test_a_flat_benchmark_leaves_beta_undefined(self):
        flat = _nav_from_returns(pd.Series([0.0] * 10))
        strategy = _nav_from_returns(pd.Series([0.001, -0.001] * 5))
        alpha, beta = alpha_beta(strategy, flat, rf=0.0)
        assert np.isnan(beta) and np.isnan(alpha)

    def test_relative_metrics_bundles_everything(self, linked):
        strategy, benchmark = linked
        data = relative_metrics(strategy, benchmark, rf=0.0)
        assert set(data) == {"alpha", "beta", "r_squared", "correlation",
                             "tracking_error", "information_ratio",
                             "up_capture", "down_capture"}
        assert data["r_squared"] == pytest.approx(1.0, rel=1e-9)
        assert data["correlation"] == pytest.approx(1.0, rel=1e-9)


class TestBenchmarkAttachment:

    """★ 基准晚上市是常态，不能让它把整条曲线变成 NaN。

    本仓库真实的标的里就有一个从 2023-09 才有数据。`_attach_benchmark`
    原本用 `aligned / aligned.iloc[0]` 归一化——基准晚于策略开始时，
    `iloc[0]` 是 NaN，于是**整条基准曲线**都是 NaN，而阿尔法/贝塔/
    信息比率照常"算完"，全部返回 `nan`，不报任何错。基准看起来挂上了。
    """

    @pytest.fixture
    def late_benchmark(self):
        """策略的两只标的从 1 月就有数据，基准到 3 月才上市。"""
        from quant.data.sources import MemorySource

        def rows(dates, base):
            return [{"date": d, "open": p, "high": p, "low": p, "close": p,
                     "volume": 10_000}
                    for d, p in zip(dates, base)]

        early = pd.bdate_range("2024-01-01", periods=120)
        late = pd.bdate_range("2024-01-01", periods=120)[60:]
        return MemorySource.from_rows({
            "A": rows(early, [10 * (1.001 ** i) for i in range(120)]),
            "B": rows(early, [20 * (1.002 ** i) for i in range(120)]),
            "IDX": rows(late, [100 * (1.0005 ** i) for i in range(60)]),
        })

    def test_a_late_benchmark_is_not_entirely_nan(self, late_benchmark):
        result = BacktestEngine(
            late_benchmark, MomentumStrategy(["A", "B"], 5), benchmark="IDX",
        ).run()
        assert result.benchmark is not None
        assert result.benchmark.notna().any(), "基准整条都是 NaN——归一化用错了基准点"
        assert result.benchmark.dropna().iloc[0] == pytest.approx(1.0)

    def test_a_late_benchmark_still_yields_real_metrics(self, late_benchmark):
        """★ 核心断言：指标必须是**有限数**，不是 `nan`。

        `nan` 最危险的地方在于它一路静默——报告照常生成，只是基准那几栏
        全是空的，而没有任何地方会报错。
        """
        result = BacktestEngine(
            late_benchmark, MomentumStrategy(["A", "B"], 5), benchmark="IDX",
        ).run()
        data = summarize(result)
        assert np.isfinite(data["beta"]), "基准有重叠区间，贝塔必须算得出来"
        assert np.isfinite(data["correlation"])
        assert "贝塔" in format_summary(data)

    def test_the_gap_stays_nan_rather_than_being_filled(self, late_benchmark):
        """重叠之前的区间保持 NaN，不用 bfill 假装基准"原地不动"。"""
        result = BacktestEngine(
            late_benchmark, MomentumStrategy(["A", "B"], 5), benchmark="IDX",
        ).run()
        bench = result.benchmark
        leading = bench.loc[:bench.first_valid_index()].iloc[:-1]
        assert leading.isna().all()
        assert len(leading) > 0, "这个夹具必须真的有一段前置缺口"

    def test_a_benchmark_with_no_overlap_is_declined_entirely(self):
        """★ 完全不重叠时**不挂基准**，而不是挂一条全 NaN 的曲线。

        "键不存在"和"键存在但值是 NaN"在下游差别很大：前者会让
        `summarize()` 干脆不产出基准指标，报告里也就没有那几栏；
        后者会产出四个 `nan`，一路流进 CSV 和排序，看起来像算坏了。
        能在源头表达"没有"，就不要用 NaN 表达。
        """
        from quant.data.sources import MemorySource

        def rows(dates, base):
            return [{"date": d, "open": p, "high": p, "low": p, "close": p,
                     "volume": 10_000}
                    for d, p in zip(dates, base)]

        trading = pd.bdate_range("2024-01-01", periods=40)
        later = pd.bdate_range("2024-06-03", periods=40)
        source = MemorySource.from_rows({
            "A": rows(trading, [10 + i * 0.1 for i in range(40)]),
            "B": rows(trading, [20 + i * 0.2 for i in range(40)]),
            "IDX": rows(later, [100 + i for i in range(40)]),
        })
        result = BacktestEngine(
            source, MomentumStrategy(["A", "B"], 5), benchmark="IDX",
        ).run()
        assert result.benchmark is None
        data = summarize(result)
        assert "beta" not in data
        assert "贝塔" not in format_summary(data), "没有基准就不该打印基准区块"


# ===================================================================== 汇总

class TestSummary:

    @pytest.fixture
    def result(self, clean_source):
        return BacktestEngine(
            clean_source, MomentumStrategy(["AAA", "BBB", "CCC"], 10),
        ).run()

    def test_strategy_and_trade_win_rates_do_not_collide(self, result):
        """★ 两处 `win_rate` 口径不同，键名必须分开。

        净值层面的胜率是"日收益为正的比例"，成交层面的是"已平仓盈利笔数
        占比"。两个都叫 `win_rate` 的表，在对账时会把两个不同的数当成
        同一个——这是最难发现的一类错误。
        """
        data = summarize(result)
        assert "win_rate" in data
        assert "trade_win_rate" in data
        assert data["win_rate"] != pytest.approx(data["trade_win_rate"])

    def test_summary_includes_benchmark_metrics_when_present(self, clean_source):
        plain = BacktestEngine(
            clean_source, MomentumStrategy(["AAA", "BBB"], 10)).run()
        with_bench = BacktestEngine(
            clean_source, MomentumStrategy(["AAA", "BBB"], 10),
            benchmark="CCC").run()
        assert "beta" not in summarize(plain)
        assert "beta" in summarize(with_bench)

    def test_with_metrics_returns_a_new_object(self, result):
        """`BacktestResult` 是 frozen 的，指标是 `replace` 出来的新对象。"""
        enriched = with_metrics(result)
        assert enriched is not result
        assert result.metrics == {}, "原对象不该被就地改写"
        assert enriched.metrics["annual_return"] == pytest.approx(
            result.total_return, abs=1.0)     # 一年期的近似相等

    def test_format_summary_renders_without_crashing(self, result):
        text = format_summary(summarize(result))
        assert "年化收益" in text and "最大回撤" in text and "夏普比率" in text


# ===================================================================== 自检

class TestSanityChecks:

    def test_a_normal_run_passes_every_check(self, clean_source):
        """★ 先确认这些检查在**正常回测上不会误报**。

        一条会对健康结果报警的检查，最终会被所有人忽略。
        """
        result = BacktestEngine(
            clean_source, MomentumStrategy(["AAA", "BBB", "CCC"], 10),
        ).run()
        failed = [c for c in sanity_checks(result) if c.ok is False]
        assert not failed, f"正常回测不该有失败的检查：{failed}"

    def test_the_cost_check_catches_a_costless_backtest(self, clean_source):
        """★ 这条检查有牙：旧代码的成本恒为 0，必须在这里被抓住。

        零成本回测的曲线"看起来"完全正常——只有这条检查会指出
        "成本拖累是 0bp/单位换手，不在合理区间内"。
        """
        result = BacktestEngine(
            clean_source, MomentumStrategy(["AAA", "BBB", "CCC"], 10),
            cost=ZERO_COST,
        ).run()
        drag = next(c for c in sanity_checks(result) if c.name == "成本拖累量级")
        assert drag.ok is False
        assert "0.00 bp" in drag.detail

    def test_the_identity_check_has_teeth(self, clean_source):
        """★ 主动破坏净值恒等式，检查必须报错。

        一条永远通过的检查等于没有检查。这里构造一个"净值与持仓对不上"
        的结果，验证它真的会失败。
        """
        from dataclasses import replace

        result = BacktestEngine(
            clean_source, MomentumStrategy(["AAA", "BBB", "CCC"], 10)).run()
        broken = replace(result, equity=result.equity + 1000.0)
        check = next(c for c in sanity_checks(broken) if c.name == "净值恒等式")
        assert check.ok is False
        assert "1.000e+03" in check.detail

    def test_the_flatness_check_has_teeth(self, clean_source):
        """破坏 carry-forward（非交易日也跟着动），必须被抓住。"""
        from dataclasses import replace

        result = BacktestEngine(
            clean_source, MomentumStrategy(["AAA", "BBB", "CCC"], 10)).run()
        noisy = result.equity_natural * (
            1.0 + pd.Series(np.linspace(0, 0.01, len(result.equity_natural)),
                            index=result.equity_natural.index))
        check = next(c for c in sanity_checks(replace(result, equity_natural=noisy))
                     if c.name == "非交易日平坦")
        assert check.ok is False

    def test_checks_report_a_symbol(self, clean_source):
        result = BacktestEngine(
            clean_source, MomentumStrategy(["AAA", "BBB"], 10)).run()
        checks = sanity_checks(result)
        assert all(isinstance(c, Check) for c in checks)
        assert {c.symbol for c in checks} <= {"✓", "✗", "·"}

    def test_informational_checks_never_claim_to_pass_or_fail(self, clean_source):
        """换手率、成交率这类没有"正确值"的项只报告，不判定。"""
        result = BacktestEngine(
            clean_source, MomentumStrategy(["AAA", "BBB", "CCC"], 10)).run()
        by_name = {c.name: c for c in sanity_checks(result)}
        assert by_name["换手率"].ok is None
        assert by_name["订单成交率"].ok is None
