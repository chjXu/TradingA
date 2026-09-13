"""成本模型测试。

这里的数字全部手算，因为成本是最容易被"差不多对"糊弄过去的一层：
差一倍在净值曲线上看不出来，但日频轮动策略一年下来能差出十几个点。

三个必须钉死的点：
1. **ETF 免印花税**——本仓库两个策略交易的几乎全是 ETF，按股票口径算成本直接翻倍；
2. **印花税 2023-08-28 减半**——回测区间 2020–2025 正好横跨，固定费率必错；
3. **最低 5 元佣金**——小额调仓时它是主导项，忽略它会把碎单成本算成零。
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant.data.instrument import Instrument
from quant.portfolio.cost import (
    STAMP_DUTY_CUT_DATE,
    TRANSFER_FEE_CUT_DATE,
    ZERO_COST,
    CostBreakdown,
    CostModel,
)
from quant.backtest.order import Side

BUY = Side.BUY
SELL = Side.SELL

STOCK = Instrument.from_code("600519", name="贵州茅台")
ETF = Instrument.from_code("510300", name="沪深300ETF")

AFTER_CUT = pd.Timestamp("2024-06-03")
BEFORE_CUT = pd.Timestamp("2022-06-01")


class TestStampDutySchedule:
    """印花税 2023-08-28 由 0.1% 减半至 0.05%，且仅卖方缴纳。"""

    def test_rate_changes_on_the_exact_cut_date(self):
        model = CostModel()
        assert model.stamp_duty_rate_on("2023-08-25") == pytest.approx(1e-3)
        assert model.stamp_duty_rate_on("2023-08-28") == pytest.approx(5e-4)
        assert STAMP_DUTY_CUT_DATE == pd.Timestamp("2023-08-28")

    def test_stamp_duty_is_sell_side_only(self):
        model = CostModel()
        gross = 100_000.0
        assert model.fees(gross, BUY, STOCK, AFTER_CUT).stamp_duty == 0.0
        assert model.fees(gross, SELL, STOCK, AFTER_CUT).stamp_duty == pytest.approx(50.0)
        assert model.fees(gross, SELL, STOCK, BEFORE_CUT).stamp_duty == pytest.approx(100.0)

    def test_halving_actually_halves(self):
        """同一笔卖出，跨越减半日成本必须正好差一倍。"""
        model = CostModel()
        before = model.fees(200_000.0, SELL, STOCK, "2023-08-25").stamp_duty
        after = model.fees(200_000.0, SELL, STOCK, "2023-08-28").stamp_duty
        assert before == pytest.approx(2 * after)

    def test_backtest_window_spans_the_cut(self):
        """提醒：本仓库 2020–2025 的回测区间横跨减半日，固定费率必错。"""
        model = CostModel()
        assert model.stamp_duty_rate_on("2020-01-02") == pytest.approx(1e-3)
        assert model.stamp_duty_rate_on("2025-12-31") == pytest.approx(5e-4)


class TestEtfStampDutyExemption:
    """ETF 免印花税是正确性要求：两个策略交易的标的全是 ETF。"""

    def test_etf_sell_pays_no_stamp_duty(self):
        model = CostModel()
        fees = model.fees(100_000.0, SELL, ETF, AFTER_CUT)
        assert fees.stamp_duty == 0.0

    def test_etf_and_stock_differ_by_exactly_the_stamp_duty(self):
        model = CostModel()
        gross = 100_000.0
        etf = model.fees(gross, SELL, ETF, AFTER_CUT)
        stock = model.fees(gross, SELL, STOCK, AFTER_CUT)
        assert stock.explicit_total - etf.explicit_total == pytest.approx(50.0)

    def test_exemption_can_be_disabled_for_comparison(self):
        model = CostModel(etf_stamp_duty_exempt=False)
        assert model.fees(100_000.0, SELL, ETF, AFTER_CUT).stamp_duty == pytest.approx(50.0)

    def test_unknown_instrument_is_treated_as_a_stock(self):
        """认不出来时宁可高估成本，也不要凭空免税。"""
        model = CostModel()
        assert model.fees(100_000.0, SELL, None, AFTER_CUT).stamp_duty == pytest.approx(50.0)


class TestCommissionMinimum:
    """佣金万 2.5、单笔最低 5 元。"""

    def test_minimum_kicks_in_below_the_break_even(self):
        model = CostModel()
        # 万 2.5 的盈亏平衡点 = 5 / 2.5e-4 = 20,000 元
        assert model.fees(10_000.0, BUY, STOCK, AFTER_CUT).commission == pytest.approx(5.0)
        assert model.fees(19_999.0, BUY, STOCK, AFTER_CUT).commission == pytest.approx(5.0)

    def test_rate_applies_above_the_break_even(self):
        model = CostModel()
        assert model.fees(20_000.0, BUY, STOCK, AFTER_CUT).commission == pytest.approx(5.0)
        assert model.fees(20_001.0, BUY, STOCK, AFTER_CUT).commission == pytest.approx(5.00025)

    def test_large_order_is_purely_proportional(self):
        model = CostModel()
        assert model.fees(1_000_000.0, BUY, STOCK, AFTER_CUT).commission == pytest.approx(250.0)

    def test_hand_computed_small_buy(self):
        """手算：10,000 元买入 → 佣金 5.00（触底）+ 过户费 0.10 = 5.10。"""
        model = CostModel()
        fees = model.fees(10_000.0, BUY, STOCK, AFTER_CUT)
        assert fees.commission == pytest.approx(5.0)
        assert fees.transfer_fee == pytest.approx(0.10)
        assert fees.stamp_duty == 0.0
        assert fees.explicit_total == pytest.approx(5.10)

    def test_hand_computed_stock_sell(self):
        """手算：10,000 元卖出 → 5.00 + 印花税 5.00 + 过户费 0.10 = 10.10。"""
        model = CostModel()
        fees = model.fees(10_000.0, SELL, STOCK, AFTER_CUT)
        assert fees.explicit_total == pytest.approx(10.10)

    def test_hand_computed_etf_sell(self):
        """手算：ETF 卖出同样金额 → 5.00 + 0 + 0.10 = 5.10。"""
        model = CostModel()
        assert model.fees(10_000.0, SELL, ETF, AFTER_CUT).explicit_total == pytest.approx(5.10)


class TestTransferFee:
    def test_unified_rate_is_one_basis_point_of_a_percent(self):
        model = CostModel()
        assert TRANSFER_FEE_CUT_DATE == pd.Timestamp("2022-04-29")
        assert model.fees(1_000_000.0, BUY, STOCK, AFTER_CUT).transfer_fee == pytest.approx(10.0)

    def test_charged_on_both_sides(self):
        model = CostModel()
        buy = model.fees(500_000.0, BUY, STOCK, AFTER_CUT).transfer_fee
        sell = model.fees(500_000.0, SELL, STOCK, AFTER_CUT).transfer_fee
        assert buy == sell == pytest.approx(5.0)


class TestSlippage:
    """滑点不是费用，是成交价的偏移，方向永远不利。"""

    def test_two_basis_points_in_the_hand_computed_case(self):
        model = CostModel()
        assert model.slippage_rate() == pytest.approx(2e-4)
        assert model.fill_price(10.0, BUY) == pytest.approx(10.002)
        assert model.fill_price(10.0, SELL) == pytest.approx(9.998)

    def test_both_sides_move_against_you(self):
        model = CostModel(slippage_bps=10.0)
        assert model.fill_price(100.0, BUY) > 100.0
        assert model.fill_price(100.0, SELL) < 100.0

    def test_slippage_is_not_double_counted_in_fees(self):
        """滑点已经折进成交价，不能再出现在费用明细里。"""
        model = CostModel()
        assert model.fees(100_000.0, BUY, STOCK, AFTER_CUT).slippage == 0.0


class TestLotSize:
    def test_buys_round_down_to_whole_lots(self):
        model = CostModel()
        assert model.round_lots(199) == 100
        assert model.round_lots(100) == 100
        assert model.round_lots(99) == 0
        assert model.round_lots(0) == 0

    def test_odd_lot_can_be_sold_in_one_go(self):
        """持仓不满一手时必须能清仓，否则账户永远留个尾巴。"""
        model = CostModel()
        assert model.floor_sell_shares(99) == 99
        assert model.floor_sell_shares(37) == 37

    def test_sells_above_one_lot_round_down(self):
        model = CostModel()
        assert model.floor_sell_shares(150) == 100
        assert model.floor_sell_shares(250) == 200
        assert model.floor_sell_shares(100) == 100

    def test_zero_cost_model_has_no_lot_constraint(self):
        assert ZERO_COST.round_lots(37) == 37
        assert ZERO_COST.floor_sell_shares(37) == 37


class TestCostBreakdownArithmetic:
    def test_total_includes_slippage_explicit_does_not(self):
        cost = CostBreakdown(commission=5.0, stamp_duty=5.0, transfer_fee=0.1, slippage=2.0)
        assert cost.explicit_total == pytest.approx(10.1)
        assert cost.total == pytest.approx(12.1)

    def test_addition_accumulates_field_by_field(self):
        a = CostBreakdown(commission=1.0, stamp_duty=2.0, slippage=4.0)
        b = CostBreakdown(commission=10.0, transfer_fee=0.5, slippage=0.0)
        total = a + b
        assert total.commission == pytest.approx(11.0)
        assert total.stamp_duty == pytest.approx(2.0)
        assert total.transfer_fee == pytest.approx(0.5)
        assert total.slippage == pytest.approx(4.0)


class TestZeroCostModel:
    """ZERO_COST 只用于新旧对账——旧代码的回测就是零成本的。"""

    def test_everything_is_free(self):
        assert ZERO_COST.fees(1_000_000.0, SELL, STOCK, AFTER_CUT).total == 0.0

    def test_fill_price_is_unshifted(self):
        assert ZERO_COST.fill_price(10.0, BUY) == 10.0
        assert ZERO_COST.fill_price(10.0, SELL) == 10.0


class TestEdgeCases:
    def test_zero_notional_is_free(self):
        model = CostModel()
        assert model.fees(0.0, SELL, STOCK, AFTER_CUT).total == 0.0

    def test_negative_notional_is_treated_as_positive(self):
        """金额的符号由 side 表达，不该由 gross 的符号表达。"""
        model = CostModel()
        assert model.fees(-10_000.0, BUY, STOCK, AFTER_CUT).explicit_total == pytest.approx(5.10)

    def test_fees_are_deterministic(self):
        model = CostModel()
        first = model.fees(123_456.78, SELL, ETF, AFTER_CUT)
        second = model.fees(123_456.78, SELL, ETF, AFTER_CUT)
        assert first == second

    def test_model_is_immutable(self):
        """frozen：回测跑完之后发现费率被谁改了是最难查的 bug。"""
        model = CostModel()
        with pytest.raises(Exception):
            model.commission_rate = 0.5
