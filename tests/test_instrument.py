"""标的识别测试。

这层直接决定回测数字：ETF 免印花税、跨境/黄金/债券 ETF 是 T+0。
判错的代价是把成本高估一倍、或者把日频轮动策略用 T+1 卡死。

标的清单一律取自本仓库两个策略真实交易过的东西（见 test/test.py），
而不是编造的代码——测试要覆盖真实用到的标的类型才有意义。
"""

from __future__ import annotations

import pytest

from quant.data.instrument import AssetClass, Instrument


class TestUserActualUniverse:
    """test/test.py 里 MomentumStrategy 与 Diversification 真实用到的标的。"""

    @pytest.mark.parametrize("name", [
        "纳斯达克100ETF", "纳指科技ETF", "标普500ETF",
        "标普生物科技ETF", "恒生科技ETF",
    ])
    def test_cross_border_etfs_are_t0_and_exempt(self, name):
        inst = Instrument.from_code(name)
        assert inst.asset_class is AssetClass.ETF
        assert inst.t_plus_1 is False, f"{name} 是跨境 ETF，T+0"
        assert inst.stamp_duty_exempt is True

    @pytest.mark.parametrize("name", ["黄金ETF", "黄金ETF基金"])
    def test_gold_etf_is_t0(self, name):
        inst = Instrument.from_code(name)
        assert inst.asset_class is AssetClass.ETF
        assert inst.t_plus_1 is False

    @pytest.mark.parametrize("name", ["沪深300ETF", "创业板ETF", "银行ETF"])
    def test_domestic_equity_etf_is_t1(self, name):
        inst = Instrument.from_code(name)
        assert inst.asset_class is AssetClass.ETF
        assert inst.t_plus_1 is True, f"{name} 是境内股票型 ETF，T+1"
        assert inst.stamp_duty_exempt is True, "ETF 一律免印花税"


class TestEtfStampDutyExemption:
    """ETF 免印花税是正确性要求，不是优化项：本仓库的策略交易的几乎全是 ETF。"""

    def test_etf_and_lof_and_bond_are_exempt(self):
        for code in ["沪深300ETF", "510300", "159915", "160632", "110038"]:
            assert Instrument.from_code(code).stamp_duty_exempt is True

    def test_stocks_pay_stamp_duty(self):
        for code in ["长江电力", "600519", "300750", "688981"]:
            assert Instrument.from_code(code).stamp_duty_exempt is False


class TestT0Classification:
    """代码判定的 T+0 分支——名称拿不到时的唯一依据。"""

    @pytest.mark.parametrize("code,why", [
        ("511990", "华宝添益，货币 ETF"),
        ("511880", "银华日利，货币 ETF"),
        ("511010", "国债 ETF"),
        ("518880", "黄金 ETF"),
        ("513100", "纳指 ETF，跨境"),
    ])
    def test_sh_t0_etfs(self, code, why):
        inst = Instrument.from_code(code)
        assert inst.asset_class is AssetClass.ETF
        assert inst.t_plus_1 is False, f"{code}（{why}）应为 T+0"

    @pytest.mark.parametrize("code,why", [
        ("159001", "深市货币 ETF"),
        ("159934", "深市黄金 ETF"),
        ("159926", "深市债券 ETF"),
    ])
    def test_sz_t0_etfs(self, code, why):
        assert Instrument.from_code(code).t_plus_1 is False, f"{code}（{why}）应为 T+0"

    def test_convertible_bond_is_t0(self):
        inst = Instrument.from_code("110038")
        assert inst.asset_class is AssetClass.BOND
        assert inst.t_plus_1 is False, "可转债 T+0"

    def test_domestic_equity_etf_code_stays_t1(self):
        assert Instrument.from_code("159915").t_plus_1 is True


class TestStockBoardLimits:
    @pytest.mark.parametrize("code,expected", [
        ("600519", 0.10),   # 沪市主板
        ("000001", 0.10),   # 深市主板
        ("002594", 0.10),   # 原中小板，已并入主板
        ("300750", 0.20),   # 创业板
        ("688981", 0.20),   # 科创板
    ])
    def test_limit_pct(self, code, expected):
        inst = Instrument.from_code(code)
        assert inst.asset_class is AssetClass.STOCK
        assert inst.limit_pct == pytest.approx(expected)

    def test_cross_border_etf_has_no_limit(self):
        """跨境 ETF 无涨跌幅限制——`inf` 表示不参与一字板判定。"""
        assert Instrument.from_code("纳指科技ETF").limit_pct == float("inf")

    @pytest.mark.parametrize("code", ["513100", "513050", "513500"])
    def test_cross_border_limit_is_detected_by_code_alone(self, code):
        """回归守卫：513xxx 全靠代码就能判出无涨跌幅。

        判成 10% 会凭空造出一堆"一字板拒单"，把跨境 ETF 的换手率压掉。
        """
        inst = Instrument.from_code(code)
        assert inst.asset_class is AssetClass.ETF
        assert inst.limit_pct == float("inf")
        assert inst.t_plus_1 is False

    @pytest.mark.parametrize("code,expected", [
        ("510300", 0.10),   # 境内股票型 ETF
        ("518880", 0.10),   # 黄金 ETF 有涨跌幅限制，别和跨境混为一谈
        ("511990", 0.10),   # 货币 ETF 同样有
    ])
    def test_domestic_etfs_keep_their_limit(self, code, expected):
        assert Instrument.from_code(code).limit_pct == pytest.approx(expected)


class TestNameFallback:
    """旧代码大量按中文简称取数，这条路径是主力而不是兜底。"""

    def test_plain_chinese_name_is_a_stock(self):
        inst = Instrument.from_code("长江电力")
        assert inst.asset_class is AssetClass.STOCK
        assert inst.stamp_duty_exempt is False

    def test_name_with_etf_keyword_is_an_etf(self):
        assert Instrument.from_code("某某ETF").asset_class is AssetClass.ETF


class TestOverrides:
    """规则表是维护型常量，判断不准的标的必须能手工钉死。"""

    def test_asset_class_override(self):
        inst = Instrument.from_code("奇怪的名字", asset_class_override=AssetClass.BOND)
        assert inst.asset_class is AssetClass.BOND
        assert inst.stamp_duty_exempt is True

    def test_t_plus_1_override(self):
        inst = Instrument.from_code("沪深300ETF", t_plus_1_override=False)
        assert inst.t_plus_1 is False

    def test_empty_code_raises(self):
        with pytest.raises(ValueError):
            Instrument.from_code("")


class TestDescribe:
    def test_describe_is_human_readable(self):
        text = Instrument.from_code("纳指科技ETF").describe()
        assert "etf" in text and "T+0" in text and "免印花税" in text
