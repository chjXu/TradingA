"""标的类型识别。

成本模型（ETF 免印花税）和交易规则（T+1 vs T+0、涨跌停幅度）都挂在这里，
所以这个模块的准确度直接影响回测数字。

旧代码完全没有这一层：两个策略交易的其实全是 ETF，却按股票的印花税口径
在心理上估算，实际又是零成本回测——三重错位。

⚠️ 下面两张表是**维护型常量**。代码前缀规则来自公开的证券编码惯例，
但 T+0/T+1 的适用范围最终由券商与交易所规则决定，**建议按你的实际券商核实后固化**。
所有判断都可以用 `Instrument(...)` 显式覆写。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

__all__ = ["AssetClass", "Instrument"]

# 纯数字代码。其余一律当作中文名处理（旧代码大量按名称取数，如 '沪深300ETF'）。
_NUMERIC_CODE = re.compile(r"^\d{6}$")

# 上交所 ETF：510/511/512/513(跨境)/515/516/517/518(黄金)/560/561/562/563/588(科创)
# 深交所 ETF：159xxx
_SH_ETF_PREFIXES = ("510", "511", "512", "513", "515", "516", "517", "518",
                    "520", "560", "561", "562", "563", "588", "589")
_SZ_ETF_PREFIXES = ("159",)

# LOF（上市开放式基金，股票型按 T+1）
_SH_LOF_PREFIXES = ("501", "502", "505", "506")
_SZ_LOF_PREFIXES = ("160", "161", "162", "163", "164", "165", "166", "167", "168")

# 债券：沪可转债 110/113，深可转债 123/127/128，国债/企业债 01x/10x/11x/12x
_BOND_PREFIXES = ("110", "111", "113", "118", "120", "123", "127", "128")

# 股票板块
_STAR_PREFIXES = ("688", "689")          # 科创板，20% 涨跌幅
_CHINEXT_PREFIXES = ("300", "301", "302")  # 创业板，20% 涨跌幅
_BSE_PREFIXES = ("43", "83", "87", "88", "920")  # 北交所，30% 涨跌幅

# T+0 的 ETF 代码区间。名称拿不到时必须靠代码判，否则会把货币 ETF 当成
# 境内股票型 ETF 而错判成 T+1，直接把日频轮动策略卡死。
#   511xxx 沪市债券/货币 ETF（511010 国债、511880 银华日利、511990 华宝添益）
#   513xxx 沪市跨境 ETF
#   518xxx 沪市黄金 ETF
_T0_ETF_PREFIXES = ("511", "513", "518")
_T0_ETF_CODES = frozenset({
    "159001", "159003", "159005", "159009",   # 深市货币 ETF
    "159926", "159972",                        # 深市债券 ETF
    "159934", "159937",                        # 深市黄金 ETF
})

# 跨境（QDII）ETF **无涨跌幅限制**，这是它和境内 ETF 的关键区别。
# 513xxx 全部是沪市跨境 ETF，可以纯靠代码判定；深市跨境 ETF 混在 159xxx 里，
# 前缀分不出来，只能靠名称关键字。两者都要用，缺一个就会把无涨跌幅的
# 跨境 ETF 当成 10% 限制，凭空造出一堆"一字板拒单"。
_CROSS_BORDER_ETF_PREFIXES = ("513",)

# 名称关键字 —— 旧代码几乎全部按中文名取数，所以这条路径是主力而非兜底。
_CROSS_BORDER_HINTS = ("纳斯达克", "纳指", "标普", "道琼斯", "恒生", "港股",
                       "德国", "法国", "日经", "海外", "中概", "美国", "亚太")
_GOLD_HINTS = ("黄金", "白银", "有色", "商品")
_BOND_ETF_HINTS = ("国债", "城投债", "信用债", "可转债", "政金债", "债")
_MONEY_ETF_HINTS = ("货币", "添益", "日利", "现金")
_ETF_HINTS = ("ETF", "etf")
_LOF_HINTS = ("LOF", "lof")


class AssetClass(Enum):
    STOCK = "stock"
    ETF = "etf"
    LOF = "lof"
    BOND = "bond"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Instrument:
    """单个标的的类型信息。`code` 可以是 6 位数字代码，也可以是中文简称。"""

    code: str
    name: str = ""

    # 显式覆写开关：None 表示按下面的规则自动判定。
    # 规则表是维护型常量，遇到判断不准的标的就用这两个参数钉死。
    asset_class_override: AssetClass | None = None
    t_plus_1_override: bool | None = None

    def __post_init__(self) -> None:
        if not self.code:
            raise ValueError("code 不能为空")

    # ------------------------------------------------------------ 构造

    @classmethod
    def from_code(
        cls,
        code: str,
        name: str = "",
        asset_class_override: AssetClass | None = None,
        t_plus_1_override: bool | None = None,
    ) -> "Instrument":
        """按代码或中文简称构造，并允许显式覆写自动判定结果。"""
        return cls(
            code=str(code),
            name=name,
            asset_class_override=asset_class_override,
            t_plus_1_override=t_plus_1_override,
        )

    @property
    def display(self) -> str:
        return self.name or self.code

    @property
    def _digits(self) -> str:
        """6 位数字代码；中文名返回空串。"""
        return self.code if _NUMERIC_CODE.match(self.code) else ""

    def _haystack(self) -> str:
        """用于关键字匹配的文本：代码 + 名称。"""
        return f"{self.code}{self.name}"

    # ------------------------------------------------------------ 分类

    @property
    def asset_class(self) -> AssetClass:
        if self.asset_class_override is not None:
            return self.asset_class_override

        text = self._haystack()
        digits = self._digits

        # 名称关键字优先。旧代码按中文名取数，代码列常常拿不到。
        if any(h in text for h in _ETF_HINTS):
            return AssetClass.ETF
        if any(h in text for h in _LOF_HINTS):
            return AssetClass.LOF

        if digits:
            if digits.startswith(_SH_ETF_PREFIXES + _SZ_ETF_PREFIXES):
                return AssetClass.ETF
            if digits.startswith(_SH_LOF_PREFIXES + _SZ_LOF_PREFIXES):
                return AssetClass.LOF
            if digits.startswith(_BOND_PREFIXES):
                return AssetClass.BOND
            # 剩下的按股票处理：主板 600/601/603/605/000/001/002/003，
            # 科创板 688/689，创业板 300/301，北交所 43x/83x/87x/88x/920。
            if digits[0] in "0369" or digits.startswith(_BSE_PREFIXES):
                return AssetClass.STOCK
            return AssetClass.UNKNOWN

        # 没有代码、也没有基金关键字的中文名，按股票处理。
        # 旧代码大量写 ['长江电力'] 这类简称，落到 UNKNOWN 会让印花税口径出错。
        return AssetClass.STOCK

    @property
    def is_etf(self) -> bool:
        return self.asset_class is AssetClass.ETF

    # ------------------------------------------------------------ 成本口径

    @property
    def stamp_duty_exempt(self) -> bool:
        """是否免征印花税。

        ETF 与 LOF 在二级市场交易**不缴印花税**，这是正确性要求而非优化项：
        本仓库的两个策略交易的标的全是 ETF，按股票口径算会把成本高估一倍以上。
        债券同样免征。
        """
        return self.asset_class in (AssetClass.ETF, AssetClass.LOF, AssetClass.BOND)

    # ------------------------------------------------------------ 交易规则

    @property
    def t_plus_1(self) -> bool:
        """当日买入是否次日才可卖出。

        境内股票与境内股票型 ETF 为 T+1；**跨境 ETF、黄金 ETF、债券 ETF、
        货币 ETF 为 T+0**。这条对动量策略影响显著——它正是在跨境 ETF 之间
        做日频轮动，T+1 会直接把当日换手卡死。
        """
        if self.t_plus_1_override is not None:
            return self.t_plus_1_override

        asset_class = self.asset_class
        if asset_class is AssetClass.STOCK:
            return True
        if asset_class is AssetClass.UNKNOWN:
            # 认不出来时按最保守的 T+1 处理，宁可高估约束。
            return True
        if asset_class is AssetClass.BOND:
            # 可转债与债券 T+0。
            return False

        # ETF / LOF：名称关键字优先，其次看代码区间。
        text = self._haystack()
        if any(h in text for h in _MONEY_ETF_HINTS):
            return False
        if any(h in text for h in _BOND_ETF_HINTS):
            return False
        if any(h in text for h in _GOLD_HINTS):
            return False
        if any(h in text for h in _CROSS_BORDER_HINTS):
            return False

        digits = self._digits
        if digits and (digits.startswith(_T0_ETF_PREFIXES) or digits in _T0_ETF_CODES):
            return False

        # 剩余按境内股票型 ETF/LOF 处理。
        return True

    @property
    def limit_pct(self) -> float:
        """单日涨跌幅限制，用于判断一字板能否成交。"""
        digits = self._digits
        if self.asset_class is AssetClass.STOCK:
            if digits.startswith(_STAR_PREFIXES) or digits.startswith(_CHINEXT_PREFIXES):
                return 0.20
            if digits.startswith(_BSE_PREFIXES):
                return 0.30
            return 0.10
        # ETF/LOF 的涨跌幅限制为 10%；跨境 ETF 无涨跌幅限制。
        if self.asset_class in (AssetClass.ETF, AssetClass.LOF):
            if any(h in self._haystack() for h in _CROSS_BORDER_HINTS):
                return float("inf")
            if digits.startswith(_CROSS_BORDER_ETF_PREFIXES):
                return float("inf")
            return 0.10
        return float("inf")

    # ------------------------------------------------------------ 展示

    def __str__(self) -> str:
        return f"{self.display}({self.asset_class.value})"

    def describe(self) -> str:
        """人类可读的一行摘要，用于报告自检块。"""
        return (
            f"{self.display}: {self.asset_class.value}, "
            f"{'T+1' if self.t_plus_1 else 'T+0'}, "
            f"{'免印花税' if self.stamp_duty_exempt else '缴印花税'}, "
            f"涨跌幅{'∞' if self.limit_pct == float('inf') else f'{self.limit_pct:.0%}'}"
        )
