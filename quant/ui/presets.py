"""界面用的预设与常量。

单独成文件是为了让测试能直接引用它们，而不必去解析控件代码。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..portfolio.cost import CostModel

__all__ = [
    "COST_PRESETS",
    "DEFAULT_BENCHMARK",
    "DEFAULT_END",
    "DEFAULT_START",
    "REAL_CODE_PRESETS",
    "FILL_MODES",
    "MARKET_FQT",
    "MARKET_PANELS",
    "MARKET_RANGE_DEFAULT",
    "MARKET_RANGES",
    "MarketPanel",
    "MODE_BROWSE",
    "MODE_SINGLE",
    "MODE_SWEEP",
    "MODES",
    "NAV_DEFAULT",
    "NAV_SECTIONS",
    "describe_instrument",
]

DEFAULT_START = "2022-01-01"
DEFAULT_END = "2024-12-31"

#: 侧栏「模式」radio 的三个取值。**选项值就是这三个字符串**——它们会被
#: 存进 `session_state[keys.MODE]`，而「载入」还要把 `MODE_SINGLE` 写回去。
#:
#: ★ 它们住在 `presets.py` 而不是 `sweep.py`：数据浏览与参数扫描毫无关系，
#: 而这三个是同一层的三个值。和 `COST_PRESETS`/`FILL_MODES` 是同一类东西
#: ——界面词汇，放一起才找得到。
MODE_SINGLE = "单次回测"
MODE_SWEEP = "参数扫描"
MODE_BROWSE = "数据浏览"

#: radio 的选项顺序，**就是界面上的顺序**。按字母排会变成
#: 「单次回测 / 参数扫描 / 数据浏览」之外的另一种排列，没有理由。
MODES: tuple[str, ...] = (MODE_SINGLE, MODE_SWEEP, MODE_BROWSE)

#: 默认基准。★ 是一个**代码**（中证500ETF），不是中文简称——界面只走真实
#: 行情，而真实通道不认中文名。用别的标的当基准要自己填代码。
DEFAULT_BENCHMARK = "510500"

#: 侧栏顶部的一级导航。**选项值就是这四个中文字**——和 `MODES` 一样，它们会被
#: 写进 `session_state[keys.NAV]`，改文案等于改状态键里存的东西。
#:
#: ★ 这一层**目前只是壳**：点它只换高亮，不动下面的内容。四个分区各自装什么
#: 写在 `widgets._NAV_STYLE` 的 tooltip 里；图标（streamlit 语法）也在那里，
#: 因为这个模块必须保持 streamlit 无关。
NAV_SECTIONS: tuple[str, ...] = ("行情", "交易", "工具", "量化")

#: 默认停在哪一格。★ 是「量化」而不是列表第一项：一级导航的默认项应该指向
#: 这个应用**自己的用途**（回测），而不是字母 / 书写顺序上的第一个。
NAV_DEFAULT = "量化"

#: 标的输入框的初值。刻意挑三种不同类型的标的（沪市股票 / 深市股票 /
#: 沪市 ETF），让用户第一次点开就能看见「标的类型决定成本与 T+1/T+0」这件事。
REAL_CODE_PRESETS: tuple[str, ...] = ("600519", "000001", "510300")

#: 成本预设。`CostModel()` 本身就是"真实成本"——没有另一个叫 DEFAULT 的常量。
COST_PRESETS: dict[str, str] = {
    "realistic": (
        "真实成本（佣金 2.5bp / 最低 5 元、印花税 5bp 仅卖出、过户费 0.1bp、"
        "滑点 2bp、整手 100 股、ETF 免印花）"
    ),
    "zero": (
        "零成本（ZERO_COST）——**仅用于与旧代码对账**。"
        "用它跑出来的高收益不是策略能力，是没扣钱。"
    ),
}

#: 成交模式。键就是引擎 `fill` 参数接受的值。
FILL_MODES: dict[str, str] = {
    "next_open": "T 日收盘决策、T+1 开盘成交（默认，唯一物理可执行的模式）",
    "same_close": "T 日收盘决策、T 日收盘成交（乐观，收盘价在决策那一刻已确定）",
    "legacy": (
        "⚠️ 复刻旧代码：T 日收盘算信号、**用当日开盘价成交**。"
        "当日开盘发生在收盘之前，这个价格在决策时刻还不存在——"
        "**这是前视偏差**，只用于新旧对账。"
    ),
}


# --------------------------------------------------------------------------- 行情页

@dataclass(frozen=True)
class MarketPanel:
    """行情页的一个区域：一个标题、一张 K 线、一个选标的的下拉。

    `choices` 是 `(代码, 中文名)`。★ **代码在前**，因为取数只认代码；名字是给
    人看的、来自通道的返回（不是这里编的）。两者一起放，是因为下拉里必须同时
    出现——只给代码没人认得出，只给名字取不了数。
    """

    title: str
    choices: tuple[tuple[str, str], ...]
    #: 这个区域必须在页面上如实说清的事。没有就是 `None`。
    #: ★ 只用来讲**这个区域特有的**口径问题；全场通用的那一条走页级的
    #:   `MARKET_CALIBER`（在 `views.py`），不要在这里重复一遍。
    note: str | None = None


#: ★ 行情页**一律不复权**（`fqt=0`），四个区域都是。
#:
#: 两个理由，都不是偏好：
#:
#: 1. **指数根本没有复权价**。腾讯对 `sh000001` / `usDJI` 这些只回 `day` 节点，
#:    没有 `qfqday`（实测 2026-09-16）。要 `fqt=1` 会撞上 `_empty` 那条
#:    「有行情但没有前复权序列」，也就是区域 1、2 直接画不出来。
#: 2. **一堆场内基金也没有复权序列**，而且是常见的那几只：`sh513520` /
#:    `sh513000` / `sh513880` / `sh513310` / `sz159915` / `sh512880` 实测都没有
#:    （`sh510300` / `sh510500` / `sh588000` / `sh513500` 有）。按区域分开设
#:    口径，就会变成"这个格子的下拉里一半选项点下去报错"——而错的是**口径**，
#:    不是那只标的。
#:
#: 代价：ETF 与股票图上会出现**除权日的跳空**（分红 / 送股），那不是行情。
#: 所以这一页必须把口径写在页面上（`views.MARKET_CALIBER`），不能默认用户知道。
#: 反过来，回测那条路仍然是前复权——的 `runner.build_source()` 里钉死 `fqt=1`，
#: 这一页的 `fqt=0` **不影响它**，两边是分开的。
MARKET_FQT = 0


#: 行情页「取数区间」的选项：界面上那句话 → 往回多少**年**。
#:
#: ★ 值就是界面上的中文（和 `MODES` / `NAV_SECTIONS` 同一条规矩）：这个下拉的
#:   选项列表**同时**是写进 `session_state[keys.MARKET_RANGE]` 的东西，改文案
#:   等于改状态键里存的值。
#:
#: ★ 上界为什么是 3 年，不是"3 年是个整数"：回退链里**最短的那条通道**决定
#:   能取多久，而它给的比要的短时**不报错**（见 `market.short_note`）。三条
#:   通道的实测上限（`web_source.py` 顶部那张表）：
#:
#:   * 腾讯 A 股 —— 按日期取、会分页，多长都行；
#:   * 新浪 —— `datalen` 一次最多 1023 根 ≈ 4 年（回退链最后一条）；
#:   * 腾讯美股 —— 只有 640 根 ≈ **2.5 年**，超了直接返空（`usfqkline/get`）。
#:
#:   3 年 ≈ 732 个交易日：A 股和新浪都够，**美股那一格够不着**——所以选到 3 年
#:   时道琼斯那张图会短一截。那一截不藏：`market.short_note` 会在图下面写明
#:   图上第一根是哪天（措辞**不说成因**——"通道只能给 2.5 年"和"这只标的上市晚"
#:   从 frame 上分不出来，和浏览页那条「数据缺口（成因未知）」同一个道理）。
MARKET_RANGES: tuple[tuple[str, int], ...] = (
    ("1 年", 1),
    ("2 年", 2),
    ("3 年", 3),
)

#: 默认选哪一档。★ 是 `MARKET_RANGES` 里的**一句话**，不是下标——下标会在
#: 增删档位时静默指到别的档上。
MARKET_RANGE_DEFAULT = "1 年"


MARKET_PANELS: tuple[MarketPanel, ...] = (
    MarketPanel(
        title="国内指数",
        choices=(
            ("sh000001", "上证指数"),
            ("sz399001", "深证成指"),
            ("sz399006", "创业板指"),
            ("sh000300", "沪深300"),
            ("sh000905", "中证500"),
            ("sh000016", "上证50"),
        ),
    ),
    MarketPanel(
        title="美股指数",
        choices=(
            ("usDJI", "道琼斯"),
            ("usINX", "标普500"),
            ("usIXIC", "纳斯达克"),
            ("usNDX", "纳斯达克100"),
        ),
    ),
    MarketPanel(
        title="日韩指数",
        choices=(
            ("sh513520", "日经ETF华夏"),
            ("sh513000", "日经225ETF易方达"),
            ("sh513880", "日经225ETF华安"),
            ("sh513310", "中韩半导体ETF华泰柏瑞"),
        ),
        note=(
            "★ **日经、韩国的指数本身没有 K 线通道**。腾讯不认 `jp` / `kr` 前缀"
            "（`jpNI225`、`krKS11` 都回 `param error`），新浪的全球 K 线服务已经"
            "下线——它只剩一条实时快照（`int_nikkei` 给「日经指数,44946.64,…」），"
            "韩国连快照都没有。所以这一格画的是**跟踪它们的 A 股上市基金**："
            "上面三只是日经225，最后一只不是指数基金，是**中韩半导体主题**基金。"
            "这是代理，不是指数本身。"
        ),
    ),
    MarketPanel(
        title="ETF",
        choices=(
            ("sh510300", "沪深300ETF华泰柏瑞"),
            ("sh510500", "中证500ETF南方"),
            ("sh588000", "科创50ETF华夏"),
            ("sh513500", "标普500ETF博时"),
            ("sh513100", "纳指ETF国泰"),
            ("sh518880", "黄金ETF华安"),
        ),
    ),
)


def describe_instrument(code: str) -> str:
    """一行说明某个标的的交易规则，由 `Instrument` 的实际判定生成。"""
    from ..data.instrument import AssetClass, Instrument

    inst = Instrument.from_code(code)
    kind = {
        AssetClass.STOCK: "股票",
        AssetClass.ETF: "ETF",
        AssetClass.LOF: "LOF",
        AssetClass.BOND: "债券",
        AssetClass.UNKNOWN: "未知类型",
    }[inst.asset_class]

    rules = ["T+1" if inst.t_plus_1 else "T+0"]
    rules.append("免印花税" if inst.stamp_duty_exempt else "印花税")
    limit = inst.limit_pct
    rules.append("无涨跌停" if limit == float("inf") else f"±{limit:.0%}")
    return f"{kind} · " + " · ".join(rules)


def cost_model_for(preset: str) -> CostModel:
    """成本预设 → `CostModel`。未知预设抛 `KeyError`。

    ★ 刻意**不**写成"不是 zero 就当 realistic"。

    那种写法的失败方式很难发现：一个拼错的键（或者旧版本 `_preflight`
    放行过的、缓存下来的 `RunSpec`）会静静地拿到真实成本，而用户以为
    自己选的是别的。回测照跑、有结果、数字看着合理——只是和他以为的
    配置不是一回事。宁可在这里炸。
    """
    if preset not in COST_PRESETS:
        raise KeyError(
            f"未知的成本预设 {preset!r}，可选：{'、'.join(COST_PRESETS)}"
        )
    if preset == "zero":
        from ..portfolio.cost import ZERO_COST

        return ZERO_COST
    return CostModel()
