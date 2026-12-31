"""界面用的预设与常量。

单独成文件是为了让测试能直接引用它们，而不必去解析控件代码。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from ..data import treasury
from ..portfolio.cost import CostModel
from ..strategy.momentum import MOMENTUM_PROFILES
from ..strategy.vix_sp500 import VIX_PROFILES, VIX_STRATEGIES, VIX_THRESHOLD_STRATEGIES, VixThreshold

__all__ = [
    "BACKTEST_MODES",
    "COST_PRESETS",
    "DEFAULT_BENCHMARK",
    "DEFAULT_END",
    "DEFAULT_START",
    "DEFAULT_STRATEGY",
    "DEFAULT_VALIDATION_STRATEGY",
    "DEFAULT_SINGLE_STRATEGY",
    "DEFAULT_MOMENTUM_STRATEGY",
    "ALLOCATION_STRATEGY",
    "VALIDATION_OPTIONS",
    "MOMENTUM_PROFILES",
    "VALIDATION_STRATEGIES",
    "VIX_STRATEGIES",
    "VIX_PROFILES",
    "VIX_THRESHOLD_STRATEGIES",
    "ASSET_CATEGORIES",
    "ASSET_DEFAULT_CODES",
    "ASSET_DEFAULT_NAMES",
    "ASSET_DEFAULT_WEIGHTS",
    "REAL_CODE_PRESETS",
    "FILL_MODES",
    "MARKET_FQTS",
    "MARKET_PANELS",
    "MARKET_PERIOD_DEFAULT",
    "MARKET_PERIODS",
    "MarketPanel",
    "MarketPeriod",
    "MODE_BROWSE",
    "MODE_SINGLE",
    "MODE_VALIDATE",
    "MODE_COMPARE",
    "STRATEGY_LABELS",
    "MODE_SWEEP",
    "MODES",
    "NAV_DEFAULT",
    "NAV_SECTIONS",
    "OVERLAYS",
    "OVERLAY_BOLL",
    "OVERLAY_DEFAULT",
    "OVERLAY_MA",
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

MODE_VALIDATE = "滚动验证"
MODE_COMPARE = "实验对比"
BACKTEST_MODES = (MODE_VALIDATE, MODE_SINGLE, MODE_SWEEP, MODE_COMPARE)
ALLOCATION_STRATEGY = "multi_etf_primary"
DEFAULT_STRATEGY = ALLOCATION_STRATEGY
DEFAULT_VALIDATION_STRATEGY = DEFAULT_STRATEGY
DEFAULT_SINGLE_STRATEGY = "vix_extreme"
DEFAULT_MOMENTUM_STRATEGY = "momentum_growth"
VIX_EXIT_MODES = {"cash": "清仓持有现金", "keep_half": "保留 50% 底仓", "idle_bond": "清仓转入十年国债 ETF"}


def vix_exit_mode(params):
    return "idle_bond" if params.get("idle_bond") else "keep_half" if params.get("keep_half") else "cash"


# 通用 WalkForward 只接收动量策略。多 ETF 使用独立的联合选参和记录格式。
VALIDATION_STRATEGIES = (*MOMENTUM_PROFILES, "momentum", "managed_momentum")
VALIDATION_OPTIONS = (ALLOCATION_STRATEGY, *VALIDATION_STRATEGIES)
STRATEGY_LABELS = {
    ALLOCATION_STRATEGY: "多 ETF 动态资产配置 · 主验证版",
    **{key: cls.name for key, cls in VIX_PROFILES.items()},
    **{key: cls.name for key, cls in MOMENTUM_PROFILES.items()},
    "vix_threshold": VixThreshold.name,
    "vix_sp500": "标普 500 · VIX 控仓",
    "buy_and_hold": "买入并持有",
    "diversification": "固定权重再平衡",
    "equal_weight": "等权买入并持有",
    "momentum": "动量轮动",
    "managed_momentum": "动态仓位动量轮动",
    "trend_rotation": "趋势分散轮动",
}

#: 默认基准。★ 是一个**代码**（中证500ETF），不是中文简称——界面只走真实
#: 行情，而真实通道不认中文名。用别的标的当基准要自己填代码。
DEFAULT_BENCHMARK = "510500"

#: 侧栏顶部的一级导航。**选项值就是这四个中文字**——和 `MODES` 一样，它们会被
#: 写进 `session_state[keys.NAV]`，改文案等于改状态键里存的东西。
#:
#: 与工作台侧栏和载入配置时的目标页保持一致。
NAV_SECTIONS: tuple[str, ...] = ("总览", "日报", "资产", "再平衡", "定投", "行情", "估值", "宏观", "研究", "生命周期", "策略", "回测", "交易", "风控")
NAV_DEFAULT = "总览"

#: 标的输入框的初值。刻意挑三种不同类型的标的（沪市股票 / 深市股票 /
#: 沪市 ETF），让用户第一次点开就能看见「标的类型决定成本与 T+1/T+0」这件事。
REAL_CODE_PRESETS: tuple[str, ...] = ("600519", "000001", "510300")

#: 回测标的类别和离线初始池。完整选项从名称表读取，刷新后可下拉选择更多标的。
ASSET_CATEGORIES: tuple[str, ...] = ("个股", "ETF")
ASSET_DEFAULT_CODES: dict[str, tuple[str, ...]] = {
    "个股": ("600519", "000001"),
    "ETF": ("159655", "159659", "159509", "159687", "159545"),
}
ASSET_DEFAULT_NAMES: dict[str, str] = {
    "600519": "贵州茅台",
    "000001": "平安银行",
    "510300": "沪深300ETF华泰柏瑞",
    "510500": "中证500ETF南方",
    "159915": "创业板ETF易方达",
    "588000": "科创50ETF华夏",
    "513500": "标普500ETF博时",
    "513100": "纳指ETF国泰",
    "518880": "黄金ETF华安",
    "511090": "30年国债ETF鹏扬",
    treasury.CODE: treasury.NAME,
    "159655": "标普500ETF华夏",
    "159659": "纳斯达克100ETF招商",
    "159509": "纳指科技ETF景顺",
    "159687": "亚太精选ETF南方",
    "159545": "港股通红利低波ETF易方达",
}
ASSET_DEFAULT_WEIGHTS: dict[str, float] = {
    "159655": 0.35,
    "159659": 0.15,
    "159509": 0.05,
    "159687": 0.20,
    "159545": 0.25,
}

#: 成本预设。`CostModel()` 本身就是"真实成本"——没有另一个叫 DEFAULT 的常量。
COST_PRESETS: dict[str, str] = {
    "realistic": (
        "真实成本（佣金 2.5bp / 最低 5 元、印花税 5bp 仅卖出、过户费 0.1bp、"
        "滑点 2bp、整手 100 股、ETF 免印花）"
    ),
    "zero": "交易费用和滑点均设为零，仅用于成本敏感性分析。",
}

#: 成交模式。键就是引擎 `fill` 参数接受的值。
FILL_MODES: dict[str, str] = {
    "next_open": "收盘计算信号，下一交易日按开盘价模拟成交。",
    "same_close": "使用当日收盘信号并以同一收盘价成交，结果偏乐观。",
    "legacy": "旧版模式用收盘后的信号按当天开盘价成交，存在前视偏差，仅用于历史对账。",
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
    #: 这个区域要在页面上补一句话时用的。没有就是 `None`。
    #:
    #: ★ **2026-09-18 起四个区域一个都不带**：唯一那条（「日韩指数」画的是
    #:   代理基金，不是指数本身）被用户点名删了，事实搬去了 `MARKET_PANELS`
    #:   上面的 ★。★ 字段和 `views.render_market_panel` 里那次打印**都留着**
    #:   ——删的只是页面上那段字（和 `Quote` / `volume_ma_readout` 那两次同一
    #:   个做法）。
    #: ★ 全场通用的口径问题**从来不属于这里**，走 `views.MARKET_CALIBER`。
    note: str | None = None


#: ★ 行情页**每只标的自己挑复权口径**：依次试 `1`（前复权）→ `0`（不复权），
#: 第一份**非空**的算数（循环在 `market._fetch` 里）。
#:
#: **为什么不是"本地把不复权算成前复权"**：前复权价 = 原始价 × 复权因子，因子
#: 来自除权除息（分红 / 送股 / 配股）那张表。那张表我们手上**没有**——
#: `web_source` 的三个 Transport 只解析 OHLCV，腾讯的 `qfqday` 是它拿那张表替
#: 我们算好的。从价格跳空去反推因子是猜，而"不许把猜测写成事实"是这一页的
#: 规矩（`docs/semantics.md`）。所以能不能给前复权，只取决于**通道有没有这只
#: 标的的复权序列**。
#:
#: 实测（2026-09-18，后缀空 / `qfq` / `hfq` 各请求一次）：
#:
#:     sh510300  沪深300ETF   `qfqday` ✅   `hfqday` ✅
#:     sz159915  创业板ETF    `qfqday` ✅   `hfqday` ✅
#:     sh513520  日经ETF      ❌ 三个后缀回的是**同一份** `day`
#:     sh000001 / sz399001    ❌ 同上
#:
#: ★ 指数那一行**不是损失**：指数没有除权除息，腾讯回的前复权、后复权、不复权
#:   是**逐位相同**的一份数据（`sh000001` 在 2026-09-18 都是收 3911.870），
#:   所以它退到 `0` 一行数字都没变。真正会退的只有 `sh513520` 这一类——连
#:   `hfqday` 都没有，本地无从算起。
#:   ★ 退没退过**在图上更看不出来**（除权日那根跳空和一根真跌长得一模一样），
#:   所以那句话由 `views.MARKET_CALIBER` 在**页头**讲；★ 格子里**不逐格标注**
#:   ——2026-09-18 用户看着页面点名不要那行字，别加回去。
#:
#: ★ 代价要认下来：**没有复权序列的那几格每次重跑要多打一次必然失败的请求**
#:   （腾讯回了 `day`、没有 `qfqday`），而失败的请求不进缓存，所以每次都要
#:   再来一遍。实测热缓存下 `sh000001` 0.28 s、`sh513520` 0.21 s。★ 美股那一格
#:   **不在此列**：`TencentUsTransport.supports()` 只认 `fqt=0`，回退链当场就
#:   拒了，一个请求都不发（实测 0.06 s，就是读缓存的时间）。
#:   换来的是**不必预先给标的分类**——"哪一只有没有复权序列"是通道说了算，
#:   在本地维护一张名单就是第二个会过期的真相。
#:
#: 反过来，回测那条路仍然是钉死的 `fqt=1`（`runner.build_source()`）——
#: 这条回退链只属于行情页，两边是分开的。
MARKET_FQTS = (1, 0)


class MarketPeriod(NamedTuple):
    """一个 K 线周期：界面上那句话 + 怎么合并 + 去取多久。

    ★ **周期不是去调通道的周/月线接口**，是**在本地把日线合并**（`market.resample`）。
      理由：`web_source.py` 里那几条周月线端点在这台机器上**从没实测过**，
      而"不写没验证的代码"是这个仓库的规矩；本地合并还白送一个年线——没有任何
      通道提供它。
    """

    #: 界面上的中文，同时也是写进 `session_state[keys.MARKET_PERIOD]` 的值
    #: （和 `MODES` / `NAV_SECTIONS` 同一条规矩：改文案等于改状态键里存的东西）。
    #: ★ 2026-09-18 从「日线 / 周线 / 月线 / 年线」改成「**日K / 周K / 月K / 年K**」
    #:   ——东财那一排标签就是这么写的（用户点名）。改的是**显示**，但因为它同时
    #:   是状态键里的值，`tests/test_ui_*.py` 里那些 `period_of("周线")` 也得跟着
    #:   改成 `period_of("周K")`。★ 它**只**出现在那一排标签上（`widgets.market_period`），
    #:   不进任何整句文案——所以不必为它另立一个"显示名"字段，一处就是一处。
    label: str
    #: pandas 重采样规则。`None` = 就是日线，原样画。
    rule: str | None
    #: 往回取多少年**日线**。
    #:
    #: ★ 周期越长取得越久，这样切周期时图上的**根数**差不多（不然切到年线
    #:   就只剩一根，切到周线是密密麻麻的一片，两次都很像"坏了"）。
    #:   换算：1 年 ≈ 244 根日线，5 年 ≈ 260 根周线，11 年 ≈ 132 根月线。
    lookback_years: int
    #: 打开时**先显示**多少个月。按"三个月日线"折成该周期的自然单位
    #: （周线 ×5、月线 ×21、年线 ×244），所以四种周期的初始密度是接近的。
    #:
    #: ★ 年线那一档（240 个月 = 20 年）**故意大于任何通道能给的长度**：反正是
    #:   "全画出来"，而 `market.view_window` 会把起点夹在数据第一根上——不需要
    #:   为它写一个"全部"的特例。
    view_months: int


#: 行情页「周期」的四个选项。★ **顺序就是那一排标签的顺序**，日K 在最前面（默认）。
#:
#: ★ 2026-09-18 从「日线 / 周线 / 月线 / 年线」改成「**日K / 周K / 月K / 年K**」，
#:   照东财那一排标签（用户点名）。★ 四个字是**整格宽**的一排标签栏里印的
#:   （`widgets.market_period` + `app._CSS` 里那几条 `stRadioOption` 规则），
#:   不是以前那种挤在角落的横排 radio——短名字在这一排里也更像标签。
#:
#: ★ `lookback_years` 是按**根数**定的，不是按通道上限定的：四种周期都想要
#:   "默认视野约 60 根 + **最长那根均线**的预热"，折成日线就是 1 / 5 / 11 / 20 年。
#:   ★ 最长窗口是 `MA_WINDOWS` 里的 60（2026-09-18 从 20 加到 60 的那一次），
#:   于是**月线那一档当场不够了**：10 年月线只有 120 根，而视野 63 + 预热 60
#:   = 123——差 3 根。所以月线从 10 年改成 **11 年**（132 根）。
#:   这条不是"看着别扭"，是 `tests/test_ui_market.py` 里那条把"取多少"和
#:   "看多少"绑在一起的断言算出来的；年线那一档仍然故意在断言之外（见那里）。
#:
#: ★ 于是后面三档**明知**超过回退链里那两条通道（`web_source.py` 顶部那张表）：
#:   新浪一条最多 1023 根日线（≈4 年）、腾讯美股 640 根（≈2.5 年）。只有主通道
#:   （腾讯 A 股，按日期分页，实测 20 年 = 4861 根）给得起。
#:   ★ 超出**不等于**可以不说：够不着的那一截由 `market.short_note` 在图下面
#:   写明图上第一根是哪天（措辞**不说成因**——"通道只能给 2.5 年"和"这只标的
#:   上市晚"从 frame 上分不出来，和浏览页那条「数据缺口（成因未知）」同一个
#:   道理）。实测：上证指数取 20 年拿到 4861 根，道琼斯取 3 年只剩 641 根。
MARKET_PERIODS: tuple[MarketPeriod, ...] = (
    MarketPeriod("日K", None, 1, 3),
    MarketPeriod("周K", "W-FRI", 5, 15),
    MarketPeriod("月K", "ME", 11, 63),
    MarketPeriod("年K", "YE", 20, 240),
)

#: 默认选哪个周期。★ 是 `MARKET_PERIODS` 里的 `label`，不是下标——下标会在
#: 增删档位时静默指到别的档上。
MARKET_PERIOD_DEFAULT = "日K"

#: K 线那一格**叠什么**：均线 或 布林线。**选项值就是这两个中文字**——和
#: `MODES` / `MARKET_PERIODS` 同一条规矩：它们会被写进 `session_state`
#: （`keys.overlay_key`），改文案等于改状态键里存的东西。
#:
#: ★ **二选一，不是一个复选框一个开关**（用户 2026-09-18 选的，照东财 K 线页
#:   那个「均线 ▾」下拉）：布林线三条轨 + 五条均线一起画是十一条线挤在一格里，
#:   而图上只表现为"有点乱"，不报错。
#: ★ 它和「周期」是**同一层**的东西（都是"这张图怎么画"），所以摆在同一个框里、
#:   同一行上，见 `widgets.market_controls`。
OVERLAY_MA = "均线"
OVERLAY_BOLL = "布林线"

#: radio 的选项顺序，**就是界面上的顺序**：均线在前（那是默认、也是更常用的
#: 那一套）。
OVERLAYS: tuple[str, ...] = (OVERLAY_MA, OVERLAY_BOLL)

#: 默认叠哪一套。★ 是 `OVERLAYS` 里的**值**，不是下标（同 `MARKET_PERIOD_DEFAULT`）。
OVERLAY_DEFAULT = OVERLAY_MA


#: ★ 「日韩指数」那一格画的是**代理，不是指数本身**，这段话 2026-09-18 之前
#:   印在页面上（`MarketPanel.note`），用户点名删了——**删的只是页面上那段字，
#:   事实不变**，所以记在这里：
#:
#:   日经、韩国的指数本身**没有 K 线通道**。腾讯不认 `jp` / `kr` 前缀
#:   （`jpNI225`、`krKS11` 都回 `param error`），新浪的全球 K 线服务已经下线
#:   ——它只剩一条实时快照（`int_nikkei` 给「日经指数,44946.64,…」），韩国连
#:   快照都没有。所以那一格的四个代码是**跟踪它们的 A 股上市基金**：
#:   上面三只是日经225，最后一只（`sh513310`）**不是指数基金**，是中韩半导体
#:   主题基金。★ 换代码时要知道这件事——`sh513310` 和上面三只不是一类东西。
#:   ★ 页面上没有这句话，所以**看那一格的人看不出它是代理**。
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
