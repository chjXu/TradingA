"""界面用的预设与常量。

单独成文件是为了让测试能直接引用它们，而不必去解析控件代码。
"""

from __future__ import annotations

import pandas as pd

from ..portfolio.cost import CostModel

__all__ = [
    "BENCHMARK_PRESETS",
    "CODE_PRESETS",
    "COST_PRESETS",
    "DEFAULT_BENCHMARK",
    "DEFAULT_END",
    "DEFAULT_START",
    "REAL_DEFAULT_BENCHMARK",
    "REAL_CODE_PRESETS",
    "SOURCES",
    "SOURCE_REAL",
    "SOURCE_SYNTHETIC",
    "SYNTHETIC_FLAG_DEFAULTS",
    "FILL_MODES",
    "MODE_BROWSE",
    "MODE_SINGLE",
    "MODE_SWEEP",
    "MODES",
    "SOURCE_PAD",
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

#: 默认基准。必须**不在** `CODE_PRESETS` 里——基准不能同时是策略交易的标的，
#: 引擎会（正确地）抛 `ConfigError`。
DEFAULT_BENCHMARK = "中证500ETF"

#: 数据源。「合成 / 真实」这个开关**只接单次回测与数据浏览两页**，
#: 参数扫描仍只用合成数据（真实数据下每格一次网络请求，会被放大几十倍）。
#: 键是英文（进 `RunSpec.source`、进缓存键），值是侧栏上显示的中文——
#: 与 `COST_PRESETS` / `FILL_MODES` 同一个形状。
SOURCE_SYNTHETIC = "synthetic"
SOURCE_REAL = "real"

SOURCES: dict[str, str] = {
    SOURCE_SYNTHETIC: "合成数据（不联网、可复现；四个「现实麻烦」开关只在这里生效）",
    SOURCE_REAL: (
        "真实行情（腾讯/新浪免费通道，落盘缓存）。"
        "★ 只认 **6 位数字代码**——旧代码那种中文简称（'沪深300ETF'）在真实通道里取不到。"
    ),
}

#: 真实模式下的基准：`DEFAULT_BENCHMARK` 是中文简称，真实通道取不到。
#: 510500 是中证500ETF 的代码，与它指同一只标的。
REAL_DEFAULT_BENCHMARK = "510500"

#: 真实模式的代码输入框初值。刻意挑三种不同类型的标的（沪市股票 / 深市股票 /
#: 沪市 ETF），让用户第一次点开就能看见「标的类型决定成本与 T+1/T+0」这件事。
REAL_CODE_PRESETS: tuple[str, ...] = ("600519", "000001", "510300")

#: 四个合成开关的默认值。**与 `RunSpec` 的字段默认值必须一致**——
#: 真实模式下界面把它们强制回这一组，`runner._preflight` 拿同一张表做校验。
#: 两处各写一份的话，「界面复位了但 preflight 认的是另一组」会直接让
#: 真实模式永远跑不起来，而报错消息里看不出是这里漂了。
SYNTHETIC_FLAG_DEFAULTS: dict[str, bool] = {
    "listing_jitter": True,
    "with_gaps": True,
    "with_limits": True,
    "with_zero_volume": True,
}

#: 数据源窗口相对回测区间**向前**的补量。
#:
#: 两个用途：一是保证合成出来的基准在回测起点时已经上市（否则相对指标
#: 全是 NaN，而图上什么都看不出来），二是给 `warmup > 0` 留出取数空间
#: （`DataPortal` 会向 `start` 之前取数，而数据源只能给出它自己范围内的）。
#:
#: 420 自然日 ≈ 290 个交易日 > `SyntheticConfig.max_listing_delay`（250）。
#: **这个不等式由测试钉住**（`test_ui_runner.py`），改了一边忘了另一边会红。
SOURCE_PAD = pd.Timedelta(days=420)

#: 标的预设。括注是 `Instrument` 据此推出的交易规则——把它显示出来，
#: 用户才能看见"标的类型决定成本与 T+1/T+0"这一层，而不是敲进一个
#: `Instrument` 判不出类型的字符串然后困惑于结果。
#:
#: 这些文案由 `describe_instrument` 生成，`test_ui_schema.py` 断言它们
#: 和 `Instrument.from_code` 的实际判定一致——文案不能和代码各说各话。
CODE_PRESETS: tuple[str, ...] = (
    "沪深300ETF",
    "纳指科技ETF",
    "黄金ETF基金",
    "600519",
    "300750",
    "688981",
)

#: 基准候选。刻意与 `CODE_PRESETS` 不相交。
BENCHMARK_PRESETS: tuple[str, ...] = (
    DEFAULT_BENCHMARK,
    "中证1000ETF",
    "创业板ETF",
    "恒生科技ETF",
)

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
