"""界面用的预设与常量。

单独成文件是为了让测试能直接引用它们，而不必去解析控件代码。
"""

from __future__ import annotations

from ..portfolio.cost import CostModel

__all__ = [
    "COST_PRESETS",
    "DEFAULT_BENCHMARK",
    "DEFAULT_END",
    "DEFAULT_START",
    "REAL_CODE_PRESETS",
    "FILL_MODES",
    "MODE_BROWSE",
    "MODE_SINGLE",
    "MODE_SWEEP",
    "MODES",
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
