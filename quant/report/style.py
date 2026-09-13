"""绘图样式。**中文字体是硬需求**，不是可选的美化。

轴标签、标题、图例、自检清单全是中文。字体没配好会得到一图方框，而
matplotlib 只在 stderr 上打一行 `Glyph 27818 missing from font(s) ...`，
**图上不会有任何报错**——所以这个问题能一路活到别人截图给你看才发现。

旧代码就是这么坏的：`lib/core/momentum_strategy.py` 第 7、8 行连续两次设置
`font.sans-serif`，第一行（Noto）被第二行（SimHei）立刻覆盖，且从未设
`axes.unicode_minus`。于是负号全变成方框——**而那两张图全靠负号表达回撤**。
"""

from __future__ import annotations

import warnings

from matplotlib import font_manager, rcParams
from matplotlib.ft2font import FT2Font

__all__ = [
    "CJK_CANDIDATES",
    "LATIN_FALLBACK",
    "REQUIRED_GLYPHS",
    "apply_style",
    "font_file",
    "is_applied",
    "missing_glyphs",
    "resolve_cjk_font",
]

#: 候选中文字体，按优先级排列。装任意一个就够——跨机器（Windows / macOS /
#: Linux）靠这个列表退化，而不是靠"我这台恰好装了什么"。
CJK_CANDIDATES: tuple[str, ...] = (
    "Microsoft YaHei",      # Windows，实测有 U+2212
    "SimHei",               # Windows 老牌中文字体，实测**没有** U+2212
    "SimSun",               # Windows 宋体，同样没有 U+2212
    "Noto Sans SC",         # Linux / Windows 实测有
    "Source Han Sans SC",   # 思源黑体，Linux 常见名
    "WenQuanYi Zen Hei",    # Linux 文泉驿
    "PingFang SC",          # macOS
    "Heiti SC",             # macOS
)

#: 兜底字体：matplotlib 自带，保证拉丁字母、数字与 U+2212 一定有字形。
LATIN_FALLBACK = "DejaVu Sans"

#: 图表与表格里真正会出现的非 ASCII 字符。
#: 字体缺其中任何一个字形，matplotlib 就会开始打缺字告警。测试拿它当靶子。
REQUIRED_GLYPHS = (
    "沪深300ETF动量轮动净值回撤权重基准年化夏普最大成交额成本交易日"
    "收益率资产配置现金索提诺卡玛信息比率拒单未平仓批次拖累单位"
    "恒等式非平坦透支仓位区间累计单边账户自动留作差额无正持"
    # 数据浏览（K 线）页的词汇：标记图例、轴标签、空窗口那句说明。
    # ★ `·`（U+00B7）也在这里，别以为它不算——它同样是非 ASCII，字体缺了
    #   照样是个方框，而它长得最不像"中文字"，核对时最容易被跳过。
    "停牌开盘贴板一字·可成交零价格行情"
    "这个区间内没有任何整段或标的尚未上市（），。"
    # ★ 箭头 `→` 与全角空格在**净值图标题**里（`figures.equity_figure`）已经
    #   用了很久，K 线标题也用，却一直没进这个清单——字体缺了它们照样是方框，
    #   而"标题里的箭头坏了"比轴标签坏掉更不容易被注意到。
    #   这两个字符特别容易被看漏：全角空格肉眼不可见，箭头容易被误当成
    #   ASCII 的 `->`。下面这行末尾的注释点出它们各自是什么。
    "→　"      # ← 依次是「箭头」「全角空格」，各一个
)

_applied = False
_chosen: str | None = None


def is_applied() -> bool:
    """样式是否已经配过。供 `figures._ensure_style()` 做幂等判断。"""
    return _applied


def resolve_cjk_font(candidates: tuple[str, ...] = CJK_CANDIDATES) -> str | None:
    """返回第一个**真正装了**的候选字体名；一个都没有则返回 None。

    ★ 判断"字体装没装"必须查 `fontManager.ttflist` 的名字集合，**不要**用
    `findfont(FontProperties(family="sans-serif"))`——后者在这台机器上会抛
    `ValueError: ParseException: Expected end of text, found '-'`，因为
    fontconfig 把字体名里那个 `-` 当成了分隔符。这是个会卡人半小时的坑。
    """
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return next((name for name in candidates if name in installed), None)


def font_file(name: str) -> str | None:
    """字体名 → 字体文件路径；找不到返回 None。"""
    try:
        return font_manager.findfont(
            font_manager.FontProperties(family=name), fallback_to_default=False
        )
    except Exception:  # noqa: BLE001 —— findfont 的失败方式不止一种，全当"找不到"
        return None


def missing_glyphs(font_path: str, text: str) -> list[str]:
    """字体文件缺 `text` 里哪些字形。

    ★ 这是**不需要渲染图像**就能判定"会不会出方框"的办法，也是本模块测试
    的核心工具。比截图比对稳定得多（改一次配色就全红），也比"断言 rcParams
    等于某个字符串"有牙得多（后者在字体没装时照样通过）。
    """
    charmap = FT2Font(font_path).get_charmap()
    return sorted({ch for ch in text if ord(ch) > 127 and ord(ch) not in charmap})


def apply_style(
    *,
    candidates: tuple[str, ...] = CJK_CANDIDATES,
    warn: bool = True,
) -> str | None:
    """配好中文字体链与负号。幂等。返回选中的字体名（None = 没找到中文字体）。

    三个设置缺一不可：

    1. `font.family = "sans-serif"` —— 不设这个，下面那行根本不生效。
    2. `font.sans-serif = [中文字体, DejaVu Sans]` —— 中文字体**必须在前**；
       matplotlib 取列表里第一个装了的，DejaVu Sans 放最后给拉丁字符与
       U+2212 兜底（matplotlib >= 3.6 支持列表内逐字形回退）。
    3. `axes.unicode_minus = False` —— **这一条是有牙的，不是仪式**。
       实测 `SimHei` 与 `SimSun` 的 charmap 里没有 U+2212，配上它们之后
       所有负数刻度变方框。关掉它，matplotlib 改用 ASCII 连字符画负号，
       两者都有字形。

    ★ 刻意**不**在 `quant/report/__init__.py` 里调用。库在 import 时静默改
    全局 `rcParams` 是越界行为，会影响到同一个进程里的其他消费者（包括
    doctest）。改由 `figures._ensure_style()` 在每个画图入口调一次。
    """
    global _applied, _chosen

    chosen = resolve_cjk_font(candidates)
    rcParams["font.family"] = "sans-serif"
    rcParams["font.sans-serif"] = [*([chosen] if chosen else []), LATIN_FALLBACK]
    rcParams["axes.unicode_minus"] = False
    rcParams["figure.autolayout"] = True
    rcParams["savefig.dpi"] = 120
    rcParams["axes.grid"] = True
    rcParams["grid.alpha"] = 0.3

    _applied = True
    _chosen = chosen

    if chosen is None and warn:
        # 用 RuntimeWarning 而不是 FutureWarning：pyproject 里的
        # `filterwarnings = ["error::FutureWarning:quant.*"]` 只升级
        # FutureWarning，将来若有人把它扩成 `error::`，一台没装中文字体的
        # 机器会让整个测试套炸掉。留一条退路，并且允许调用方关掉。
        warnings.warn(
            "没有找到任何中文字体，图表里的中文会显示成方框。"
            f"请安装以下任意一个：{', '.join(candidates[:3])}",
            RuntimeWarning,
            stacklevel=2,
        )
    return chosen


def chosen_font() -> str | None:
    """上一次 `apply_style()` 选中的字体名。"""
    return _chosen
