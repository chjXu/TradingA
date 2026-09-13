"""界面配置 → 引擎调用 → 结果。**这个模块不 import streamlit。**

这是整个 UI 层里唯一有真实逻辑的地方，也是唯一值得单测的地方。Streamlit
应用本身极难测试，但把"界面配置翻译成引擎调用"抽出来之后，它就是一组
普通函数，可以在 pytest 里跑几百次。`tests/test_ui_runner.py` 里那十几条
最有牙的断言全部落在这里，**不依赖 streamlit**——所以即使哪天 UI 依赖装不上，
核心保证仍然成立。

## 三件容易做错的事

1. **基准必须被造出来。** 合成数据源只生成你传给它的 `codes`，所以基准
   必须 append 进数据源。忘了的话 `DataPortal` 会吞掉 `NoDataError`、
   `_attach_benchmark` 打一行看不见的日志，然后返回一个**不带基准**的结果——
   界面上一字不报，阿尔法与贝塔静默变成 NaN。

2. **基准必须 append 到 codes 的末尾。** `SyntheticSource._generate` 用
   `enumerate` 的序号决定每只标的的随机种子（`seed + 1000*(offset+1)`）。
   插到前面或中间会让所有已有标的的行情整体漂移——症状是"只改了基准，
   策略净值全变了"。

3. **错误要分阶段。** `ConfigError` / `ValueError` 来自四个不同的地方，
   用户需要的是"哪一步错了、该怎么改"，而不是一段 traceback。
"""

from __future__ import annotations

import json
import traceback
from dataclasses import dataclass, field
from typing import Any, Mapping

from ..analytics.summary import Check, sanity_checks, with_metrics
from ..backtest.engine import BacktestEngine
from ..backtest.recorder import BacktestResult
from ..data.base import DataSource
from ..data.cache import DiskBarCache
from ..data.calendar import latest_closed_session
from ..data.sources.web_source import HttpQuoteSource, is_quote_code
from ..data.synthetic import SyntheticSource
from ..exceptions import (
    ConfigError,
    DataError,
    DateFormatError,
    NoDataError,
    QuantError,
)
from ..strategy.registry import build
from ..utils import normalize_date
from .presets import (
    COST_PRESETS,
    DEFAULT_BENCHMARK,
    DEFAULT_END,
    DEFAULT_START,
    FILL_MODES,
    REAL_DEFAULT_BENCHMARK,
    SOURCE_PAD,
    SOURCE_REAL,
    SOURCE_SYNTHETIC,
    SYNTHETIC_FLAG_DEFAULTS,
    cost_model_for,
)

__all__ = [
    "CACHE_SCHEMA_VERSION",
    "RunFailure",
    "RunOutcome",
    "RunSpec",
    "build_source",
    "run",
    "spec_cache_key",
]

#: 缓存键的 schema 版本。`RunSpec` 的字段或翻译规则一改就 +1，
#: 让旧缓存自然失效，而不是让不同配置撞上同一个键。
#:
#: 2：加了 `RunSpec.source`（合成 / 真实）。
CACHE_SCHEMA_VERSION = 2

#: 日期一律用 `'YYYY-MM-DD'` 字符串存：可 JSON、可比较、不带时区，
#: 也不会在 pickle 往返之后变成一个 datetime 对象。
_DATE_FORMAT = "%Y-%m-%d"


@dataclass(frozen=True)
class RunSpec:
    """一次回测的完整配置。不可变，因此可以安全地当作缓存键的来源。"""

    strategy: str
    codes: tuple[str, ...]
    #: **已经翻译好**的策略参数（`schema.to_spec` 的输出），不是界面的原始值。
    #: 只存一份翻译规则，`run()` 原样喂给 `registry.build()`。
    params: dict[str, Any] = field(default_factory=dict)

    start: str = DEFAULT_START
    end: str = DEFAULT_END
    initial_cash: float = 1_000_000.0
    benchmark: str | None = DEFAULT_BENCHMARK
    cost_preset: str = "realistic"
    fill: str = "next_open"
    warmup: int = 0
    seed: int = 42
    rf: float = 0.02

    # 合成数据的"现实麻烦"开关
    listing_jitter: bool = True
    with_gaps: bool = True
    with_limits: bool = True
    with_zero_volume: bool = True

    #: 数据源：`SOURCE_SYNTHETIC` / `SOURCE_REAL`。
    #: ★ 它决定**上面那四个开关生不生效**，所以放在它们后面。
    #: （放在字段表末尾还有个实际理由：`RunSpec` 允许按位置传前几个参数，
    #: 插在中间会把已有的位置实参静默换位。）
    source: str = SOURCE_SYNTHETIC

    def __post_init__(self) -> None:
        # list 与 tuple 在 dataclass 的 __eq__ 里不相等。不归一化的话
        # `RunSpec(codes=["A"]) != RunSpec(codes=("A",))`，而
        # `from_payload` 造出来的是 tuple——往返测试会假失败。
        object.__setattr__(self, "codes", tuple(self.codes))

        if self.source not in (SOURCE_SYNTHETIC, SOURCE_REAL):
            raise ConfigError(
                f"未知的数据源 {self.source!r}，"
                f"可选：{SOURCE_SYNTHETIC} / {SOURCE_REAL}"
            )

        forbidden = {"name", "codes"} & set(self.params)
        if forbidden:
            raise ConfigError(
                f"params 里不能出现 {sorted(forbidden)}——"
                "它们是 registry.build() 的框架字段，不是策略参数"
            )

    # -------------------------------------------------------------- 引擎接口

    def to_build_spec(self) -> dict:
        """→ `strategy.registry.build()` 要的那种单一 mapping。"""
        return {"name": self.strategy, "codes": list(self.codes), **self.params}

    # -------------------------------------------------------------- 序列化

    def to_payload(self) -> dict:
        """→ JSON 原生结构。字段顺序与嵌套都是有意的，见 `spec_cache_key`。"""
        return {
            "v": CACHE_SCHEMA_VERSION,
            "strategy": self.strategy,
            "codes": list(self.codes),
            "params": self.params,
            "start": self.start,
            "end": self.end,
            "initial_cash": self.initial_cash,
            "benchmark": self.benchmark,
            "cost_preset": self.cost_preset,
            "fill": self.fill,
            "warmup": self.warmup,
            "seed": self.seed,
            "rf": self.rf,
            "source": self.source,
            "flags": {
                "listing_jitter": self.listing_jitter,
                "with_gaps": self.with_gaps,
                "with_limits": self.with_limits,
                "with_zero_volume": self.with_zero_volume,
            },
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RunSpec":
        data = dict(payload)
        version = data.pop("v", CACHE_SCHEMA_VERSION)
        if version != CACHE_SCHEMA_VERSION:
            raise ConfigError(
                f"缓存的配置版本是 {version}，当前是 {CACHE_SCHEMA_VERSION}，"
                "请重新运行一次回测"
            )
        data.update(data.pop("flags", {}))
        data["codes"] = tuple(data.get("codes", ()))
        return cls(**data)


#: `sort_keys=True` 只排 dict 的键，**绝不排 list 的元素**：
#: `buy_and_hold` 的 weights 是 dict（键序无语义），
#: `diversification` 的 weights 是 list（位置即语义）。
#: 一个"顺手把值也排序"的规范化会把后者的权重静默换位。
_CANONICAL_JSON = dict(
    sort_keys=True,
    ensure_ascii=False,
    separators=(",", ":"),
    # 两个不同的 NaN 会产生相同的键，于是一个本该报错的配置会被缓存成
    # 一次真实回测。让它在这里直接抛，比在引擎里变成 NaN 净值好得多。
    allow_nan=False,
)


def spec_cache_key(spec: RunSpec) -> str:
    """规范化后的字符串键，给 `st.cache_data` 用。

    缓存边界**只吃字符串**：依赖 Streamlit 内部对 dataclass / dict 的哈希
    是实现细节，哪天改了会让缓存静默失效，或者更糟——不同配置命中同一个键。
    """
    return json.dumps(spec.to_payload(), **_CANONICAL_JSON)


# --------------------------------------------------------------------- 结果

@dataclass(frozen=True)
class RunFailure:
    """一次失败的回测。**字段全是字符串**，因为整个对象要能被 pickle。

    `st.cache_data` 会 pickle 返回值与缓存副本。这里若放了 `exc_info` 或
    traceback 对象，单元测试会全绿（不走缓存），而第一次在 Streamlit 里
    点运行就抛 `UnpicklableError`。所以调用栈在构造时就 `format_exc()`
    成字符串存下来。
    """

    stage: str
    title: str
    detail: str
    hint: str
    traceback_text: str = ""

    @property
    def is_framework_bug(self) -> bool:
        return bool(self.traceback_text)

    def __repr__(self) -> str:
        return f"RunFailure({self.stage}: {self.title} | {self.detail})"


@dataclass(frozen=True)
class RunOutcome:
    """一次回测的全部产出——成功或失败，永远不抛异常给界面。"""

    spec: RunSpec
    result: BacktestResult | None = None
    metrics: dict = field(default_factory=dict)
    checks: tuple[Check, ...] = ()
    failure: RunFailure | None = None
    #: 需要告诉用户、但不算错误的事情（例如"基准是现场生成的"）。
    notices: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.failure is None

    def check(self, name: str) -> Check | None:
        return next((c for c in self.checks if c.name == name), None)


# --------------------------------------------------------------------- 主流程

def run(spec: RunSpec) -> RunOutcome:
    """跑一次回测。**不抛异常**——所有可预期的失败都变成 `RunOutcome.failure`。

    用"阶段游标"而不是嵌套 try：唯一的 `try` 里面推进 `stage` 变量，
    异常处理时就知道是哪一步炸的，从而给出对应的中文改法。
    """
    stage = "校验配置"
    try:
        _preflight(spec)

        stage = "构造数据源"
        source, notices = build_source(spec)

        stage = "构造策略"
        strategy = build(spec.to_build_spec())

        stage = "构造引擎"
        engine = BacktestEngine(
            source, strategy,
            initial_cash=spec.initial_cash,
            cost=cost_model_for(spec.cost_preset),
            benchmark=spec.benchmark,
            fill=spec.fill,
            warmup=spec.warmup,
        )

        stage = "运行回测"
        result = engine.run(start=spec.start, end=spec.end)
        # ★ 必须在挂完基准之后算指标——`engine.run` 内部已经把基准挂上了，
        #   反过来的话相对指标会全缺。
        result = with_metrics(result, rf=spec.rf)

        notices.extend(_post_run_notices(spec, result))
        return RunOutcome(
            spec=spec, result=result, metrics=dict(result.metrics),
            checks=tuple(sanity_checks(result)), notices=tuple(notices),
        )

    except (QuantError, ValueError, TypeError) as exc:
        return RunOutcome(spec=spec, failure=_explain(stage, exc))

    except AssertionError as exc:
        # 引擎里有若干内部断言（例如"预留金必须全部释放"）。走到这里说明
        # 是框架自身的 bug，不是用户配置错了——所以要把调用栈完整留下来。
        return RunOutcome(spec=spec, failure=RunFailure(
            stage=stage,
            title="回测内部校验未通过（框架 bug，不是你的配置问题）",
            detail=str(exc) or type(exc).__name__,
            hint="请把下面的调用栈和你的配置一起提 issue。",
            traceback_text=traceback.format_exc(),
        ))

    # 其余异常**故意不接**：KeyError / IndexError / ZeroDivisionError 都是
    # 框架 bug，需要一个完整的调用栈，而不是一句"运行失败"。旧代码
    # `except Exception: print(...) + sleep(30)` 把这类错误变成了静默无输出，
    # 不要重蹈覆辙。app 层会兜底渲染完整栈。


def check_window(start: str, end: str) -> None:
    """起始必须早于结束。抛 `ConfigError`。

    ★ 单独成一个函数是为了**两处共用一条规则**：`_preflight`（回测）与
    `build_browse`（数据浏览）。浏览模式不走 `_preflight`——它不需要策略
    参数。

    ★ 少了这一步**不会崩**，而是给出一句更坏的话。本机实测
    （`start=2025-01-01, end=2022-01-01`）：

    * 有这一步 → 「起始日期 2025-01-01 必须早于结束日期 2022-01-01。」
    * 拿掉之后 → 「起始日期 **2023-11-08** 晚于结束日期 2022-01-01。」
      （`natural_days` 从 `SyntheticSource` 里抛的；2023-11-08 是内部补的
      `SOURCE_PAD`，用户从未输入过这个日期）

    后者通顺、指着一个不存在的输入，比 traceback 更难排查。
    """
    if normalize_date(start) >= normalize_date(end):
        raise ConfigError(f"起始日期 {start} 必须早于结束日期 {end}。")


def _preflight(spec: RunSpec) -> None:
    """能提前说清楚的，就不要等到引擎里再报。"""
    if not spec.codes:
        raise ConfigError("至少要选一个标的。")
    check_window(spec.start, spec.end)
    if len(set(spec.codes)) != len(spec.codes):
        repeated = sorted({c for c in spec.codes if list(spec.codes).count(c) > 1})
        raise ConfigError(f"标的不能重复：{repeated}")

    if spec.benchmark and spec.benchmark in spec.codes:
        # 引擎也会拦（同样的 ConfigError），但在这一层拦能给出一句更具体的
        # 改法——而这是界面最容易让用户撞上的一堵墙。
        raise ConfigError(
            f"基准 {spec.benchmark!r} 不能同时又作为策略交易的标的——"
            "它会混进净值里，让对比失去意义。请换一个基准，或把它从标的里去掉。"
        )

    if spec.initial_cash <= 0:
        raise ConfigError(f"初始资金必须为正（当前 {spec.initial_cash:,.2f}）。")
    if spec.warmup < 0:
        raise ConfigError(f"预热天数不能为负（当前 {spec.warmup}）。")
    if spec.cost_preset not in COST_PRESETS:
        # 清单从 `COST_PRESETS` 取，**不再手写一份**：两处各写各的时，
        # 新加一个预设会让这里把合法配置拦下来，而提示里还理直气壮地
        # 列着旧的选项名。
        raise ConfigError(
            f"未知的成本预设 {spec.cost_preset!r}，"
            f"可选：{'、'.join(COST_PRESETS)}"
        )
    if spec.fill not in FILL_MODES:
        # 引擎自己也会拦（`_FILL_MODES`），但在这一层拦的差别是**阶段**：
        # 用户看到的是"校验配置失败"，而不是"构造引擎失败"——后者听起来
        # 像框架出了问题。
        raise ConfigError(
            f"未知的成交模式 {spec.fill!r}，可选：{'、'.join(FILL_MODES)}"
        )

    if spec.source == SOURCE_REAL:
        _check_real_spec(spec)


def _check_real_spec(spec: RunSpec) -> None:
    """真实模式专属的检查，全部赶在**取数之前**说清楚。

    ★ 这不是锦上添花的校验。真实通道报错的形状是一串前缀规则说明
    （`web_source._secid` 那三段），对用户毫无帮助；而且那要等好几十秒的
    网络往返之后才看得到。代码写错是最常见的错，就在这一层拦住。
    """
    bad = [c for c in spec.codes if not is_quote_code(c)]
    if bad:
        raise ConfigError(
            f"真实行情只认 6 位数字代码，这几个不行：{bad}。"
            "不知道代码就用侧栏的「按名字搜索」——中文名 / 拼音 / 代码都能搜"
            "（'沪深300ETF' / 'hs300'），点一个候选就会填进来；指数会自动带"
            "前缀（如 'sh000300'），手填的话前缀得自己写。"
        )

    if spec.benchmark and not is_quote_code(spec.benchmark):
        raise ConfigError(
            f"真实行情下基准也必须是一个代码，当前是 {spec.benchmark!r}。"
            f"如果指的是中证500ETF，请填 '{REAL_DEFAULT_BENCHMARK}'。"
        )

    stray = sorted(
        k for k, default in SYNTHETIC_FLAG_DEFAULTS.items()
        if getattr(spec, k) != default
    )
    if stray:
        # ★ 静默忽略比报错更糟：用户会以为自己关掉了停牌/涨跌停，
        #   而真实数据里这些现象照样存在。界面上切到真实模式时这几个
        #   开关会被**强制复位**，所以走到这里说明有人是直接构造的 spec。
        raise ConfigError(
            f"数据源是真实行情，但这几个合成开关被改过：{stray}。"
            "它们在真实数据下不生效，所以这里直接拦下来而不是装作没看见。"
        )


def build_source(spec: RunSpec) -> tuple[DataSource, list[str]]:
    """按 `spec.source` 造数据源。★ 这是全仓库**唯一**构造数据源的地方。

    合成（默认）——`SyntheticSource`，**基准也由它生成**。
    真实 —— `HttpQuoteSource` 外面套一层 `DiskBarCache`。
    """
    if spec.source == SOURCE_REAL:
        return _build_real_source(spec)
    return _build_synthetic_source(spec)


def real_cache() -> DiskBarCache:
    """真实行情的缓存对象。**构造它不会取数**，只是把通道拼好。

    界面用它显示缓存状态 / 清空缓存（`describe()` / `clear()` 都只读盘）。
    ★ 通道选择只此一处：`_build_real_source` 也走它，所以"界面上看到的缓存"
    和"回测真正用的缓存"不可能指向两个目录。
    """
    return DiskBarCache(HttpQuoteSource())


def _build_real_source(spec: RunSpec) -> tuple[DataSource, list[str]]:
    """真实行情：腾讯为主、新浪兜底（见 `data/sources/web_source.py`），落盘缓存。

    ★ 这里**不追加基准**。合成源需要提前声明全部标的（它要生成），而真实源
    是**按需取数**的——引擎来问哪只就取哪只，基准自己会被问到。追加进 codes
    反而会让 `sessions()` 的并集多算出基准的交易日。

    复权口径固定**前复权**（`fqt=1`）：回测要的是复权价，不复权价在除权日的
    跳空会被策略当成真实跌幅。`HttpQuoteSource` 在 `fqt=1` 时**不会**退到新浪
    的不复权通道（新浪 `supports()` 只认 `fqt==0`），所以不存在"两次运行口径
    不同"的隐患。
    """
    target = latest_closed_session()
    src = real_cache()
    return src, [
        f"真实行情（前复权）· 截止 {target.date():%Y-%m-%d}"
        "（最近一个**已收盘**的交易日——当天盘中那根没走完的 K 线不算）。",
        f"行情落盘缓存在 `{src.root}`，同一个自然日内不会重复联网。"
        "前复权价在每次除权时会**追溯改写**，所以缓存只当天有效，跨天自动重取。",
    ]


def _build_synthetic_source(spec: RunSpec) -> tuple[SyntheticSource, list[str]]:
    """合成数据源。**基准也由它生成。**

    ★ 见模块顶部第 1、2 条：不把基准加进来，它会静默消失；加的时候必须
    在**末尾**，否则所有已有标的的行情都会漂移。

    ★ 这个函数是**唯一**构造回测数据源的地方，`SOURCE_PAD` 也留在这里。
    数据浏览页（`browse.py`）走同一条路是刻意的，而且它收的是**同一个
    `RunSpec`**：每个 code 的种子是 `seed + 1000*(它在 codes 里的下标+1)`，
    而生成结果**还依赖请求的区间长度**——漏掉基准的追加位置或那 420 天补量，
    浏览页画出来的就**不是**回测看到的那份行情，而两边看上去都完全正常。

    （收 `RunSpec` 而不是散开的十几个开关，是为了让"多了一个合成开关、
    浏览页忘了跟上"这件事**不可能发生**：新开关在 `RunSpec` 上加字段、
    在这里加一行，浏览页自己就跟着变了。散开的参数表会各自漂。）
    """
    codes = list(spec.codes)
    notices: list[str] = []

    appended = bool(spec.benchmark) and spec.benchmark not in codes
    if appended:
        codes.append(spec.benchmark)   # ← 末尾。见模块文档第 2 条。

    source = SyntheticSource(
        codes,
        start=normalize_date(spec.start) - SOURCE_PAD,
        end=spec.end,
        seed=spec.seed,
        listing_jitter=spec.listing_jitter,
        with_gaps=spec.with_gaps,
        with_limits=spec.with_limits,
        with_zero_volume=spec.with_zero_volume,
    )

    if appended:
        notices.append(
            f"基准 {spec.benchmark!r} 由合成数据现场生成。它与其他标的用同一个"
            "随机源但**独立的种子**，所以与策略标的不相关——这正是基准该有的样子。"
        )
    return source, notices


def _post_run_notices(spec: RunSpec, result: BacktestResult) -> list[str]:
    """跑完之后才看得出来的、必须告诉用户的事。"""
    notices: list[str] = []

    if spec.benchmark and result.benchmark is None:
        # ★ 这条是"基准静默消失"的最后一道防线。正常情况下不该出现；
        #   一旦出现，宁可说出来也不要让阿尔法贝塔悄悄变成 NaN。
        notices.append(
            f"基准 {spec.benchmark!r} 在整个回测区间内没有任何数据，"
            "因此没有参与绩效对比。"
        )
        return notices

    if result.benchmark is not None and len(result.benchmark):
        first = result.benchmark.first_valid_index()
        if first is not None and first != result.benchmark.index[0]:
            notices.append(
                f"基准从 {first:{_DATE_FORMAT}} 才有数据，"
                "此前的区间不参与阿尔法/贝塔对比。"
            )

    skipped = [c for c in spec.codes if c not in result.weights.columns]
    if skipped:
        notices.append(f"这些标的在回测区间内没有行情，未参与：{skipped}")

    return notices


# --------------------------------------------------------------------- 错误

_HINTS: dict[str, str] = {
    "校验配置": "改一下左侧的配置再运行。",
    "构造数据源": (
        "合成数据造不出这个区间的行情。把回测区间挪到 2020 年之后，"
        "或者把它拉长一些。"
    ),
    "构造策略": "策略参数不合法，按上面的提示改一下。",
    "构造引擎": "引擎拒绝了这组配置，最常见的原因是基准与策略标的重复。",
    "运行回测": (
        "回测跑到一半失败。通常是区间太短，或某个标的在该区间内长期没有行情"
        "（合成数据会让部分标的晚上市）。把区间拉长试试。"
    ),
}


def _explain(stage: str, exc: BaseException) -> RunFailure:
    detail = str(exc) or type(exc).__name__
    hint = _HINTS.get(stage, "请检查左侧配置。")

    if isinstance(exc, DateFormatError):
        hint = "日期无法解析，请用日期选择器重新选。"
    elif isinstance(exc, NoDataError):
        hint = (
            "某个标的在回测区间内没有任何行情（合成数据会让部分标的晚上市）。"
            "把区间往后挪，或者去掉这只标的。"
        )
    elif isinstance(exc, DataError):
        hint = "数据源取数失败。把回测区间改到 2020 年之后试试。"
    elif "的参数不对" in detail:
        # `registry.build()` 把构造函数的 TypeError 包成了 ConfigError。
        # 走到这里说明 schema 给这个策略传了它不接受的参数——是框架 bug，
        # 不是用户填错了。
        hint = (
            "界面给这个策略传了它不接受的参数，属于 schema 配置错误（框架 bug）。"
            "请提 issue 并附上上面的原始信息。"
        )

    return RunFailure(stage=stage, title=f"{stage}失败", detail=detail, hint=hint)
