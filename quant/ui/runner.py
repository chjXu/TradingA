"""研究配置与执行。单次回测、参数网格和滚动验证共享行情准备与错误处理。"""

from __future__ import annotations

import json
import math
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from ..analytics.summary import Check, sanity_checks, with_metrics
from ..backtest.engine import BacktestEngine
from ..backtest.recorder import BacktestResult
from ..backtest.risk import RiskLimits
from ..backtest.validation import Validation, WalkForward, walk_forward
from ..data.base import DataSource
from ..data.cache import DEFAULT_CACHE_ROOT, DiskBarCache
from ..data.snapshot import Sample, prepare_sample
from ..data.premium import validate_premium, with_premium
from ..data.vix import validate_vix, with_vix
from ..data import treasury
from ..data.sources.csv_source import CsvSource
from ..data.calendar import latest_closed_session
from ..data.sources import FallbackSource, HttpQuoteSource, QstockSource
from ..data.sources.web_source import is_quote_code
from ..exceptions import (
    ConfigError,
    DataError,
    DateFormatError,
    NoDataError,
    QuantError,
)
from ..strategy.registry import build
from ..strategy import vix_sp500
from ..utils import normalize_date
from .presets import (
    COST_PRESETS,
    DEFAULT_BENCHMARK,
    DEFAULT_END,
    DEFAULT_START,
    FILL_MODES,
    MOMENTUM_PROFILES,
    VALIDATION_STRATEGIES,
    cost_model_for,
)

__all__ = [
    "CACHE_SCHEMA_VERSION",
    "RunFailure",
    "RunOutcome",
    "RunSpec",
    "build_source",
    "real_cache",
    "prepare",
    "run",
    "spec_cache_key",
]

#: 缓存键的 schema 版本。`RunSpec` 的字段或翻译规则一改就 +1，
#: 让旧缓存自然失效，而不是让不同配置撞上同一个键。
#:
#: 2：加了 `RunSpec.source`（合成 / 真实）。
#: 3：界面只剩真实行情——删掉 `source` 与四个合成开关。旧载荷会被
#:    `from_payload` 拒掉（不是"少几个键就用默认值"，那会让一份按合成数据
#:    跑出来的缓存被当成真实行情的结果）。
CACHE_SCHEMA_VERSION = 3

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
    #: ★ `seed` 留在 `RunSpec` 里，但**界面不再暴露它**、扫描轴里也没有它。
    #: 真实行情与它无关；留着是因为 `SyntheticSource` 仍然要在测试与
    #: docstring 例子里被配置，而那个类收的就是这个字段。
    #:
    #: （它还在 `rf` **前面**——所以不能顺手删：`RunSpec` 允许按位置传前几个
    #: 参数，删掉中间的字段会把 `rf` 之后的位置实参**静默换位**。）
    seed: int = 42
    rf: float = 0.02
    risk: RiskLimits = field(default_factory=RiskLimits)
    common_start: bool = False
    offline: bool = False

    def __post_init__(self) -> None:
        # list 与 tuple 在 dataclass 的 __eq__ 里不相等。不归一化的话
        # `RunSpec(codes=["A"]) != RunSpec(codes=("A",))`，而
        # `from_payload` 造出来的是 tuple——往返测试会假失败。
        object.__setattr__(self, "codes", tuple(self.codes))
        if self.strategy in vix_sp500.VIX_PROFILES:
            profile = vix_sp500.VIX_PROFILES[self.strategy]
            object.__setattr__(self, "params", profile.thresholds(self.params))
        if self.strategy in MOMENTUM_PROFILES:
            profile = MOMENTUM_PROFILES[self.strategy]
            profile.check_params(self.params)
            object.__setattr__(self, "params", {**profile.risk_params(), **self.params})
        # 旧的动态仓位记录在弱市完全空仓，补齐默认值后可直接恢复原图。
        if self.strategy == "managed_momentum" and "weak_cap_pct" not in self.params:
            object.__setattr__(self, "params", {**self.params, "weak_cap_pct": 0})

        forbidden = {"name", "codes"} & set(self.params)
        if forbidden:
            raise ConfigError(
                f"params 里不能出现 {sorted(forbidden)}——"
                "它们是 registry.build() 的框架字段，不是策略参数"
            )

    # -------------------------------------------------------------- 引擎接口

    @property
    def trading_codes(self) -> tuple[str, ...]:
        """配置仍只选择一个主标的，国债模式的实际行情和订单包含两只。"""
        if self.strategy == "vix_extreme" and self.params.get("idle_bond"):
            return (*self.codes, treasury.CODE)
        return self.codes

    def to_build_spec(self) -> dict:
        """→ `strategy.registry.build()` 要的那种单一 mapping。"""
        return {"name": self.strategy, "codes": list(self.codes), **self.params}

    # -------------------------------------------------------------- 序列化

    def to_payload(self) -> dict:
        """→ JSON 原生结构。字段顺序与嵌套都是有意的，见 `spec_cache_key`。"""
        return {
            "v": CACHE_SCHEMA_VERSION,
            "strategy": self.strategy,
            **({"entry_on_start": True} if self.strategy == "vix_extreme" else {}),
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
            "risk": asdict(self.risk),
            "common_start": self.common_start,
            "offline": self.offline,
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
        # 旧极端恐慌型档案从空仓等待 36，按等价的自定义阈值策略复现。
        if data.get("strategy") == "vix_extreme" and not data.pop("entry_on_start", False):
            data["strategy"] = vix_sp500.THRESHOLD_KEY
            data["params"] = vix_sp500.ExtremePanicVix.thresholds(data.get("params"))
        data["codes"] = tuple(data.get("codes", ()))
        data["risk"] = RiskLimits(**data.get("risk", {}))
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
    plan: WalkForward | None = None
    validation: Validation | None = None
    sample: Sample | None = field(default=None, compare=False, repr=False)

    @property
    def ok(self) -> bool:
        return self.failure is None

    def check(self, name: str) -> Check | None:
        return next((c for c in self.checks if c.name == name), None)


# --------------------------------------------------------------------- 主流程

def prepare(spec: RunSpec, *, extra_bars: int = 0) -> Sample:
    _preflight(spec)
    source, notes = build_source(spec)
    sample = prepare_sample(
        source, spec.codes, spec.benchmark, spec.start, spec.end,
        warmup=max(spec.warmup, extra_bars), common_start=spec.common_start,
    )
    channel = channel_note(source)
    if channel:
        notes.append(channel)
    if spec.params.get("premium_filter"):
        sample = with_premium(sample, spec.codes, spec.benchmark, DEFAULT_CACHE_ROOT.parent / "premium")
    if spec.strategy in vix_sp500.VIX_STRATEGIES:
        sample = with_vix(sample, spec.codes[0], spec.benchmark,
                          DEFAULT_CACHE_ROOT.parent / "VIX_History.csv",
                          close_only=spec.strategy in vix_sp500.VIX_THRESHOLD_STRATEGIES)
        if spec.params.get("idle_bond"):
            codes = [*spec.codes, *([spec.benchmark] if spec.benchmark else [])]
            sample = treasury.with_treasury(sample, codes, DEFAULT_CACHE_ROOT, common_start=spec.common_start)
    return Sample(sample.source, sample.sessions, (*sample.notes, *notes))


def run(spec: RunSpec, *, sample: Sample | None = None,
        plan: WalkForward | None = None, progress=None) -> RunOutcome:
    """跑一次回测。**不抛异常**——所有可预期的失败都变成 `RunOutcome.failure`。

    用"阶段游标"而不是嵌套 try：唯一的 `try` 里面推进 `stage` 变量，
    异常处理时就知道是哪一步炸的，从而给出对应的中文改法。
    """
    stage = "校验配置"
    try:
        _preflight(spec)
        if plan and (spec.strategy not in VALIDATION_STRATEGIES or spec.fill != "next_open"):
            raise ConfigError("滚动验证只支持动量策略和次日开盘成交。")

        stage = "构造策略"
        strategy = build(spec.to_build_spec())

        stage = "运行回测"
        sample = sample or prepare(spec)
        notices = list(sample.notes)
        if spec.params.get("premium_filter"):
            if not plan:
                validate_premium(sample, spec.codes, sample.sessions[0])
            notices.append("溢价取同日不复权收盘价与单位净值之比减一，延后至少 3 个交易日使用。"
                           "使用历史净值估算，非盘中 IOPV。")
        if spec.strategy in vix_sp500.VIX_STRATEGIES:
            bars = sample.source.get_bars(spec.codes[0], sample.sessions[0], sample.sessions[-1])
            validate_vix(bars, close_only=spec.strategy in vix_sp500.VIX_THRESHOLD_STRATEGIES)
            last = str(int(bars.vix_date.iloc[-1]))
            notices.append(f"VIX 使用本地 Cboe 日线，本期最后可见的美东收盘日为 "
                           f"{last[:4]}-{last[4:6]}-{last[6:]}。VIX 信号在境内收盘确定，下一交易日开盘撮合。")
            if strategy.opening_orders:
                notices.append("极端恐慌型在首个可交易日开盘尝试满仓建仓，首次买入不受 VIX 上阈值限制。")
            if spec.strategy in vix_sp500.VIX_THRESHOLD_STRATEGIES:
                entry = "再入场" if strategy.opening_orders else "建仓"
                exit_action = "清仓"
                if spec.params.get("keep_half"):
                    entry, exit_action = "恢复满仓", "减至半仓"
                if spec.params.get("idle_bond"):
                    treasury.validate_treasury(sample)
                    entry, exit_action = "卖出国债并买回主标的", "清仓并转入十年国债 ETF"
                    notices.append("十年国债 ETF 按本地不复权日线成交。按除息日前收盘持仓确权，"
                                   "除息日计入应收红利，场内发放日转为现金。")
                notices.append(f"VIX 收盘 ≥ {strategy.params['buy_threshold']} {entry}，"
                               f"≤ {strategy.params['sell_threshold']} {exit_action}。区间内保持原持仓。")
            elif not strategy.params["vix_budget_pct"] and not strategy.params["peak_guard"]:
                notices.append("本次为仅均线对照，VIX 不参与仓位决策。")
        execution = dict(initial_cash=spec.initial_cash, cost=cost_model_for(spec.cost_preset),
                         benchmark=spec.benchmark, risk=spec.risk)
        validation = None
        if plan:
            managed = spec.strategy != "momentum"
            validation = walk_forward(
                sample, spec.codes, plan, cycle=strategy.params["cycle"],
                hold_cash_when_negative=spec.params.get("hold_cash_when_negative", True),
                target_vol_pct=strategy.params["target_vol_pct"] if managed else None,
                weak_cap_pct=strategy.params.get("weak_cap_pct", 0),
                premium_filter=strategy.params.get("premium_filter", False),
                market_filter=strategy.params.get("market_filter", True), warmup=spec.warmup,
                rf=spec.rf, progress=progress, **execution,
            )
            result = validation.result
        else:
            stage = "构造引擎"
            engine = BacktestEngine(sample.source, strategy, risk_free_rate=spec.rf,
                                    fill=spec.fill, warmup=spec.warmup, **execution)
            stage = "运行回测"
            result = engine.run(start=sample.sessions[0], end=sample.sessions[-1])
        # ★ 必须在挂完基准之后算指标——`engine.run` 内部已经把基准挂上了，
        #   反过来的话相对指标会全缺。
        result = with_metrics(result, rf=spec.rf)

        notices.extend(_post_run_notices(spec, result))
        return RunOutcome(
            spec=spec, result=result, metrics=dict(result.metrics),
            checks=tuple(sanity_checks(result)), notices=tuple(notices),
            plan=plan, validation=validation, sample=sample,
        )

    except (QuantError, ValueError, TypeError, OSError) as exc:
        return RunOutcome(spec=spec, plan=plan, failure=_explain(stage, exc))

    except AssertionError as exc:
        # 引擎里有若干内部断言（例如"预留金必须全部释放"）。走到这里说明
        # 是框架自身的 bug，不是用户配置错了——所以要把调用栈完整留下来。
        return RunOutcome(spec=spec, plan=plan, failure=RunFailure(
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

    ★ 少了这一步**不会崩**，而是给出一句**看着差不多、但把人引向别处**的话。
    本机实测 `start=2025-01-01, end=2022-01-01`：

    * 有这一步 → 阶段「校验配置」，说明「起始日期 2025-01-01 **必须早于**
      结束日期 2022-01-01。」
    * 拿掉之后 → 阶段「**运行回测**」，说明「起始日期 2025-01-01 **晚于**
      结束日期 2022-01-01。」，并附一句「取数失败。检查一下网络……」

    后半句是关键：它句通顺、数字也对，但把用户推去查网络——而真正填错的
    是他左边那两个日期框。一个指错方向的提示比 traceback 更难查。
    """
    if normalize_date(start) >= normalize_date(end):
        raise ConfigError(f"起始日期 {start} 必须早于结束日期 {end}。")


def _preflight(spec: RunSpec) -> None:
    """能提前说清楚的，就不要等到引擎里再报。"""
    if not spec.codes:
        raise ConfigError("至少要选一个标的。")
    check_window(spec.start, spec.end)
    if spec.params.get("premium_filter"):
        if spec.strategy not in (*MOMENTUM_PROFILES, "managed_momentum") or spec.fill != "next_open":
            raise ConfigError("溢价分位过滤仅支持动态仓位动量策略和次日开盘成交。")
        if any(not code.isascii() or not code.isdigit() or len(code) != 6 for code in spec.codes):
            raise ConfigError("溢价分位过滤需要六位 ETF 行情代码。")
    if spec.strategy in vix_sp500.VIX_STRATEGIES:
        if len(spec.codes) != 1:
            raise ConfigError("VIX 策略每次需选择一个标的。")
        if spec.params.get("idle_bond") and treasury.CODE in spec.codes:
            raise ConfigError("主标的与空仓期的十年国债 ETF 不能相同。")
        if spec.strategy == vix_sp500.KEY and spec.codes != (vix_sp500.CODE,):
            raise ConfigError("标普 500 策略仅使用标普500ETF华夏。")
        if spec.fill != "next_open":
            raise ConfigError("VIX 策略只支持次日开盘成交。")
    if len(set(spec.codes)) != len(spec.codes):
        repeated = sorted({c for c in spec.codes if list(spec.codes).count(c) > 1})
        raise ConfigError(f"标的不能重复：{repeated}")

    if spec.benchmark and spec.benchmark in spec.trading_codes:
        # 引擎也会拦（同样的 ConfigError），但在这一层拦能给出一句更具体的
        # 改法——而这是界面最容易让用户撞上的一堵墙。
        raise ConfigError(
            f"基准 {spec.benchmark!r} 不能同时又作为策略交易的标的——"
            "它会混进净值里，让对比失去意义。请换一个基准，或把它从标的里去掉。"
        )

    if not math.isfinite(spec.rf):
        raise ConfigError("无风险利率必须是有限数。")
    if not math.isfinite(spec.initial_cash) or spec.initial_cash <= 0:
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

    _check_codes(spec)


def _check_codes(spec: RunSpec) -> None:
    """代码形态的检查，全部赶在**取数之前**说清楚。

    ★ 这不是锦上添花的校验。真实通道报错的形状是一串前缀规则说明
    （`web_source._secid` 那三段），对用户毫无帮助；而且那要等好几十秒的
    网络往返之后才看得到。代码写错是最常见的错，就在这一层拦住。
    """
    bad = [c for c in spec.codes if not is_quote_code(c)]
    if bad:
        raise ConfigError(f"标的 {bad[0]!r} 无法匹配行情通道，请更新当前类别的名单后重新选择。")

    if spec.benchmark and not is_quote_code(spec.benchmark):
        raise ConfigError(
            f"基准也必须是一个代码，当前是 {spec.benchmark!r}。"
            f"如果指的是中证500ETF，请填 '{DEFAULT_BENCHMARK}'。"
        )


def build_source(spec: RunSpec) -> tuple[DataSource, list[str]]:
    """造数据源：qstock 批量优先，腾讯 / 新浪回退，再落盘缓存。
    ★ 这是全仓库**唯一**构造数据源的地方。

    ★ 这里**不追加基准**。真实源是**按需取数**的——引擎来问哪只就取哪只，
    基准自己会被问到。追加进 codes 反而会让 `sessions()` 的并集多算出基准的
    交易日。

    复权口径固定**前复权**（`fqt=1`）：回测要的是复权价，不复权价在除权日的
    跳空会被策略当成真实跌幅。`HttpQuoteSource` 在 `fqt=1` 时**不会**退到新浪
    的不复权通道（新浪 `supports()` 只认 `fqt==0`），所以不存在"两次运行口径
    不同"的隐患。
    """
    if spec.offline:
        return CsvSource(DEFAULT_CACHE_ROOT / "d_fqt1"), [
            "使用本地前复权日线快照，实际覆盖以运行凭证为准。"
        ]
    target = latest_closed_session()
    src = real_cache()
    return src, [
        f"真实行情（前复权）· 截止 {target.date():%Y-%m-%d}"
        "（最近一个**已收盘**的交易日——当天盘中那根没走完的 K 线不算）。",
        f"行情落盘缓存在 `{src.root}`，同一个自然日内不会重复联网。"
        "前复权价在每次除权时会**追溯改写**，所以缓存只当天有效，跨天自动重取。",
    ]


def real_cache() -> DiskBarCache:
    """行情缓存对象。**构造它不会取数**，只是把通道拼好。

    界面用它显示缓存状态 / 清空缓存（`describe()` / `clear()` 都只读盘）。
    ★ 通道选择只此一处：`build_source` 也走它，所以"界面上看到的缓存"
    和"回测真正用的缓存"不可能指向两个目录。

    ★ 它同时是**离线测试唯一的注入点**：`build_source` 走这里拿缓存对象，
    所以 monkeypatch 掉这个函数，整条 UI 路径（单次回测 / 扫描 / 浏览）就
    完全不联网了——不需要为测试在 `build_source` 里开任何后门。
    """
    return DiskBarCache(_channels())


def _channels() -> FallbackSource:
    """行情通道，**按优先级**：qstock 优先，不可用就自动退到腾讯 / 新浪。

    ★ 顺序是有意的。qstock 是这里唯一一个"自带接口定义与列名映射"的通道，
    数据口径最省心；但它在本机**不可用**——`import qstock` 自己就联网
    （`qstock/s/stock/ths_em_pool.py:15` 模块级调 `latest_trade_date()`），
    而东财行情域名 0.1 秒被 RST（`qstock_source.py` 顶部有完整实测）。
    所以本机实际跑的仍是腾讯，这不是配置错了，是回退生效了。

    ★ 构造**不取数**，也不 import qstock：`QstockSource` 是第一次 `get_bars`
    才 import 的（`qstock_source.py:74`）。所以侧栏每渲染一次都构造这个对象
    是安全的——真去 import 的话，页面每刷新一次就多一次网络往返。
    """
    return FallbackSource((QstockSource(), HttpQuoteSource()))


def channel_note(source: DataSource) -> str | None:
    """「这次的数据到底是谁给的」——**取数之后**才回答得出来。

    ★ 为什么不能在 `build_source` 里写进 `notes`：那一刻一次数都还没取，
    qstock 那条通不通、缓存命不命中，都还不知道。提前写死就成了撒谎。

    返回 `None` 表示这一层拿不到信息（例如浏览页换了别的源），调用方跳过。
    """
    upstream = getattr(source, "upstream", source)      # 穿过 DiskBarCache
    if not isinstance(upstream, FallbackSource):
        return None

    used = upstream.last_transport
    if used is None:
        # 一次上游都没碰到 → 全部命中落盘缓存。这本身是值得说的：
        # 用户会想知道"刚才那次到底联没联网"。
        return "行情来自**落盘缓存**（本次没有联网取数）。"

    note = f"行情通道：**{used}**。"
    skipped = [n for n in upstream.notes if "跳过" in n]
    if skipped:
        note += "本次按优先级跳过：" + "；".join(skipped)
    else:
        note += "（首选通道 qstock，不可用时自动退到腾讯 / 新浪。）"
    return note


def _post_run_notices(spec: RunSpec, result: BacktestResult) -> list[str]:
    """跑完之后才看得出来的、必须告诉用户的事。"""
    notices: list[str] = []

    if spec.benchmark and result.benchmark is None:
        # ★ 这条是"基准静默消失"的最后一道防线。正常情况下不该出现；
        #   一旦出现，宁可说出来也不要让阿尔法贝塔悄悄变成 NaN。
        notices.append(
            "基准在整个回测区间内没有任何数据，"
            "因此没有参与绩效对比。"
        )
    if result.benchmark is not None and len(result.benchmark):
        first = result.benchmark.first_valid_index()
        if first is not None and first != result.benchmark.index[0]:
            notices.append(
                f"基准从 {first:{_DATE_FORMAT}} 才有数据，"
                "此前的区间不参与阿尔法/贝塔对比。"
            )

        last = result.benchmark.last_valid_index()
        if last is not None and last < result.end:
            notices.append(f"基准行情在 {last:{_DATE_FORMAT}} 结束，此后不计入相对绩效。")

    coverage = result.manifest.data_coverage if result.manifest else ()
    skipped = [row["code"] for row in coverage
               if row["code"] in spec.codes and not row["test_period_bars"]]
    if skipped:
        notices.append(f"有 {len(skipped)} 只标的在回测期内完全缺少报价，请核对行情覆盖。")
    incomplete = [row for row in coverage if row["code"] in spec.codes
                  and 0 < row["test_period_bars"] < len(result)]
    if incomplete:
        notices.append(f"有 {len(incomplete)} 只标的存在行情缺口，缺报价时沿用持仓上次估值，无法撮合。")

    if not result.n_fills:
        notices.append("本次没有成交，请核对策略信号、行情覆盖与可用资金。")
    return notices


# --------------------------------------------------------------------- 错误

_HINTS: dict[str, str] = {
    "校验配置": "改一下左侧的配置再运行。",
    "构造数据源": "行情缓存建不起来——重启一次界面，或者清空行情缓存再试。",
    "构造策略": "策略参数不合法，按上面的提示改一下。",
    "构造引擎": "引擎拒绝了这组配置，最常见的原因是基准与策略标的重复。",
    "运行回测": (
        "回测跑到一半失败。通常是区间太短，或某个标的在该区间内没有行情"
        "（还没上市、已退市、或代码填错了）。把区间挪一挪试试。"
    ),
}


def _explain(stage: str, exc: BaseException) -> RunFailure:
    detail = str(exc) or type(exc).__name__
    hint = _HINTS.get(stage, "请检查左侧配置。")

    if isinstance(exc, DateFormatError):
        hint = "日期无法解析，请用日期选择器重新选。"
    elif isinstance(exc, NoDataError):
        hint = (
            "请核对标的上市日期和本地行情覆盖。可以调整区间，或在行情来源中切换到联网取数。"
        )
    elif isinstance(exc, DataError):
        hint = (
            "请检查行情质量和网络连接。如果已有历史 CSV，可在行情来源中打开“仅使用本地快照”。"
        )
    elif "的参数不对" in detail:
        # `registry.build()` 把构造函数的 TypeError 包成了 ConfigError。
        # 走到这里说明 schema 给这个策略传了它不接受的参数——是框架 bug，
        # 不是用户填错了。
        hint = (
            "界面给这个策略传了它不接受的参数，属于 schema 配置错误（框架 bug）。"
            "请提 issue 并附上上面的原始信息。"
        )

    return RunFailure(stage=stage, title=f"{stage}失败", detail=detail, hint=hint)
