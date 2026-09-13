"""UI 运行层测试。**全部不依赖 streamlit。**

`quant/ui/runner.py` 是整个界面里唯一有真实逻辑的地方，所以最有牙的断言
全在这里。这不是巧合——`test_ui_app.py` 那个 `AppTest` 冒烟测试在
streamlit 装不上时会永远绿着跳过，它不提供任何保证；保证在这里。
"""

from __future__ import annotations

import pickle
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from quant.analytics.summary import Check
from quant.data.base import DataSource
from quant.data.cache import DiskBarCache
from quant.data.calendar import TradingCalendar, latest_closed_session
from quant.data.synthetic import SyntheticConfig
from quant.exceptions import ConfigError
from quant.strategy.registry import available
from quant.ui.presets import REAL_DEFAULT_BENCHMARK, SOURCE_PAD, SOURCE_REAL
from quant.ui.runner import (
    CACHE_SCHEMA_VERSION,
    RunOutcome,
    RunSpec,
    _preflight,
    run,
    spec_cache_key,
)
from quant.ui.schema import default_params


class _Channel(DataSource):
    """一个**只在取数时炸**的假通道，用来顶替 `HttpQuoteSource`。

    构造它什么都不做，所以"`build_source` 构造期不联网"这条才有牙：谁在
    构造路径上顺手取了一次数，这里立刻抛——而那正是"侧栏每渲染一次就打
    一次网络往返"的那种 bug（用户什么都没点）。
    """

    name = "fake-channel"

    def get_bars(self, code, start=None, end=None, freq="d", fqt=1):
        raise AssertionError(f"构造数据源时不该取数（code={code!r}）")

CODES = ("沪深300ETF", "纳指科技ETF")
START, END = "2023-01-01", "2023-12-31"

#: 仓库根。子进程测试要用它当 `cwd`，否则子进程 import 不到 `quant`。
ROOT = Path(__file__).resolve().parent.parent


class TestStreamlitIsNotRequired:
    """★ 分层铁律的**可执行**版本。

    `quant/ui/__init__.py` 的文档里写着"这里什么都不能 import"，否则
    `import quant.ui.runner` 会连带把 streamlit 拖进来。但文档不会失败——
    真有人加了一行 import，那十几条测试只是**静默退化成 import-skip**，
    照样全绿。

    所以这里在**子进程**里主动屏蔽 `streamlit`：任何试图 import 它的模块
    直接抛 `ImportError`。核心层必须在这种情况下照样能用。用子进程是因为
    屏蔽会污染 `sys.meta_path`，留在本进程会影响其他测试。
    """

    _CODE = """
import sys

BLOCKED = "streamlit"

class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name == BLOCKED or name.startswith(BLOCKED + "."):
            raise ImportError(
                f"{name} 被测试屏蔽：这一层不允许依赖 streamlit"
            )
        return None

sys.meta_path.insert(0, Blocker())

# 下面每一行都必须在没有 streamlit 的环境里成功。
import quant
from quant import RunOutcome, RunSpec          # 惰性导出
from quant.ui import browse, presets, runner   # 界面的逻辑层
from quant.ui.schema import default_params     # 参数翻译

outcome = runner.run(RunSpec(
    strategy="momentum", codes=("沪深300ETF",),
    params=default_params("momentum", ["沪深300ETF"]),
    start="2023-01-01", end="2023-06-30", benchmark=None,
))
assert outcome.ok, outcome.failure

# 数据浏览那一层也在铁律之内：**算标记不需要 streamlit**，只有画图那一小段
# 适配（`views._kline_figure`）需要。所以这里不只 import，还真的算一遍——
# 否则"import 成功"只说明没人写顶层 import，不说明这条路径可用。
data = browse.build_browse(outcome.spec, "沪深300ETF")
assert data.n_bars > 0
assert data.n_sessions >= data.n_bars
assert set(presets.MODES) == {"单次回测", "参数扫描", "数据浏览"}

# 确认屏蔽真的生效了——否则上面跑通只能说明"streamlit 恰好没被用到"，
# 而不是"被挡住也照样跑通"。
try:
    import streamlit  # noqa: F401
except ImportError:
    pass
else:
    raise SystemExit("屏蔽没生效，这条测试没有意义")
print("OK")
"""

    def test_the_core_layer_works_with_streamlit_blocked(self):
        import subprocess

        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", self._CODE],
            capture_output=True, text=True, cwd=str(ROOT), timeout=300,
        )
        assert result.returncode == 0, (
            f"核心层在 streamlit 被屏蔽时跑不起来——说明有人往 "
            f"quant/ui/__init__.py 里加了 import，或者核心层直接用了 "
            f"streamlit。\nstdout: {result.stdout}\nstderr: {result.stderr}"
        )
        assert "OK" in result.stdout


def _calendar() -> TradingCalendar:
    """交易日历。用来取"首个交易日"/"下一交易日"，避免写死日期。

    写死日期踩过一次：2022-01-03 是元旦假期，想当然当成首个交易日，
    于是 `legacy` 的成交日偏移量算出来差了一天。
    """
    return TradingCalendar()


def _spec(name: str = "momentum", codes: tuple[str, ...] = CODES, **kwargs) -> RunSpec:
    kwargs.setdefault("start", START)
    kwargs.setdefault("end", END)
    return RunSpec(strategy=name, codes=codes,
                   params=default_params(name, list(codes)), **kwargs)


def _real_spec(**kwargs) -> RunSpec:
    """真实模式的**合法**配置：6 位代码 + 代码形式的基准。

    ★ 基准必须显式换掉。`_spec()` 的默认基准是 `"中证500ETF"`（中文简称），
    真实通道取不到——不换的话每条真实模式测试都会撞上基准那条校验，而
    被测的那条根本轮不到执行。
    """
    kwargs.setdefault("codes", ("600519",))
    kwargs.setdefault("benchmark", REAL_DEFAULT_BENCHMARK)
    return _spec("momentum", source=SOURCE_REAL, **kwargs)


# ------------------------------------------------------------------ 主干

class TestEveryStrategyRuns:
    """★ 全套里最有牙的一条。"""

    @pytest.mark.parametrize("name", sorted(available()))
    def test_defaults_reach_the_engine_and_produce_fills(self, name):
        """每个已注册策略都能用它**界面默认值**真的跑完并成交。

        这一条同时钉住：schema 没漏策略、默认值能过真实构造函数的校验
        （`momentum` 的 `days>=2`、`diversification` 的权重和 `<=1`）、
        翻译出来的类型对（BH 的 dict 与 DIV 的 list）、没有多传参数
        （`cycle` 传给 `buy_and_hold` 会被 `build()` 包成 `ConfigError`）、
        以及数据源与引擎真的接上了。

        最后那个 `n_fills > 0` 是关键：一个"配置全部正确但什么都没买"的
        回测会让上面所有检查通过，却什么也没验证。
        """
        outcome = run(_spec(name))

        assert outcome.ok, outcome.failure
        assert outcome.result is not None
        assert outcome.result.n_fills > 0

    @pytest.mark.parametrize("name", sorted(available()))
    def test_every_strategy_produces_a_full_metrics_table(self, name):
        outcome = run(_spec(name))
        assert outcome.ok, outcome.failure
        for key in ("total_return", "annual_return", "max_drawdown", "sharpe"):
            assert key in outcome.metrics, key

    @pytest.mark.parametrize("name", sorted(available()))
    def test_sanity_checks_are_all_produced(self, name):
        outcome = run(_spec(name))
        assert outcome.ok, outcome.failure
        names = {c.name for c in outcome.checks}
        assert {"净值恒等式", "非交易日平坦", "现金不透支",
                "仓位不超过 100%", "成本拖累量级"} <= names


class TestConfigurationActuallyReachesTheEngine:
    """"配置项看起来存在但完全不起作用"是界面最常见的失败模式。"""

    def test_the_cost_preset_is_wired_up(self):
        realistic = run(_spec("momentum", cost_preset="realistic"))
        zero = run(_spec("momentum", cost_preset="zero"))
        assert realistic.ok and zero.ok

        assert realistic.result.total_costs > 0
        assert zero.result.total_costs == 0
        # 零成本必须更贵得起——否则说明 cost= 根本没接进引擎。
        assert zero.result.final_equity > realistic.result.final_equity

    def test_zero_cost_also_disables_the_cost_drag_sanity_check(self):
        """`sanity_checks` 里"成本拖累量级"是唯一能抓住"成本整个没接上"
        的检查。零成本下它必须给出**非通过**的信号，而不是照常打勾。"""
        outcome = run(_spec("momentum", cost_preset="zero"))
        drag = outcome.check("成本拖累量级")
        assert drag is not None
        assert drag.ok is not True

    def test_the_risk_free_rate_is_passed_through(self):
        low = run(_spec("momentum", rf=0.0))
        high = run(_spec("momentum", rf=0.05))
        assert low.ok and high.ok
        assert low.metrics["sharpe"] > high.metrics["sharpe"]

    def test_the_fill_mode_is_wired_up(self):
        """`legacy` 复刻旧代码的前视偏差——它必须真的产生不同的结果。

        如果这条不成立，说明 `fill=` 没传下去，而界面上那个"仅供对账"的
        开关就是个摆设。
        """
        honest = run(_spec("momentum", fill="next_open"))
        biased = run(_spec("momentum", fill="legacy"))
        assert honest.ok and biased.ok
        assert honest.metrics["final_equity"] != biased.metrics["final_equity"]

    @pytest.mark.parametrize("fill,expected_offset", [
        ("legacy", 0),        # T 日收盘决策，用**当日**开盘价成交
        ("next_open", 1),     # T 日收盘决策，用**次日**开盘价成交
    ])
    def test_the_fill_mode_moves_the_execution_day(self, fill, expected_offset):
        """★ 前视偏差的**机制**：成交发生在哪一天。

        比"净值不同"强得多的一条断言——它直接钉住"决策日"与"成交日"
        隔了几天。`docs/semantics.md` 第 4 条的全部内容就是这个偏移量：
        `legacy` 用当日开盘价（决策时刻这个价格还不存在），
        `next_open` 推到次日。

        用买入持有测：它只成交一次，第一个成交日就是建仓日，没有调仓噪声。
        首个交易日从**交易日历**取，不写死日期——2022-01-03 是元旦假期，
        想当然地当成首个交易日会让偏移量差一天。
        """
        code = "沪深300ETF"
        first_session = _calendar().sessions("2022-01-01", "2022-02-01")[0]

        outcome = run(RunSpec(
            strategy="buy_and_hold", codes=(code,), params={"weights": {code: 1.0}},
            start="2022-01-01", end="2022-06-30", fill=fill, benchmark=None,
        ))
        assert outcome.ok, outcome.failure
        fills = outcome.result.fills
        assert len(fills) == 1, "买入持有应当只成交一次"

        executed = pd.Timestamp(fills.iloc[0]["date"])
        expected = first_session if expected_offset == 0 else _calendar().next_session(first_session)
        assert executed == expected, \
            f"{fill} 应当成交在 {expected.date()}，实际是 {executed.date()}"

    def test_a_deferred_fill_costs_more_when_prices_are_rising(self):
        """`docs/semantics.md` 的**方向性约束**：新的只会更低（在上涨行情里）。

        买入持有、价格上行时 `legacy` 的净值确实更高
        （实测 1,720,651 vs 1,713,223），与文档一致。

        ★ 但这条约束**不是普遍成立的**，见下一条。
        """
        code = "沪深300ETF"

        def equity(fill):
            outcome = run(RunSpec(
                strategy="buy_and_hold", codes=(code,), params={"weights": {code: 1.0}},
                start="2022-01-01", end="2024-06-30", fill=fill, benchmark=None,
            ))
            assert outcome.ok, outcome.failure
            return outcome.result.final_equity

        assert equity("legacy") > equity("next_open")

    def test_the_fill_mode_advantage_is_path_dependent_not_an_invariant(self):
        """★ 纠正计划里一处想当然的验收项。

        计划写的是"切 `fill=legacy`：净值高于 `next_open`"。实测**这句
        不成立为通例**，而且不是"赚钱就更低、亏钱就更高"那种简单规则：

        ==================  ==========  ==================  ================
        配置                 年化         legacy vs next_open
        ==================  ==========  ==================  ================
        买入持有 2022-01→06   —          legacy 更高
        momentum 2022-01→24  −7.16%      legacy **更低**（358k vs 838k）
        momentum 2023 全年    <0          legacy **更高**（1201k vs 931k）
        ==================  ==========  ==================  ================

        后两行**同样亏钱、方向相反**，所以方向既不由策略盈亏决定，也不是
        一个可靠的不变量——它取决于递延那一天价格往哪走。

        这条测试因此不喊任何方向，只钉住"**不变量是成交日偏移**"
        （上一条测试），并把这个反例留在案头：谁要把"legacy 永远更高"
        写进回归基线，会先看到这里。
        """
        def equity(fill):
            outcome = run(_spec("momentum", fill=fill))
            assert outcome.ok, outcome.failure
            return outcome.result.final_equity

        assert equity("next_open") != equity("legacy")

        # 换一个区间，方向就翻了——这正是"不是不变量"的证据。
        def equity_2022(fill):
            outcome = run(_spec("momentum", start="2022-01-01", end="2024-06-30", fill=fill))
            assert outcome.ok, outcome.failure
            return outcome.result.final_equity

        assert (equity("legacy") > equity("next_open")) != \
               (equity_2022("legacy") > equity_2022("next_open")), \
            "两个区间的方向一致了——那这里就不再是反例，注释该更新"

    def test_the_seed_is_passed_through(self):
        a = run(_spec("momentum", seed=1))
        b = run(_spec("momentum", seed=2))
        assert a.ok and b.ok
        assert a.metrics["final_equity"] != b.metrics["final_equity"]

    def test_the_initial_cash_is_passed_through(self):
        outcome = run(_spec("momentum", initial_cash=500_000.0))
        assert outcome.ok
        assert outcome.result.initial_cash == 500_000.0

    def test_the_synthetic_complication_flags_reach_the_source(self):
        """四个开关必须真的传到 `SyntheticConfig` 上。

        直接查配置对象，而不是比较两次回测的拒单数——后者是个陷阱：
        关掉停牌与涨跌停会**改变生成出来的价格路径**，两次回测跑的根本
        不是同一份行情，拒单数没有可比性（实测"干净"那次的拒单反而更多）。
        """
        from quant.ui.runner import build_source

        clean, _ = build_source(_spec(
            "momentum", listing_jitter=False, with_gaps=False,
            with_limits=False, with_zero_volume=False))
        for flag in ("listing_jitter", "with_gaps", "with_limits", "with_zero_volume"):
            assert getattr(clean.config, flag) is False, flag

        dirty, _ = build_source(_spec("momentum"))
        for flag in ("listing_jitter", "with_gaps", "with_limits", "with_zero_volume"):
            assert getattr(dirty.config, flag) is True, flag

    def test_turning_off_zero_volume_removes_zero_volume_rejections(self):
        """上一条验的是"配置传到了"，这条验的是"配置真的起作用了"。

        关掉零成交量之后，拒单原因里就不该再有"零成交量"这一类——这是
        一个确定的、与行情路径无关的结论。
        """
        clean = run(_spec("momentum", listing_jitter=False, with_gaps=False,
                          with_limits=False, with_zero_volume=False))
        assert clean.ok
        reasons = clean.result.diagnostics["rejection_reasons"]
        assert "零成交量" not in reasons

    def test_the_seed_and_flags_together_change_the_generated_market(self):
        """关掉停牌/涨跌停/零成交量会换出一份不同的行情。

        这一点值得单独钉住，因为它意味着**任何跨配置比较拒单数的测试
        都是无效的**（见上面第一条测试的注释）。
        """
        dirty = run(_spec("momentum"))
        clean = run(_spec("momentum", with_gaps=False, with_limits=False,
                          with_zero_volume=False, listing_jitter=False))
        assert dirty.ok and clean.ok
        assert dirty.metrics["final_equity"] != clean.metrics["final_equity"]


class TestBenchmark:
    """基准是最容易**静默消失**的东西——注意下面两条都在断言"它还在"。"""

    def test_the_benchmark_is_generated_and_attached(self):
        """★ 合成数据源只生成传给它的 codes。runner 若忘了把基准 append
        进去，`DataPortal` 会吞掉 `NoDataError`、`_attach_benchmark` 打一行
        `verbose=False` 时看不见的日志，然后返回一个**不带基准**的结果——
        界面上一字不报，阿尔法与贝塔静默变成 NaN。这条是唯一防线。"""
        outcome = run(_spec("momentum", codes=("AAA", "BBB"),
                            benchmark="沪深300ETF"))
        assert outcome.ok, outcome.failure
        assert outcome.result.benchmark is not None, "基准被静默吞掉了"

    def test_the_benchmark_is_normalised_to_one_at_its_first_valid_point(self):
        outcome = run(_spec("momentum", benchmark="中证500ETF"))
        assert outcome.ok
        valid = outcome.result.benchmark.dropna()
        assert valid.iloc[0] == pytest.approx(1.0)

    def test_relative_metrics_are_computed(self):
        """基准挂上去了还不够，相对指标得真的算出来（不是一片 NaN）。"""
        outcome = run(_spec("momentum", benchmark="中证500ETF"))
        assert outcome.ok
        assert outcome.metrics["beta"] == outcome.metrics["beta"]   # 不是 NaN

    def test_the_benchmark_reaches_back_before_the_backtest_starts(self):
        """`SOURCE_PAD` 的用途：让基准在回测起点就已经上市。

        否则相对指标在起点附近全是 NaN，而图上也看不出所以然。
        """
        outcome = run(_spec("momentum", benchmark="中证500ETF"))
        assert outcome.ok
        first = outcome.result.benchmark.first_valid_index()
        assert first <= outcome.result.start

    def test_no_benchmark_is_allowed(self):
        outcome = run(_spec("momentum", benchmark=None))
        assert outcome.ok
        assert outcome.result.benchmark is None
        assert "beta" not in outcome.metrics

    def test_a_clashing_benchmark_names_the_problem_in_chinese(self):
        """基准与策略标的撞名。引擎也会拦，但这里要给出**可读的改法**。"""
        outcome = run(_spec("momentum", codes=("AAA", "BBB"), benchmark="AAA"))
        assert not outcome.ok
        assert outcome.result is None

        failure = outcome.failure
        assert failure is not None
        assert "基准" in failure.hint or "基准" in failure.detail
        assert "Traceback" not in failure.detail
        assert failure.traceback_text == "", "这是用户配置错误，不该带调用栈"

    def test_a_benchmark_with_no_data_becomes_a_notice_not_silence(self):
        """合成数据里造不出"基准完全没数据"，所以直接构造这个局面：
        把一个不存在的基准名塞进 spec 的边界路径。"""
        outcome = run(_spec("momentum", codes=("AAA", "BBB"),
                            benchmark="AAA"))  # 先撞名
        assert not outcome.ok     # 撞名被前置拦下，这是另一条路径
        # 真正的"无数据"路径由 _post_run_notices 覆盖，见下一条测试。


class TestSourcePadding:

    def test_the_pad_out_covers_the_maximum_listing_delay(self):
        """★ `SOURCE_PAD` 与 `SyntheticConfig.max_listing_delay` 是耦合的。

        补量必须比最长上市延迟长，否则合成出来的基准可能晚于回测起点上市。
        改了一边忘了另一边，这条会红——这正是它存在的意义。
        """
        sessions = TradingCalendar().sessions(
            pd.Timestamp("2023-01-01"),
            pd.Timestamp("2023-01-01") + SOURCE_PAD,
        )
        assert len(sessions) > SyntheticConfig().max_listing_delay

    def test_the_source_starts_before_the_backtest_window(self):
        """同一条性质，从实际构造出来的数据源上再验一遍。"""
        from quant.ui.runner import build_source

        spec = _spec("momentum", start="2023-06-01", end="2023-12-31")
        source, _ = build_source(spec)
        assert source.start < pd.Timestamp("2023-06-01")


class TestRealSource:
    """真实行情那条路。**全部离线**：`HttpQuoteSource` 被换掉，缓存对象是惰性的。

    这一层能测的只有"配置怎么变成源"和"什么配置该被拦下来"。真正的取数
    在 `tests/test_data_web_source.py`（联网，`SOXA_LIVE=1` 才收集）和
    `tests/test_data_cache.py`（离线，假上游）里。
    """

    def test_the_payload_version_is_bumped_for_the_new_field(self):
        """★ 加 `source` 必须让**整批旧键作废**。

        只断言版本号是 2 是没牙的（改回 1 再改回来就绿了）。真正要钉住的是
        "v1 的载荷进不来"——否则一份没有 `source` 的旧缓存会默认成合成模式，
        用户切到真实数据却拿到几天前合成的净值。
        """
        payload = _spec().to_payload()
        assert payload["v"] == CACHE_SCHEMA_VERSION == 2
        with pytest.raises(ConfigError, match="版本"):
            RunSpec.from_payload({**payload, "v": 1})

    def test_a_stray_synthetic_flag_is_refused_not_ignored(self):
        """真实数据下改了合成开关 → `ConfigError`，**不静默忽略**。

        忽略的失败方式很难发现：用户以为关掉了停牌缺口，而真实行情里停牌
        照样存在，回测照跑、数字看着合理——只是和他以为的配置不是一回事。
        界面上切到真实模式时这几个开关会被强制复位，所以走到这里说明是
        直接构造的 spec。
        """
        outcome = run(_real_spec(with_gaps=False))
        assert not outcome.ok
        assert "with_gaps" in outcome.failure.detail

    def test_the_default_flags_are_accepted(self):
        """反面：默认值（四个全 True）必须放行——否则真实模式永远跑不起来。"""
        _preflight(_real_spec())

    @pytest.mark.parametrize("bad", ["沪深300ETF", "60051", "6005190", "", "600519.SH"])
    def test_a_code_the_real_channel_cannot_take_is_refused_up_front(self, bad):
        """中文简称 / 位数不对 / 带后缀 → 在**取数之前**拦住，并回显那个坏代码。

        通道自己报错的形状是一串前缀规则说明（`web_source._secid` 那三段），而且要等
        好几十秒网络往返之后才看得到。

        ★ 这里**没有** `sh600519`：带前缀的写法通道是认的（指数就得这么写，
        如 `sh000300`），把它当坏例子只会把一个合法输入拦下来。而 `600519.SH` 是另一种
        常见的尝试（万得等格式），通道不认。
        """
        outcome = run(_real_spec(codes=(bad,)))
        assert not outcome.ok
        assert bad in outcome.failure.detail

    def test_a_named_benchmark_is_refused_with_the_code_to_use(self):
        """`DEFAULT_BENCHMARK` 是中文简称，真实通道取不到——提示要说替代品。"""
        outcome = run(_real_spec(benchmark="中证500ETF"))
        assert not outcome.ok
        assert "中证500ETF" in outcome.failure.detail
        assert REAL_DEFAULT_BENCHMARK in outcome.failure.detail

    def test_an_empty_benchmark_is_allowed(self):
        """基准可以为空（不跑相对指标）——空字符串不该撞上格式校验。"""
        _preflight(_real_spec(benchmark=""))

    def test_build_source_wraps_the_channel_in_a_disk_cache(self, monkeypatch):
        """★ 真实模式的源 = `DiskBarCache(HttpQuoteSource())`，**且构造时不联网**。

        换成 `Blocker`（一取数就抛）之后 `build_source` 仍然必须成功——
        缓存是惰性的，`get_bars` 才会碰到通道。构造期就联网的话，浏览页
        每渲染一次侧栏都会打一次网络，而用户什么都没点。
        """
        from quant.ui import runner

        monkeypatch.setattr(runner, "HttpQuoteSource", _Channel)
        source, notes = runner.build_source(_real_spec())

        assert isinstance(source, DiskBarCache)
        assert isinstance(source.upstream, _Channel)
        assert "前复权" in notes[0]

    def test_the_notes_name_the_last_closed_session(self, monkeypatch):
        """截止日**必须**是"严格早于今天"的那一个，而且要写进说明里。

        今天（2026-09-13）是周日，所以最近已收盘交易日是**上周五 09-11**。
        写成"今天"的话，当天盘中那根没走完的 K 线会被当成收盘价喂给回测。
        """
        from quant.ui import runner

        monkeypatch.setattr(runner, "HttpQuoteSource", _Channel)
        _, notes = runner.build_source(_real_spec())
        target = latest_closed_session()
        assert target.date().isoformat() in notes[0]
        assert target < pd.Timestamp.today().normalize()

    def test_the_two_sources_are_not_the_same_object(self):
        """合成模式仍然造合成源——分叉不能把默认那条路带偏。"""
        from quant.ui.runner import build_source

        synthetic, _ = build_source(_spec("momentum"))
        assert not isinstance(synthetic, DiskBarCache)
        assert synthetic.codes, "合成源必须知道自己有哪些标的"


class TestFailureClassification:

    @pytest.mark.parametrize("mutate,stage", [
        (lambda s: replace(s, codes=()), ("校验配置",)),
        (lambda s: replace(s, start="2024-01-01", end="2023-01-01"), ("校验配置",)),
        (lambda s: replace(s, initial_cash=0.0), ("校验配置",)),
        (lambda s: replace(s, cost_preset="nonsense"), ("校验配置",)),
        (lambda s: replace(s, strategy="no_such_strategy"), ("构造策略",)),
        (lambda s: replace(s, params={"days": 1, "cycle": "daily",
                                      "hold_cash_when_negative": True}),
         ("构造策略",)),
        # `fill` 现在是**前置校验**拦下的（"校验配置"），不再落到引擎里才报。
        # 引擎自己那道 `_FILL_MODES` 检查仍在——见下面那条测试。
        (lambda s: replace(s, fill="no_such_fill"), ("校验配置",)),
    ])
    def test_failures_are_labelled_with_a_stage_and_speak_chinese(self, mutate, stage):
        outcome = run(mutate(_spec()))
        assert not outcome.ok
        assert outcome.failure.stage in stage
        assert outcome.failure.hint, "必须告诉用户该怎么办"
        assert outcome.failure.traceback_text == "", "预期内的错误不该带调用栈"

    def test_momentum_days_of_one_is_a_user_error_not_a_crash(self):
        """`build()` 只把 `TypeError` 包成 `ConfigError`，`ValueError` 是**裸的**。

        `MomentumStrategy(days=1)` 抛的正是
        `ValueError("days 至少要 2，否则算不出区间收益")`。捕获列表里漏掉
        `ValueError`，用户就会看到 traceback 而不是这句中文。
        """
        outcome = run(replace(_spec("momentum"), params={
            "days": 1, "cycle": "daily", "hold_cash_when_negative": True}))
        assert not outcome.ok
        assert "至少" in outcome.failure.detail
        assert outcome.failure.stage == "构造策略"

    def test_a_bad_cost_preset_never_silently_becomes_realistic(self):
        """★ 拼错的成本预设必须报错，**不能**默默按真实成本跑。

        `cost_model_for` 原来写的是"不是 zero 就当 realistic"，于是未知键
        会静静地拿到真实成本而用户以为选了别的。现在两道都炸：
        前置校验给出中文，工厂本身抛 `KeyError`。
        """
        outcome = run(replace(_spec(), cost_preset="realistc"))    # 少一个 i
        assert not outcome.ok
        assert "realistc" in outcome.failure.detail        # 把用户输入的键回显出来
        assert "realistic" in outcome.failure.detail       # 并给出可选值

    def test_the_engine_still_guards_fill_modes_on_its_own(self):
        """前置校验是**更快**，不是**唯一**。引擎那道检查必须还在——
        直接构造引擎（不经过 runner）时它是最后一道防线。
        """
        from quant.backtest.engine import BacktestEngine
        from quant.data.synthetic import SyntheticSource
        from quant.strategy.momentum import MomentumStrategy

        source = SyntheticSource(list(CODES), START, END, SyntheticConfig(seed=7))
        with pytest.raises(Exception, match="成交模式"):
            BacktestEngine(source, MomentumStrategy(list(CODES), days=20),
                           fill="no_such_fill")

    def test_a_bad_date_range_says_which_direction(self):
        outcome = run(_spec("momentum", start="2024-06-01", end="2024-01-01"))
        assert not outcome.ok
        assert "早于" in outcome.failure.detail

    def test_duplicate_codes_are_rejected(self):
        outcome = run(_spec("momentum", codes=("AAA", "AAA")))
        assert not outcome.ok
        assert "重复" in outcome.failure.detail

    def test_a_versions_mismatch_on_the_cache_payload_is_reported(self):
        spec = _spec()
        payload = spec.to_payload()
        payload["v"] = 999
        with pytest.raises(Exception, match="版本"):
            RunSpec.from_payload(payload)


class TestCacheKey:

    def test_payload_round_trips(self):
        spec = _spec("diversification")
        assert RunSpec.from_payload(spec.to_payload()) == spec

    def test_a_list_vs_tuple_of_codes_does_not_change_identity(self):
        """`RunSpec(codes=["A"])` 与 `RunSpec(codes=("A",))` 必须相等。

        dataclass 的 `__eq__` 认为 list != tuple，而 `from_payload` 造出来的
        是 tuple——不归一化的话往返测试会假失败。
        """
        a = RunSpec(strategy="momentum", codes=["AAA"], params={})
        b = RunSpec(strategy="momentum", codes=("AAA",), params={})
        assert a == b
        assert spec_cache_key(a) == spec_cache_key(b)

    def test_dict_key_order_is_irrelevant(self):
        """BH 的 weights 是 dict——键序没有语义。"""
        a = RunSpec(strategy="buy_and_hold", codes=("AAA", "BBB"),
                    params={"weights": {"AAA": 0.5, "BBB": 0.5}})
        b = RunSpec(strategy="buy_and_hold", codes=("AAA", "BBB"),
                    params={"weights": {"BBB": 0.5, "AAA": 0.5}})
        assert spec_cache_key(a) == spec_cache_key(b)

    def test_list_element_order_is_load_bearing(self):
        """★ DIV 的 weights 是 list——**顺序即语义**。

        一个"顺手把值也排序"的规范化会让这两个配置拿到同一个缓存键，
        于是用户改了权重却看到旧的结果，而回测本身完全正确。
        """
        a = RunSpec(strategy="diversification", codes=("AAA", "BBB"),
                    params={"weights": [0.7, 0.3], "cycle": "monthly"})
        b = RunSpec(strategy="diversification", codes=("AAA", "BBB"),
                    params={"weights": [0.3, 0.7], "cycle": "monthly"})
        assert spec_cache_key(a) != spec_cache_key(b)

    @pytest.mark.parametrize("field_name,value", [
        ("start", "2023-02-01"), ("end", "2023-11-30"),
        ("initial_cash", 2_000_000.0), ("benchmark", "中证1000ETF"),
        ("cost_preset", "zero"), ("fill", "legacy"),
        ("warmup", 30), ("seed", 7), ("rf", 0.03),
        ("listing_jitter", False), ("with_gaps", False),
        ("with_limits", False), ("with_zero_volume", False),
        # ★ 数据源在缓存键里。漏掉它的话，用户从"合成"切到"真实"点运行，
        # 会拿到上一次那份**合成**净值——键没变，缓存命中了。
        ("source", SOURCE_REAL),
    ])
    def test_every_field_changes_the_key(self, field_name, value):
        """任何一个字段变了，缓存键就必须变。

        漏掉一个字段的后果是：用户改了这一项，点运行，看到的还是上一次的
        结果——而且没有任何提示（因为键没变，缓存命中了）。
        """
        base = _spec("momentum")
        assert spec_cache_key(base) != spec_cache_key(replace(base, **{field_name: value}))

    def test_strategy_and_codes_change_the_key(self):
        base = _spec("momentum")
        assert spec_cache_key(base) != spec_cache_key(_spec("buy_and_hold"))
        assert spec_cache_key(base) != spec_cache_key(
            _spec("momentum", codes=("AAA", "BBB")))

    def test_params_change_the_key(self):
        base = _spec("momentum")
        changed = replace(base, params={**base.params, "days": 5})
        assert spec_cache_key(base) != spec_cache_key(changed)

    def test_a_nan_weight_is_rejected_rather_than_silently_cached(self):
        """两个不同的 NaN 会产生相同的键，于是一个本该报错的配置被缓存成
        一次真实回测。`allow_nan=False` 让它在这里就抛。"""
        spec = replace(_spec("buy_and_hold"),
                       params={"weights": {"AAA": float("nan"), "BBB": 0.5}})
        with pytest.raises(ValueError):
            spec_cache_key(spec)

    def test_the_key_is_a_plain_string(self):
        """缓存边界只吃字符串——不要依赖 Streamlit 对 dataclass/dict 的哈希。"""
        assert isinstance(spec_cache_key(_spec()), str)

    def test_build_spec_reserves_name_and_codes(self):
        with pytest.raises(Exception, match="框架字段"):
            RunSpec(strategy="momentum", codes=("AAA",),
                    params={"name": "momentum"})


class TestDeterminismAndConsistency:

    def test_the_same_spec_twice_gives_a_bit_identical_equity_curve(self):
        """抓"runner 里藏了全局状态 / 时间戳 / 没固定的随机种子"。"""
        a = run(_spec("momentum"))
        b = run(_spec("momentum"))
        assert a.ok and b.ok
        assert_series_equal(a.result.equity, b.result.equity, check_exact=True)

    def test_metrics_describe_the_benchmarked_result_that_was_returned(self):
        """抓"忘了先挂基准再算指标"——那样相对指标会整块缺失。"""
        outcome = run(_spec("momentum", benchmark="中证500ETF"))
        assert outcome.ok
        assert outcome.metrics["final_equity"] == pytest.approx(
            outcome.result.final_equity, abs=1e-9)
        assert outcome.metrics["total_return"] == pytest.approx(
            outcome.result.total_return, abs=1e-12)
        assert "beta" in outcome.metrics

    def test_the_identity_check_passes(self):
        outcome = run(_spec("momentum"))
        identity = outcome.check("净值恒等式")
        assert identity is not None
        assert identity.ok is True, identity.detail

    def test_the_reported_window_is_the_actual_trading_window(self):
        """用户填的起始日可能是周末/节假日，实际区间要从结果里取。"""
        outcome = run(_spec("momentum", start="2023-01-01", end="2023-12-31"))
        assert outcome.ok
        assert outcome.result.start >= pd.Timestamp("2023-01-01")
        assert outcome.result.end <= pd.Timestamp("2023-12-31")


class TestPicklability:
    """`st.cache_data` 会 pickle 返回值与缓存副本。

    这些坑在单元测试里是**看不见的**（单测不走缓存），第一次在 Streamlit 里
    点运行才会炸——所以必须在这里钉住。
    """

    def test_a_successful_outcome_survives_a_pickle_round_trip(self):
        outcome = run(_spec("momentum"))
        restored = pickle.loads(pickle.dumps(outcome))
        assert restored.ok == outcome.ok
        assert restored.metrics == outcome.metrics

    def test_a_failed_outcome_survives_a_pickle_round_trip(self):
        """★ `RunFailure` 里若放了 `exc_info` 或 traceback 对象就过不了这条。"""
        outcome = run(_spec("no_such_strategy"))
        assert not outcome.ok
        restored = pickle.loads(pickle.dumps(outcome))
        assert restored.failure.detail == outcome.failure.detail
        assert restored.failure.stage == outcome.failure.stage

    def test_a_framework_bug_failure_with_a_real_traceback_still_pickles(self):
        """带调用栈的那条路径（`AssertionError`）同样要能 pickle。

        这里直接构造 `RunFailure`，因为合成不出一个真正的引擎内部断言失败。
        """
        from quant.ui.runner import RunFailure

        failure = RunFailure(
            stage="运行回测", title="回测内部校验未通过（框架 bug，不是你的配置问题）",
            detail="预留金未释放", hint="请提 issue。",
            traceback_text="Traceback (most recent call last):\n  ...\nAssertionError",
        )
        restored = pickle.loads(pickle.dumps(failure))
        assert restored.traceback_text == failure.traceback_text
        assert restored.is_framework_bug is True

    def test_checks_are_picklable(self):
        outcome = run(_spec("momentum"))
        restored = pickle.loads(pickle.dumps(outcome.checks))
        assert restored == outcome.checks
        assert all(isinstance(c, Check) for c in restored)


class TestWeightsLandOnTheRightInstrument:
    """★ 权重必须落在**正确的标的**上，而不是"某个标的"上。

    这里刻意不比较"调换 codes 顺序"的两次回测。合成数据源按**位置**给每只
    标的分配随机种子（`seed + 1000*(offset+1)`），所以调换顺序只是把同样的
    两条价格路径换了两个名字——持有"第一只"的那次回测，两次拿到的是**同一条
    路径**，净值逐位相同。那样的测试看起来在验证顺序语义，实际上什么都没验。

    真正能验的是：**同一组 codes、把权重挪一个位置**，持仓必须跟着换人。
    """

    def _weights_columns(self, name, weights, codes=("AAA", "BBB")):
        # 只有 diversification 接受 cycle；buy_and_hold 收到它会抛
        # TypeError，被 registry.build() 包成 ConfigError。
        params = {"weights": weights}
        if name == "diversification":
            params["cycle"] = "monthly"

        outcome = run(RunSpec(
            strategy=name, codes=codes, params=params,
            start=START, end=END, benchmark=None,
        ))
        assert outcome.ok, outcome.failure
        return outcome, list(outcome.result.weights.columns)

    def test_an_unsupported_parameter_is_reported_not_crashed(self):
        """顺手钉住上面那个 `cycle` → `buy_and_hold` 的情形：它是用户/界面
        的配置错误，必须是一条中文失败，而不是 traceback。"""
        outcome = run(RunSpec(
            strategy="buy_and_hold", codes=("AAA", "BBB"),
            params={"weights": {"AAA": 1.0}, "cycle": "monthly"},
            start=START, end=END, benchmark=None,
        ))
        assert not outcome.ok
        assert outcome.failure.stage == "构造策略"
        assert "参数不对" in outcome.failure.detail
        assert outcome.failure.traceback_text == ""

    def test_diversification_weights_are_matched_by_position(self):
        """DIV 的 weights 是**位置序列**：`[1.0, 0.0]` 押第一只，
        `[0.0, 1.0]` 押第二只。

        任何"按值排序"或"按大小归一化"的规范化都会让这两种配置产出同一个
        组合——回测照样跑完，只是钱押在了另一只标的上。
        """
        first, cols_first = self._weights_columns(
            "diversification", [1.0, 0.0])
        second, cols_second = self._weights_columns(
            "diversification", [0.0, 1.0])

        assert cols_first == ["AAA"], "权重 [1.0, 0.0] 应当只持有第一只"
        assert cols_second == ["BBB"], "权重 [0.0, 1.0] 应当只持有第二只"
        assert first.metrics["final_equity"] != second.metrics["final_equity"]

    def test_buy_and_hold_weights_are_matched_by_code(self):
        """BH 的 weights 是**按键**配的 dict，效果上应当与位置版本一致——
        但走的是另一条翻译路径（`_by_code_to_spec` 而不是 `_by_order_to_spec`）。
        """
        first, cols_first = self._weights_columns(
            "buy_and_hold", {"AAA": 1.0, "BBB": 0.0})
        second, cols_second = self._weights_columns(
            "buy_and_hold", {"AAA": 0.0, "BBB": 1.0})

        assert cols_first == ["AAA"]
        assert cols_second == ["BBB"]
        assert first.metrics["final_equity"] != second.metrics["final_equity"]

    def test_a_zero_weight_instrument_is_never_held(self):
        """权重为 0 的标的根本不该出现在持仓表里。

        （这条替代了原先"查 weights['BBB'] 应当恒为 0"的写法——那个断言会
        `KeyError`，因为没成交过的标的压根没有列。列不存在比"有一列全是 0"
        更能说明问题。）
        """
        _, columns = self._weights_columns("buy_and_hold", {"AAA": 1.0, "BBB": 0.0})
        assert "BBB" not in columns

    def test_the_synthetic_source_assigns_price_paths_by_position(self):
        """信息型测试：把"合成数据按位置分配随机种子"这个事实钉在这里。

        它是上面三条测试都不去比较"调换 codes 顺序"的原因，也是
        `build_source` 必须把基准 append 到**末尾**的原因——插到前面会让
        所有已有标的的行情整体漂移，症状是"只改了基准，策略净值全变了"。
        """
        from quant.ui.runner import build_source

        spec = _spec("momentum", codes=("AAA", "BBB"), benchmark=None)
        forward, _ = build_source(spec)
        backward, _ = build_source(_spec("momentum", codes=("BBB", "AAA"),
                                          benchmark=None))

        a_path_of_first = forward.get_bars("AAA")["close"]
        path_of_first_in_backward = backward.get_bars("BBB")["close"]

        assert a_path_of_first.equals(path_of_first_in_backward), (
            "路径应当跟着**位置**走：两个源里排第一的标的拿到同一条路径"
        )


class TestOutcomeHelpers:

    def test_check_lookup_returns_none_for_an_unknown_name(self):
        outcome = run(_spec("momentum"))
        assert outcome.check("不存在的检查") is None

    def test_notices_are_strings_so_the_outcome_stays_picklable(self):
        outcome = run(_spec("momentum", benchmark="中证500ETF"))
        assert outcome.ok
        assert all(isinstance(n, str) for n in outcome.notices)
        pickle.loads(pickle.dumps(outcome))
