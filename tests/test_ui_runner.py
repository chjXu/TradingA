"""UI 运行层测试。**全部不依赖 streamlit，也全部不联网。**

`quant/ui/runner.py` 是整个界面里唯一有真实逻辑的地方，所以最有牙的断言
全在这里。这不是巧合——`test_ui_app.py` 那个 `AppTest` 冒烟测试在
streamlit 装不上时会永远绿着跳过，它不提供任何保证；保证在这里。

★ 行情一律走**离线替身**（见 `_offline_quotes` 与 `tests/conftest.py`）：
界面只剩真实通道之后，`run()` 会一路走到 `HttpQuoteSource`，而真实数据
需要网络、还会随除权改写。所以这里换掉的是 `real_cache` 这**一个**函数
——被测的仍然是生产代码那条路，只是末端接在一份内存合成行情上。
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
from quant.data.sources import FallbackSource
from quant.data.sources.qstock_source import QstockSource
from quant.data.synthetic import SyntheticConfig
from quant.exceptions import ConfigError
from quant.strategy.registry import available
from quant.ui.presets import DEFAULT_BENCHMARK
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

#: 6 位真代码。界面只剩真实通道，代码形态是**前置校验**过的，中文简称
#: 会在取数之前就被拦下来（见 `TestSourceConstruction`）。
#: 这两只都在 `tests/conftest.py` 的离线行情覆盖范围内（`REAL_CODE_PRESETS`）。
CODES = ("600519", "000001")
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
import tempfile
from pathlib import Path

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

# 子进程里没有 pytest，拿不到 `tests/conftest.py` 的离线替身，所以在这里
# 手工装一份：把 `real_cache` 换成"内存合成行情 + 临时目录缓存"。用的正是
# 生产代码里那个唯一的注入点，下面跑的仍是完整的那条路。
from quant.data.cache import DiskBarCache
from quant.data.synthetic import SyntheticSource

_CODES = ("600519", "000001", "510500")
_inner = SyntheticSource(list(_CODES), "2020-06-01", "2026-12-31")

from quant.data.base import DataSource

class _Channel(DataSource):
    name = "fake-quote"
    def __init__(self, *args, **kwargs):
        pass
    def get_bars(self, code, start=None, end=None, freq="d", fqt=1):
        return _inner.get_bars(code, start=start, end=end, freq=freq, fqt=fqt)

runner.real_cache = lambda: DiskBarCache(_Channel(), root=Path(tempfile.mkdtemp()))

outcome = runner.run(RunSpec(
    strategy="momentum", codes=("600519", "000001"),
    params=default_params("momentum", ["600519", "000001"]),
    start="2023-01-01", end="2023-06-30", benchmark="510500",
))
assert outcome.ok, outcome.failure

# 数据浏览那一层也在铁律之内：**算标记不需要 streamlit**，只有画图那一小段
# 适配（`views._kline_figure`）需要。所以这里不只 import，还真的算一遍——
# 否则"import 成功"只说明没人写顶层 import，不说明这条路径可用。
data = browse.build_browse(outcome.spec, "600519")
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
    if name in ("vix_sp500", "vix_threshold", "vix_extreme", "vix_balanced"):
        codes = ("159655",)
    kwargs.setdefault("start", START)
    kwargs.setdefault("end", END)
    return RunSpec(strategy=name, codes=codes,
                   params=default_params(name, list(codes)), **kwargs)


#: 不吃离线替身的那几条。名字是 pytest 给的那个（不带参数化后缀）。
#: 只有它要的是**真的那条构造路径**——`real_cache()` 自己拼出来的缓存，
#: 所以它得自己把通道换成假通道。
_NEEDS_REAL_CACHE = {"test_build_source_wraps_the_channel_in_a_disk_cache"}


@pytest.fixture(autouse=True)
def _offline_quotes(request, make_offline_real):
    """★ 本模块**所有**回测都跑在离线行情上。

    做成 autouse、而不是让每条测试自己声明：漏掉一条的症状是那条测试
    **悄悄联网跑**——本机有网，它会绿，只是慢几十秒；等到没网的环境才红，
    而且红得莫名其妙。宁可在这里多写一行。

    替身做的是 `runner.real_cache`，所以被测的仍是生产代码那条路
    （`run` → `build_source` → 缓存 → 引擎），只是末端接在内存合成行情上。
    """
    if request.node.name in _NEEDS_REAL_CACHE:
        return None
    return make_offline_real()


# ------------------------------------------------------------------ 主干

class TestEveryStrategyRuns:
    """★ 全套里最有牙的一条。"""

    @pytest.fixture(autouse=True)
    def local_vix(self, tmp_path, monkeypatch):
        from quant.ui import runner
        monkeypatch.setattr(runner, "DEFAULT_CACHE_ROOT", tmp_path / "bars")
        dates = pd.bdate_range("2022-11-01", "2023-12-31")
        vix = pd.DataFrame({"DATE": dates.strftime("%m/%d/%Y"), "CLOSE": 18.})
        vix.loc[dates == "2023-03-01", "CLOSE"] = 36.
        vix.to_csv(tmp_path / "VIX_History.csv", index=False)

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

        ★ 这条**只钉"不同"，不钉方向**。方向不是一个可以从配置推出来的
        结论——见下一条。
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

        ★ 隐含前提：这只标的在 `2022-01-01` **已经上市**。离线合成行情的
        窗口从 2020-06-01 起，而最长上市延迟是 250 个交易日，所以到
        2022 年初必然已经在了。把窗口往前挪的话这条会先红。
        """
        code = CODES[0]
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

    def test_the_fill_mode_direction_is_not_an_invariant(self):
        """★ 留一条反例在案头：`legacy`（当日开盘价成交）**不是**永远更高。

        合成时代实测过的三行，方向并不一致：

        ==================  ==========  ==================  ================
        配置                 年化         legacy vs next_open
        ==================  ==========  ==================  ================
        买入持有 2022-01→06   —          legacy 更高
        momentum 2022-01→24  −7.16%      legacy **更低**（358k vs 838k）
        momentum 2023 全年    <0          legacy **更高**（1201k vs 931k）
        ==================  ==========  ==================  ================

        后两行**同样亏钱、方向相反**，所以方向既不由策略盈亏决定，也不是
        一个可靠的不变量——它取决于递延那一天价格往哪走。切到真实行情之后
        这一点只会更强（前复权价还会随除权改写）。

        所以这条**只钉"两者确实不同"**，方向交给上一条测试的成交日偏移量。
        谁要把"legacy 永远更高"写进回归基线，会先撞到这里。
        """
        def equity(fill):
            outcome = run(_spec("momentum", fill=fill))
            assert outcome.ok, outcome.failure
            return outcome.result.final_equity

        assert equity("next_open") != equity("legacy")

    def test_the_initial_cash_is_passed_through(self):
        outcome = run(_spec("momentum", initial_cash=500_000.0))
        assert outcome.ok
        assert outcome.result.initial_cash == 500_000.0


class TestBenchmark:
    """基准是最容易**静默消失**的东西——注意下面两条都在断言"它还在"。"""

    def test_the_benchmark_is_generated_and_attached(self):
        """★ 基准必须真的挂上去，而不是静默消失。

        真实源**不追加**基准（它是按需取数的，引擎来问哪只就取哪只），
        所以基准要靠引擎自己去问。一旦哪一环断了，`DataPortal` 会吞掉
        `NoDataError`、`_attach_benchmark` 打一行 `verbose=False` 时看不见
        的日志，然后返回一个**不带基准**的结果——界面上一字不报，阿尔法与
        贝塔静默变成 NaN。这条是唯一防线。
        """
        outcome = run(_spec("momentum", benchmark=DEFAULT_BENCHMARK))
        assert outcome.ok, outcome.failure
        assert outcome.result.benchmark is not None, "基准被静默吞掉了"

    def test_the_benchmark_is_normalised_to_one_at_its_first_valid_point(self):
        outcome = run(_spec("momentum"))
        assert outcome.ok
        valid = outcome.result.benchmark.dropna()
        assert valid.iloc[0] == pytest.approx(1.0)

    def test_relative_metrics_are_computed(self):
        """基准挂上去了还不够，相对指标得真的算出来（不是一片 NaN）。"""
        outcome = run(_spec("momentum"))
        assert outcome.ok
        assert outcome.metrics["beta"] == outcome.metrics["beta"]   # 不是 NaN

    def test_the_benchmark_reaches_back_before_the_backtest_starts(self):
        """基准在回测起点就已有数据，否则相对指标在起点附近全是 NaN，
        而图上也看不出所以然。

        离线行情的窗口比回测区间宽，所以这条成立的是"取数取够了"这件事。
        """
        outcome = run(_spec("momentum"))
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
        outcome = run(_spec("momentum", codes=("600519", "000001"),
                            benchmark="600519"))
        assert not outcome.ok
        assert outcome.result is None

        failure = outcome.failure
        assert failure is not None
        assert "基准" in failure.hint or "基准" in failure.detail
        assert "Traceback" not in failure.detail
        assert failure.traceback_text == "", "这是用户配置错误，不该带调用栈"

    def test_a_benchmark_with_no_data_becomes_a_notice_not_silence(
        self, monkeypatch, tmp_path
    ):
        """★ 基准在区间内**完全没有数据**时，必须出一条提示，而不是静默。

        离线合成行情里造不出"这个代码一分钱数据都没有"（`SyntheticSource`
        对窗口内的代码都给数据），所以这条**自己装一份只认一只标的的行情**，
        让基准落在它外面——这正是 `_post_run_notices` 里那条分支出现的场合。
        """
        from quant.data.cache import DiskBarCache
        from quant.data.sources import MemorySource
        from quant.ui import runner

        # 只有 600519 有数据；基准 510500 一根 bar 都没有。
        src = MemorySource.from_rows({
            "600519": [
                {"date": "2024-01-02", "open": 10.0, "high": 10.0,
                 "low": 10.0, "close": 10.0, "volume": 1000},
                {"date": "2024-01-03", "open": 10.0, "high": 10.1,
                 "low": 10.0, "close": 10.1, "volume": 1000},
            ],
        })
        # ★ root 必须是临时目录：默认值指向**用户真实的行情缓存目录**，
        # 那份两行的假 600519 会写进去，之后真的回测就会读到它。
        monkeypatch.setattr(
            runner, "real_cache", lambda: DiskBarCache(src, root=tmp_path / "bars")
        )

        outcome = run(_spec("momentum", codes=("600519",),
                            start="2024-01-02", end="2024-01-03",
                            benchmark="510500"))
        assert outcome.ok, outcome.failure
        assert outcome.result.benchmark is None
        assert any("基准" in n for n in outcome.notices), outcome.notices


class TestSourceConstruction:
    """源是**怎么造出来的**，以及什么配置该在**取数之前**被拦下来。

    界面只剩真实通道之后，这一层测的是：`build_source` 只此一条路径、
    构造期不联网、配置错误在这里就变成中文（而不是几十秒后一串前缀规则
    说明）。真正的取数在 `tests/test_data_web_source.py`（联网，
    `SOXA_LIVE=1` 才收集）和 `tests/test_data_cache.py`（离线，假上游）里。
    """

    def test_the_payload_version_makes_older_payloads_unreadable(self):
        """★ 删掉 `source` 与四个合成开关必须让**整批旧键作废**。

        只断言版本号是 3 是没牙的（改回 2 再改回来就绿了）。真正要钉住的是
        "v2 的载荷进不来"——v2 里带着 `source` 与四个开关，那是**另一套
        口径**；放它进来就会让一份按合成数据跑出来的缓存被当成真实行情的
        结果，而屏幕上看不出区别。
        """
        payload = _spec().to_payload()
        assert payload["v"] == CACHE_SCHEMA_VERSION == 3
        assert "source" not in payload
        for gone in ("with_gaps", "with_limits", "with_zero_volume",
                     "listing_jitter"):
            assert gone not in payload
        with pytest.raises(ConfigError, match="版本"):
            RunSpec.from_payload({**payload, "v": 2})

    @pytest.mark.parametrize("bad", ["沪深300ETF", "60051", "6005190", "", "600519.SH"])
    def test_a_code_the_real_channel_cannot_take_is_refused_up_front(self, bad):
        """中文简称 / 位数不对 / 带后缀 → 在**取数之前**拦住，并回显那个坏代码。

        通道自己报错的形状是一串前缀规则说明（`web_source._secid` 那三段），而且要等
        好几十秒网络往返之后才看得到。

        ★ 这里**没有** `sh600519`：带前缀的写法通道是认的（指数就得这么写，
        如 `sh000300`），把它当坏例子只会把一个合法输入拦下来。而 `600519.SH` 是另一种
        常见的尝试（万得等格式），通道不认。
        """
        outcome = run(_spec(codes=(bad,)))
        assert not outcome.ok
        assert bad in outcome.failure.detail

    def test_a_named_benchmark_is_refused_with_the_code_to_use(self):
        """`DEFAULT_BENCHMARK` 是中文简称，真实通道取不到——提示要说替代品。"""
        outcome = run(_spec(benchmark="中证500ETF"))
        assert not outcome.ok
        assert "中证500ETF" in outcome.failure.detail
        assert DEFAULT_BENCHMARK in outcome.failure.detail

    def test_an_empty_benchmark_is_allowed(self):
        """基准可以为空（不跑相对指标）——空字符串不该撞上格式校验。"""
        _preflight(_spec(benchmark=""))

    def test_build_source_wraps_the_channel_in_a_disk_cache(self, monkeypatch):
        """★ 源 = `DiskBarCache(FallbackSource([QstockSource, HttpQuoteSource]))`，
        **且构造时不联网**。

        换成 `_Channel`（一取数就抛）之后 `build_source` 仍然必须成功——
        缓存是惰性的，`get_bars` 才会碰到通道。构造期就联网的话，浏览页
        每渲染一次侧栏都会打一次网络，而用户什么都没点。

        ★ 顺序也在断言里：qstock 必须排在腾讯前面（`runner._channels` 那张
        表是**唯一**的通道优先级来源，排错了不会有任何症状，只会静默换源）。

        ★ 这条**不吃** `_offline_quotes` 那个替身（见 `_NEEDS_REAL_CACHE`）：
        它要验的正是 `real_cache()` 自己拼出来的东西，换成替身的话被测的
        就成了替身。
        """
        from quant.ui import runner

        monkeypatch.setattr(runner, "HttpQuoteSource", _Channel)
        source, notes = runner.build_source(_spec())

        assert isinstance(source, DiskBarCache)
        assert isinstance(source.upstream, FallbackSource)
        assert [type(inner) for inner in source.upstream.sources] == [QstockSource, _Channel]
        assert "前复权" in notes[0]

    def test_the_notes_name_the_last_closed_session(self):
        """截止日**必须**是"严格早于今天"的那一个，而且要写进说明里。

        今天（2026-09-13）是周日，所以最近已收盘交易日是**上周五 09-11**。
        写成"今天"的话，当天盘中那根没走完的 K 线会被当成收盘价喂给回测。
        """
        from quant.ui import runner

        _, notes = runner.build_source(_spec())
        target = latest_closed_session()
        assert target.date().isoformat() in notes[0]
        assert target < pd.Timestamp.today().normalize()

    def test_the_notes_say_where_the_bars_are_cached(self):
        """说明里要写清**缓存目录**：前复权价会随除权追溯改写，所以缓存
        只当天有效——用户遇到"数字和昨天不一样"时要能自己找回来。"""
        from quant.ui import runner

        source, notes = runner.build_source(_spec())
        assert str(source.root) in notes[1]
        assert "前复权" in notes[1]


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
        """抓"runner 里藏了全局状态 / 时间戳 / 没固定的随机种子"。

        ★ 这条保证的**范围**要说清：同一份行情、同一天里跑两次结果逐位相同。
        它**不是**"这个配置永远跑出这个数"——真实行情是前复权的，除权时历史
        价格会被追溯改写，跨天跑同一个配置本来就该得到不同的数字。
        （合成时代那句"同 seed 同结果"的保证，随合成数据一起没了。）
        """
        a = run(_spec("momentum"))
        b = run(_spec("momentum"))
        assert a.ok and b.ok
        assert_series_equal(a.result.equity, b.result.equity, check_exact=True)

    def test_metrics_describe_the_benchmarked_result_that_was_returned(self):
        """抓"忘了先挂基准再算指标"——那样相对指标会整块缺失。"""
        outcome = run(_spec("momentum"))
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

    这里刻意不把"调换 codes 顺序之后净值应当不变/变"当作判据。净值变不变
    取决于行情源怎么分配价格路径（离线替身按**代码**固定分配，真实通道按
    代码取数），那是行情源的性质，不是权重翻译的语义——拿它当断言，验的
    是替身。

    真正能验的是：**同一组 codes、把权重挪一个位置**，持仓必须跟着换人；
    以及**顺序变了而权重跟着代码走**时，钱仍然押在同一只标的上。
    """

    def _weights_columns(self, name, weights, codes=CODES):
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
            strategy="buy_and_hold", codes=CODES,
            params={"weights": {CODES[0]: 1.0}, "cycle": "monthly"},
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

        assert cols_first == [CODES[0]], "权重 [1.0, 0.0] 应当只持有第一只"
        assert cols_second == [CODES[1]], "权重 [0.0, 1.0] 应当只持有第二只"
        assert first.metrics["final_equity"] != second.metrics["final_equity"]

    def test_buy_and_hold_weights_are_matched_by_code(self):
        """BH 的 weights 是**按键**配的 dict，效果上应当与位置版本一致——
        但走的是另一条翻译路径（`_by_code_to_spec` 而不是 `_by_order_to_spec`）。
        """
        first, cols_first = self._weights_columns(
            "buy_and_hold", {CODES[0]: 1.0, CODES[1]: 0.0})
        second, cols_second = self._weights_columns(
            "buy_and_hold", {CODES[0]: 0.0, CODES[1]: 1.0})

        assert cols_first == [CODES[0]]
        assert cols_second == [CODES[1]]
        assert first.metrics["final_equity"] != second.metrics["final_equity"]

    def test_a_zero_weight_instrument_is_never_held(self):
        """权重为 0 的标的根本不该出现在持仓表里。

        （这条替代了原先"查 weights['000001'] 应当恒为 0"的写法——那个断言会
        `KeyError`，因为没成交过的标的压根没有列。列不存在比"有一列全是 0"
        更能说明问题。）
        """
        _, columns = self._weights_columns(
            "buy_and_hold", {CODES[0]: 1.0, CODES[1]: 0.0})
        assert CODES[1] not in columns

    def test_swapping_the_code_order_moves_the_money_not_the_labels(self):
        """把 codes 顺序掉个个儿、权重**跟着代码走**，持仓必须跟着代码走。

        这条钉的是 `_by_code_to_spec` 那条翻译：BH 的 weights 是按键配的，
        所以 `{"600519": 1.0}` 在 `("600519", "000001")` 和
        `("000001", "600519")` 两种顺序下都该押 600519。

        ★ 它**不**断言两次回测的数字不同——那是多余且易错的方向。真正
        要防的是"顺序变了钱押错人"。
        """
        forward, cols_forward = self._weights_columns(
            "buy_and_hold", {CODES[0]: 1.0, CODES[1]: 0.0})
        backward, cols_backward = self._weights_columns(
            "buy_and_hold", {CODES[0]: 1.0, CODES[1]: 0.0},
            codes=tuple(reversed(CODES)))

        assert cols_forward == [CODES[0]]
        assert cols_backward == [CODES[0]], "换了 codes 顺序就把权重押到了别的标的上"
        # 押的是同一只标的、同一个区间、同一份行情——净值必须**逐位相同**。
        # 这条是上面那句断言的加强版：列名一样还不够，钱也要一样。
        assert forward.metrics["final_equity"] == pytest.approx(
            backward.metrics["final_equity"], rel=1e-12)


class TestOutcomeHelpers:

    def test_check_lookup_returns_none_for_an_unknown_name(self):
        outcome = run(_spec("momentum"))
        assert outcome.check("不存在的检查") is None

    def test_notices_are_strings_so_the_outcome_stays_picklable(self):
        outcome = run(_spec("momentum"))
        assert outcome.ok
        assert all(isinstance(n, str) for n in outcome.notices)
        pickle.loads(pickle.dumps(outcome))
