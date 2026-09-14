"""界面冒烟测试。

## 这个文件**不提供任何保证**，要知道这件事

`importorskip("streamlit")` 是模块级的：streamlit 装不上时整个文件
永远绿着跳过。真正的保证在 `tests/test_ui_runner.py`（78 条，不依赖
streamlit）和 `tests/test_ui_schema.py`。

那这里测什么？测**接线**——`app.py` 把左侧面板、runner、views 串起来
的那几行。那是唯一没被其他测试覆盖的部分，也恰好是"单测全绿、一跑就崩"
最容易发生的地方（比如某个控件少了 `key`、`session_state` 的键拼错、
`st.pyplot` 拿到 None）。

## 两个坑

* **`AppTest.from_file` 默认 3 秒超时**。一次真实回测要几秒到几十秒，
  超时抛的是 `TimeoutError`，看起来和"app 崩了"一模一样。所以显式传
  `default_timeout`。
* **每次 `at.run()` 都是完整重跑脚本**，而回测结果缓存在
  `st.cache_data` 里。同一个 `AppTest` 实例里连点两次运行是快的；
  但不同测试之间不共享缓存，所以每个用例都真跑一次。
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

st = pytest.importorskip("streamlit", reason="UI 是可选依赖，见 requirements-ui.txt")
from streamlit.testing.v1 import AppTest   # noqa: E402

from quant.analytics import summary as _summary  # noqa: E402
from quant.ui import keys, views            # noqa: E402
from quant.ui.presets import REAL_CODE_PRESETS  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "quant" / "ui" / "app.py")

#: 一次真实回测远超默认的 3 秒。
TIMEOUT = 180


def _app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=TIMEOUT)


def _run_button(at: AppTest):
    """按 key 取运行按钮。

    绝不用 `at.button[0]`：按钮的下标会随渲染分支变化（比如失败时
    多出一个展开器里的按钮），而按下标取会取到别的控件——测试于是
    在测一件别的事，而且**不会报错**。
    """
    matches = [b for b in at.button if b.key == "q_run"]
    assert len(matches) == 1, f"应当恰好有一个运行按钮，实际 {[b.key for b in at.button]}"
    return matches[0]


def _two_cell_sweep() -> AppTest:
    """切到扫描模式、把网格缩到 2 格的界面。

    ★ 两格是刻意的：一格约 1.3 秒，默认网格（`days` 5 个点 × `cycle` 3 个点
    = 15 格）会让每个用例多等 20 秒，而这里要验的是**接线**，不是网格大小。

    每次调用都新建 `AppTest`——`st.cache_data` 不跨实例共享，所以每个用例
    都真跑一遍。
    """
    at = _app().run()
    at.selectbox(key="q_strategy").select("momentum").run()
    at.radio(key="q_mode").set_value("参数扫描").run()
    at.text_input(key=keys.sweep_values_key("days")).set_value("5, 10").run()
    at.multiselect(key=keys.sweep_values_key("cycle")).set_value(["daily"]).run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


class TestStartup:

    def test_the_app_starts_without_raising(self):
        at = _app().run()
        assert not at.exception, [str(e) for e in at.exception]

    def test_first_screen_shows_no_result(self):
        """首屏应当是"还没跑"，不是一张空白的指标表。"""
        at = _app().run()
        assert not at.metric
        assert at.info or at.markdown

    def test_the_sidebar_is_populated(self):
        """左侧面板的控件都在——少一个就说明 render_sidebar 中途抛了，
        而 Streamlit 会安静地渲染出半张面板。"""
        at = _app().run()
        assert at.selectbox(key="q_strategy")
        assert at.text_input(key=keys.REAL_CODES)
        assert at.number_input(key="q_cash")

    def test_the_run_button_is_enabled_with_defaults(self):
        """默认配置必须能跑——用户打开就该能直接点。"""
        at = _app().run()
        assert not _run_button(at).disabled
        assert not at.warning


class TestRunning:

    def test_pressing_run_produces_metrics_and_figures(self):
        at = _app().run()
        _run_button(at).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert not at.error, [e.value for e in at.error]
        assert len(at.metric) >= 4, f"只渲染出 {len(at.metric)} 个指标卡"
        assert at.session_state["q_outcome"].ok

    def test_no_nan_reaches_a_metric_card(self):
        """★ 指标卡上不能出现 `nan`。

        区间太短时 `sharpe` 是 NaN。直接 `f"{value}"` 的话卡片上会大大地
        写一个 **nan**，而它想说的是"算不出来"。`format_value` 把它变成「—」。
        """
        at = _app().run()
        _run_button(at).click().run()

        rendered = " ".join(str(m.value) for m in at.metric)
        assert "nan" not in rendered.lower(), rendered

    def test_changing_a_parameter_changes_the_result(self):
        """★ 改了参数再跑，结果必须真的变。

        这条挡的是"控件画出来了、值也传下去了，但没接到 runner 上"
        ——那种情况下界面完全正常，只是不管怎么调都是同一个结果。
        """
        at = _app().run()
        _run_button(at).click().run()
        first = at.session_state["q_outcome"].result.final_equity

        at.selectbox(key="q_strategy").select("diversification").run()
        _run_button(at).click().run()
        second = at.session_state["q_outcome"].result.final_equity

        assert first != second, "换了策略，净值一模一样"

    def test_stale_config_shows_a_warning_before_rerunning(self):
        """★ 改了配置但没点运行 → 顶上要有"这是旧结果"的警示。

        这是最容易让用户误解的状态：改完参数看右边的旧数字，
        以为改动生效了（照着错数字调参），或者以为没生效（反复点运行）。
        """
        at = _app().run()
        _run_button(at).click().run()
        assert not at.warning

        at.selectbox(key="q_strategy").select("diversification").run()
        assert any("上一次运行" in w.value for w in at.warning), \
            [w.value for w in at.warning]


class TestNoDeprecationNoise:
    """★ Streamlit 的废弃告警**只往 stderr 打**，界面上看不见、测试也不红。

    实测：`use_container_width=True` 在 1.63 上仍然能用，但每次渲染都吐一条
    "will be removed after 2025-12-31"——而今天是 2026-09，早就过期了。
    十几条告警把真正的报错淹在中间，等于把 stderr 变成不可读的。

    这条测试把它变成可见的：跑一次完整渲染，断言没往 stderr 写废弃告警。
    """

    def test_a_full_run_writes_no_deprecation_warning(self, capsys):
        at = _app().run()
        _run_button(at).click().run()
        assert not at.exception

        stderr = capsys.readouterr().err
        # `missing ScriptRunContext` 是 AppTest 在裸模式下必然出现的噪声，
        # 与应用无关，排除掉。
        noise = [
            line for line in stderr.splitlines()
            if "ScriptRunContext" not in line and "will be removed" in line
        ]
        assert not noise, f"渲染时打出了废弃告警：{noise[:3]}"


class TestFailureRendering:
    """`views.render_failure` 在 app 里**走不到**——校验和前置检查把
    所有已知的失败都挡在前面了（这是好事）。但它是错误路径的最后一道
    门面，必须单独测：它坏了没人会发现，因为正常用不出现。

    办法是写一个一次性的小脚本直接调它。用 `AppTest.from_function` 不行：
    那会把函数的**源码**重新执行一遍，闭包里的 `outcome` 不存在。
    """

    _SCRIPT = """
import sys
from pathlib import Path

# 入口脚本必须自己接上仓库根——与 quant/ui/app.py 同样的理由。
_ROOT = Path({root!r})
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from quant.ui import runner, views

if {strategy!r} == "__framework_bug__":
    # 直接构造"框架 bug"形状的失败：`is_framework_bug` 的判据是
    # `traceback_text` 非空。真跑出一个引擎断言失败很难，而这条分支
    # 恰恰只在真出 bug 时才走，等于永远没人测。
    outcome = runner.RunOutcome(
        spec=runner.RunSpec(strategy="momentum", codes=("600519",), params={{}}),
        result=None, metrics={{}}, checks=(),
        failure=runner.RunFailure(
            stage="运行回测", title="引擎内部断言失败",
            detail="净值恒等式不成立", hint="这是框架 bug，请附上调用栈反馈",
            traceback_text="Traceback (most recent call last):\\n  ...\\nAssertionError",
        ),
        notices=(),
    )
else:
    outcome = runner.run(runner.RunSpec(
        strategy={strategy!r}, codes=("600519",), params={{}},
    ))
    assert not outcome.ok, "这个配置本意就是要失败的"
views.render_failure(outcome)
"""

    def _render_failure(self, tmp_path: Path, strategy: str) -> AppTest:
        script = tmp_path / "failure_probe.py"
        script.write_text(
            self._SCRIPT.format(
                root=str(Path(__file__).resolve().parent.parent), strategy=strategy,
            ),
            encoding="utf-8",
        )
        return AppTest.from_file(str(script), default_timeout=TIMEOUT).run()

    def test_a_user_error_is_chinese_and_carries_no_traceback(self, tmp_path):
        """未知策略 → 说人话、给改法、**不给调用栈**。"""
        at = self._render_failure(tmp_path, "no_such_strategy")

        assert not at.exception, [str(e) for e in at.exception]
        assert at.error, "应当有错误卡片"
        body = " ".join([e.value for e in at.error] + [m.value for m in at.markdown])
        assert "Traceback" not in body
        assert at.info, "必须告诉用户该怎么办"
        assert not at.code, "预期内的错误不该展开调用栈"

    def test_the_stage_is_named_so_the_user_knows_where_it_broke(self, tmp_path):
        at = self._render_failure(tmp_path, "no_such_strategy")
        assert any("构造策略" in e.value for e in at.error), [e.value for e in at.error]

    def test_a_framework_bug_looks_obviously_different_from_a_user_error(self, tmp_path):
        """★ 两种失败的措辞必须**一眼能分开**。

        否则用户会对着一个框架 bug 反复改自己的配置——而问题在代码里，
        怎么改都没用。所以框架 bug：明说"不是你配错了"、并且**给出调用栈**。
        """
        at = self._render_failure(tmp_path, "__framework_bug__")

        assert not at.exception, [str(e) for e in at.exception]
        assert any("不是你配错了" in e.value for e in at.error), \
            [e.value for e in at.error]
        # 用户错误不给调用栈，框架 bug 必须给。
        assert at.code, "框架 bug 应当展开调用栈供反馈"
        assert "Traceback" in " ".join(c.value for c in at.code)


class TestValidationGates:

    def test_a_bad_lookback_cannot_even_be_entered(self):
        """★ `days=1` 在界面上**根本输不进去**——比"输进去再报错"更早一道。

        计划里写的是"填 1 → 按钮变灰 + 中文提示"。实测发现真实行为更好：
        控件带 `min_value=2`（来自 `ParamSpec.minimum`），Streamlit 对越界的
        `set_value` 是**直接拒绝**——值原地不动，不报错、不提示。

        所以这里断言的是"值上不去/下不来"，而不是"按钮变灰"。计划里那条
        验收项在界面上无法复现，这是**超预期**，不是缺陷：无效状态不可达，
        比可达但被拦下更安全。

        代价是范围限制**没有解释**（用户想输 1 只会看到它跳回 20）。
        规则的中文说明在 `ParamSpec.help` 里（悬停可见），而
        `validate_params` 那条校验仍在——它服务于绕过界面的调用方，
        由 `tests/test_ui_schema.py` 覆盖。
        """
        at = _app().run()
        at.selectbox(key="q_strategy").select("momentum").run()

        widget = at.number_input(key="q_momentum_days")
        assert widget.min == 2          # 下限来自 schema，不是控件里手写的

        widget.set_value(1).run()
        assert at.number_input(key="q_momentum_days").value >= 2, "越界的值被接受了"
        assert not at.exception, "越界输入不该产生异常"
        assert not at.error

    def test_the_schema_still_rejects_a_bad_lookback_for_non_ui_callers(self):
        """控件挡住的是界面这条路；校验本身不能因此被删掉。

        缓存里的旧 `RunSpec`、以后可能加的"分享配置链接"、以及脚本里
        直接调 `validate_params` 的地方，都不经过那个控件。
        """
        from quant.ui.schema import validate_params

        errors = validate_params(
            "momentum",
            {"days": 1, "cycle": "daily", "hold_cash_when_negative": True},
            ["沪深300ETF"],
        )
        assert errors and "至少 2" in errors[0]

    def test_empty_codes_disables_the_button(self):
        at = _app().run()
        at.text_input(key=keys.REAL_CODES).set_value("").run()

        assert _run_button(at).disabled
        assert any("标的" in w.value for w in at.warning)
        assert not at.exception

    def test_oversized_diversification_weights_are_rejected_with_the_cash_hint(self):
        """DIV 的权重和 > 1 要拦下来，并说清楚"余额自动留现金"。"""
        at = _app().run()
        at.selectbox(key="q_strategy").select("diversification").run()

        # 三个标的的默认权重各 1/3，把第一个拉到 5.0 就超了。
        first = REAL_CODE_PRESETS[0]
        widget = at.number_input(key=keys.weight_key("diversification", "weights", first))
        widget.set_value(5.0).run()

        assert _run_button(at).disabled
        assert any("超过 100%" in w.value for w in at.warning), [w.value for w in at.warning]
        assert any("现金" in w.value for w in at.warning)
        assert not at.exception

    def test_switching_strategy_does_not_inherit_the_old_weight_value(self):
        """★ 权重控件的 key 里必须有策略名。

        从 `buy_and_hold`（默认 1.0/只）切到 `diversification`
        （默认 1/N）时，如果两者共用同一个 key，Streamlit 会复用
        `session_state` 里的 1.0——而 DIV **不归一化**，一渲染出来就是
        `sum = 3 > 1`，用户还没动手就看见一片红。

        这里断言：切过去之后按钮**没有**因为"超过 100%"而被禁用。
        """
        at = _app().run()
        at.selectbox(key="q_strategy").select("buy_and_hold").run()
        assert not _run_button(at).disabled

        at.selectbox(key="q_strategy").select("diversification").run()

        assert not _run_button(at).disabled, \
            [w.value for w in at.warning]
        assert not any("超过 100%" in w.value for w in at.warning)

    def test_a_benchmark_that_is_also_traded_is_refused_with_a_reason(self):
        """★ 基准不能同时是策略交易的标的——引擎会抛 `ConfigError`。

        侧栏**不**预先拦这一条：基准是个自由文本框，而"哪些是标的"由上面
        那个代码框决定，两边同时改的时候预先拦会打架。所以这是**运行期**的
        一堵墙——用户点下去，看到的必须是一句说得清的话，不是一个 traceback。
        """
        at = _app().run()
        at.text_input(key=keys.REAL_BENCHMARK).set_value(REAL_CODE_PRESETS[0]).run()
        _run_button(at).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        body = " ".join(e.value for e in at.error) + " ".join(
            m.value for m in at.markdown)
        assert "基准" in body and "标的" in body, body[:300]


class TestSweepMode:

    def _sweep(self) -> AppTest:
        """开一个 `momentum` + 参数扫描模式的会话。

        ★ **必须显式选策略。** 默认策略是 `buy_and_hold`（它是注册表里的
        第一个），而它一个策略参数都没有——两轴只会落在三个全局开关上，
        `days` 那类轴根本不存在。

        选 `momentum` 是因为它的前两个轴是 `days`（文本框）与 `cycle`
        （多选）：**控件类型不同**，这正是最容易出事的那种组合。
        """
        at = _app().run()
        at.selectbox(key="q_strategy").select("momentum").run()
        at.radio(key="q_mode").set_value("参数扫描").run()
        return at

    def test_switching_to_sweep_renders_the_axis_controls(self):
        at = self._sweep()
        assert not at.exception, [str(e) for e in at.exception]
        assert at.selectbox(key="q_sweep_axis_y")
        assert at.selectbox(key="q_sweep_axis_x")

    def test_the_parameter_widgets_survive_into_sweep_mode(self):
        """★ 参数控件在两种模式下都必须渲染。

        它们同时是扫描的**基准配置**（扫描是在这份配置上逐维改值），
        而且「载入」要把某一格的参数写回这些 key——控件不渲染，key 就
        不存在，载入会**静默**失效。
        """
        at = self._sweep()
        assert at.number_input(key="q_momentum_days")
        assert at.selectbox(key="q_momentum_cycle")
        assert at.checkbox(key="q_momentum_hold_cash_when_negative")

    def test_the_two_axes_get_separate_value_editors(self):
        """★ 两个轴的取值编辑器不能共用一个 key。

        共用的话同一轮里会出现两个同 key 的控件，Streamlit 直接抛
        `StreamlitDuplicateElementKey`——**整个页面白屏**，而这里只是
        "填取值"这么一个不起眼的地方。
        """
        at = self._sweep()
        keys_seen = [w.key for w in at.text_input] + [w.key for w in at.multiselect]
        assert keys_seen.count("q_sweep_values_days") == 1
        assert keys_seen.count("q_sweep_values_cycle") == 1
        assert len(keys_seen) == len(set(keys_seen)), keys_seen

    def test_the_same_axis_twice_is_a_chinese_warning_not_a_crash(self):
        at = self._sweep()
        at.selectbox(key="q_sweep_axis_x").set_value("days").run()

        assert not at.exception, [str(e) for e in at.exception]
        assert any("对角线" in w.value for w in at.warning), \
            [w.value for w in at.warning]
        assert _run_button(at).disabled

    def test_too_many_cells_disables_run_with_a_chinese_message(self):
        """★ 70 格必须是"中文提示 + 按钮禁用"，不是 traceback。

        超过上限时 `expand` 抛 `ConfigError`，而它是在**运行途中**发生的
        ——所以校验必须提前到侧栏，否则用户点了运行才看到一屏红色异常。
        """
        at = self._sweep()
        too_many = ", ".join(str(i) for i in range(2, 26))     # 24 个取值
        at.text_input(key="q_sweep_values_days").set_value(too_many).run()

        assert not at.exception, [str(e) for e in at.exception]
        assert any("格" in w.value and "上限" in w.value for w in at.warning), \
            [w.value for w in at.warning]
        assert _run_button(at).disabled

    def test_shrinking_the_grid_re_enables_run(self):
        """★ 校验不能是单向的。

        用户把格数改小之后按钮必须自己恢复——否则他会以为"改坏了"，
        然后刷新整页，丢掉之前跑出来的结果。
        """
        at = self._sweep()
        at.text_input(key="q_sweep_values_days").set_value(
            ", ".join(str(i) for i in range(2, 26))).run()
        assert _run_button(at).disabled

        at.text_input(key="q_sweep_values_days").set_value("5, 10, 20").run()

        assert not at.exception, [str(e) for e in at.exception]
        assert not _run_button(at).disabled, [w.value for w in at.warning]

    def test_a_non_integer_says_which_piece_is_wrong(self):
        at = self._sweep()
        at.text_input(key="q_sweep_values_days").set_value("5, abc").run()
        assert not at.exception, [str(e) for e in at.exception]
        assert any("abc" in w.value for w in at.warning)

    def test_the_seed_axis_is_not_offered_at_all(self):
        """★ `seed` 不再是一个可扫的轴，因为它扫了**什么都没变**。

        它曾经是第三个全局轴，还配过一句"换种子 ≠ 稳健性检验"的提示。界面
        只剩真实行情之后，真实行情根本不看 `seed`——那一轴上的每一格跑的
        是同一份数据、同一组结果。热力图上是一整片同色，看着像"结论非常
        稳健"，其实一个假设都没被检验过。这种轴比没有轴更坏，所以整条删了。

        ★ 断言的是"没有任何一个轴的名字里带种子"，不是去匹配中文标签的
        具体措辞——文案改了不该让这条红。
        """
        at = self._sweep()

        assert not at.exception, [str(e) for e in at.exception]
        for key in ("q_sweep_axis_y", "q_sweep_axis_x"):
            options = at.selectbox(key=key).options
            assert options, key
            assert not any("种子" in label for label in options), (key, options)

    def test_buy_and_hold_still_has_something_to_sweep(self):
        """★ 用户选"扫描维度含全局开关"的直接理由。

        `buy_and_hold` 的策略参数只有一个 N 维的 `weights`（不可扫），
        只扫策略参数的话这个策略在界面上是**空的**。它必须还剩全局轴。
        """
        at = _app().run()
        at.selectbox(key="q_strategy").select("buy_and_hold").run()
        at.radio(key="q_mode").set_value("参数扫描").run()

        assert not at.exception, [str(e) for e in at.exception]

        # `AppTest` 的 `.options` 给的是 `format_func` **渲染后**的文本
        # （`.select()`/`.set_value()` 收的却是原始值，两边不一致）。
        # 所以这里断言的是"每个可选轴都是全局开关"这个**性质**，
        # 而不是去匹配具体的中文标签——标签改了不该让这条测试红。
        options = at.selectbox(key="q_sweep_axis_y").options
        assert len(options) == 2, options
        assert all("全局开关" in label for label in options), options
        assert not any("权重" in label for label in options), options
        assert not _run_button(at).disabled, [w.value for w in at.warning]

    def test_a_numeric_axis_keeps_the_user_typed_values(self):
        """★ 取值是**用户敲的字符串**，不能被解析结果覆盖。

        每次重跑都把 `"5,10,20"` 换回 `"5, 10, 20"` 的话，用户打字打到
        一半就会被格式化掉——而且光标位置会跳。
        """
        at = self._sweep()
        at.text_input(key="q_sweep_values_days").set_value("7,3,3,11").run()

        assert at.text_input(key="q_sweep_values_days").value == "7,3,3,11"
        assert not at.exception, [str(e) for e in at.exception]


class TestSweepRunAndLoad:
    """扫描真跑一遍 + 行选载入。**这两条是本功能唯一没被别处覆盖的部分。**

    每次只扫 2 格（`days` 取两个值 × `cycle` 取一个值）——一格约 1.3 秒，
    15 格的默认网格会让这个文件跑上一分钟，而这里要验的是**接线**，
    不是网格大小。
    """

    def test_running_a_sweep_produces_a_heatmap(self):
        at = _two_cell_sweep()
        _run_button(at).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.session_state["q_sweep_result"] is not None
        assert len(at.session_state["q_sweep_result"].cells) == 2
        # 热力图 + colorbar 是 `st.pyplot` 的内容，这里只能确认渲染没抛。
        assert not at.error

    def test_the_in_sample_warning_is_a_warning_not_a_footnote(self):
        """★ 「样本内」这句话必须以**警示条**出现，不能降级成一行小字。

        放成 `st.caption` 它就是一句免责声明，放成 `st.warning` 才拦得住
        "照着最高格调参数"这个动作——而那正是这个功能最容易被误用的地方。

        （它和数字的**先后**由 `test_the_warning_is_emitted_before_the_numbers`
        单独钉，因为 AppTest 看不见跨类型的渲染顺序。）
        """
        at = _two_cell_sweep()
        _run_button(at).click().run()

        warnings = [w.value for w in at.warning]
        assert any("样本内" in w for w in warnings), warnings
        captions = " ".join(c.value for c in at.caption)
        assert "样本内最优" not in captions, "警示被降级成了 caption"

    def test_clicking_a_row_loads_that_cell_in_a_single_click(self):
        """★ 行选载入的端到端。这条测试覆盖的东西**没有别处覆盖**。

        四个要点，每一个都曾经是"不报错但功能坏掉"的候选：

        1. `session_state[SWEEP_TABLE]` 注入选中行能驱动应用读到它；
        2. 载入**当轮生效**（靠 `st.rerun()`；少了它要点两次）；
        3. 模式自动切回单次回测；
        4. 参数控件的值 == 那一格的取值。
        """
        at = _two_cell_sweep()
        _run_button(at).click().run()
        assert at.radio(key="q_mode").value == "参数扫描"

        # 第 1 行 = `days` 的第二个取值（10）那一格。
        at.session_state["q_sweep_table"] = {"selection": {"rows": [1], "columns": []}}
        at.run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.radio(key="q_mode").value == "单次回测", "载入后应当切回单次回测"
        assert at.number_input(key="q_momentum_days").value == 10

    def test_the_first_row_loads_the_first_cells_value(self):
        """行序必须和网格序一致——否则载入的是**另一格**，而界面上看不出来。"""
        at = _two_cell_sweep()
        _run_button(at).click().run()

        at.session_state["q_sweep_table"] = {"selection": {"rows": [0], "columns": []}}
        at.run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.number_input(key="q_momentum_days").value == 5

    def test_every_loaded_widget_actually_holds_the_value(self):
        """★ 控件必须**真的持有**写进去的值——不是"看着像动了"。

        这条是本功能唯一能挡住的一类故障：控件认的词汇和 `params` 的词汇
        不一致时，Streamlit 找不到那个值就**静默退回第一项**。曾经真的这样：
        `cycle` 下拉框的 `options` 是中文标签，`values_for_load` 写 `"daily"`
        进去，于是载入后跑的是「仅首日建仓（不调仓）」——参数控件确实变了
        （退回了第一项），没有异常、没有告警，只有数字悄悄不对。

        所以这里逐个读控件**持有**的值，和那一格的参数直接比。
        """
        at = _two_cell_sweep()
        _run_button(at).click().run()
        cell = at.session_state["q_sweep_result"].cells[1]

        at.session_state["q_sweep_table"] = {"selection": {"rows": [1], "columns": []}}
        at.run()

        assert not at.exception, [str(e) for e in at.exception]
        widgets = {
            "days": at.number_input(key="q_momentum_days").value,
            "cycle": at.selectbox(key="q_momentum_cycle").value,
            "hold_cash_when_negative":
                at.checkbox(key="q_momentum_hold_cash_when_negative").value,
        }
        assert widgets == cell.spec.params, (
            f"控件持有的是 {widgets}，那一格的参数是 {cell.spec.params}"
        )

    def test_a_field_axis_loads_into_its_own_widget_too(self):
        """★ 全局开关那一侧的同一条：`cost_preset` 载入后必须落在成本控件上。

        参数轴和全局轴走两条完全不同的路（`params` / `RunSpec` 字段），
        词汇不一致的故障在两边长得一样，所以两边都要真的读一次控件——
        "读代码看是一致的"正是 `daily` / 「每日」那次漏掉的地方。
        """
        at = _app().run()
        at.selectbox(key="q_strategy").select("momentum").run()
        at.radio(key="q_mode").set_value("参数扫描").run()
        at.selectbox(key=keys.SWEEP_AXIS_Y).set_value("cost_preset").run()
        at.multiselect(key=keys.sweep_values_key("cost_preset")).set_value(
            ["realistic", "zero"]).run()
        at.multiselect(key=keys.sweep_values_key("cycle")).set_value(["daily"]).run()
        _run_button(at).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        cell = at.session_state["q_sweep_result"].cells[1]

        at.session_state["q_sweep_table"] = {"selection": {"rows": [1], "columns": []}}
        at.run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.radio(key="q_cost").value == cell.spec.cost_preset
        assert at.radio(key="q_mode").value == "单次回测"

    def test_loading_does_not_raise_widget_already_instantiated(self):
        """★ 直接写控件键会抛 `StreamlitWidgetAlreadyInstantiatedError`。

        行选发生在 `render_sidebar()` **之后**，那时参数控件已经实例化了。
        所以必须走「非控件键 + rerun」那条路——抛出来的话载入整个不可用，
        而错误信息只会出现在 Streamlit 自己的异常面板里。
        """
        at = _two_cell_sweep()
        _run_button(at).click().run()
        at.session_state["q_sweep_table"] = {"selection": {"rows": [0], "columns": []}}
        at.run()

        assert not at.exception, [str(e) for e in at.exception]

    def test_the_loaded_result_matches_the_cell_it_came_from(self):
        """★ 载入之后跑一次，指标必须和热力图那一格**对得上**。

        这是"载入的到底是哪一格"的最终判据。上面几条只验了参数控件的值，
        而参数对了、映射错了（比如 row/col 反了）在界面上一样看不出。
        """
        at = _two_cell_sweep()
        _run_button(at).click().run()
        cells = at.session_state["q_sweep_result"].cells

        at.session_state["q_sweep_table"] = {"selection": {"rows": [1], "columns": []}}
        at.run()
        _run_button(at).click().run()

        # 载入那一格自己跑出来的完整结果，和扫描里那一格的标量指标必须一致。
        scalar = at.session_state["q_outcome"].metrics
        assert scalar["total_return"] == pytest.approx(
            cells[1].outcome.metrics["total_return"], rel=1e-9
        )

    def test_a_sweep_writes_nothing_to_the_single_backtest_slots(self):
        """扫描跑完不能篡改单次回测那份结果——用户切回去还要看它。"""
        at = _two_cell_sweep()
        at.radio(key="q_mode").set_value("单次回测").run()
        _run_button(at).click().run()
        before = at.session_state["q_outcome"]

        at.radio(key="q_mode").set_value("参数扫描").run()
        _run_button(at).click().run()

        assert at.session_state["q_outcome"] is before


def test_the_warning_is_emitted_before_the_numbers():
    """★ 「警示在数字**之前**」是硬约束，而 AppTest **看不见跨类型顺序**。

    实测：`at.main.children` 只有一个占位元素——AppTest 按**类型**聚合元素
    （`at.warning` / `at.dataframe` / …），拿不到全局渲染序。所以这条只能查
    **源头**：决定顺序的就是 `views.render_sweep` 里各次调用的先后。

    为什么值得单独钉：把警示挪到数字之后是最容易"顺手"犯的错（看起来更
    整洁），而它一旦发生界面上完全正常——那句话就从**拦阻**降级成了
    免责声明，而这个功能最危险的用法正是"照着最高格调参数"。
    """
    source = inspect.getsource(views.render_sweep)
    warning_at = source.index("st.warning(")
    numbers_at = min(
        source.index("_render_heatmap("), source.index("_render_sweep_table(")
    )
    assert warning_at < numbers_at, "「样本内最优」那句被挪到数字后面了"


#: 与 `TestNoDeprecationNoise` 同一个排除理由：裸模式下必然出现，与应用无关。
_NOISE_MARKERS = ("will be removed", "was created with a default value")


@pytest.fixture
def conflict_warning_armed():
    """★ 那条 `session_state` 冲突告警**每进程只打一次**，必须先把名额还回来。

    `streamlit/elements/lib/policies.py::check_session_state_rules` 用一个
    模块级全局 `_shown_default_value_warning` 去重（源码在上面那行附近）。
    不清掉它，这条测试就变成"谁先跑谁烧掉名额"——本用例**永远**看不到那行
    告警，于是无论 `_initial` 守卫在不在它都是绿的，也就是**恒真**。

    直接改那个私有全局是刻意的：它一旦被改名，这里会抛 `AttributeError`
    **报错**而不是静默通过。本项目里"看起来在检查、其实不会红"的测试
    比没有还糟——它会把"没人验过"伪装成"验过了"。
    """
    from streamlit.elements.lib import policies
    policies._shown_default_value_warning = False
    yield


def _stderr_noise(capsys) -> list[str]:
    stderr = capsys.readouterr().err
    return [
        line for line in stderr.splitlines()
        if "ScriptRunContext" not in line
        and any(marker in line for marker in _NOISE_MARKERS)
    ]


class TestSweepModeNoNoise:
    """★ 扫描这条路径**连载入**全程都不许往 stderr 写噪声。

    单次回测那条路径有 `TestNoDeprecationNoise` 盯着；这里多出两类来源：

    * **废弃告警**（"will be removed"）——新增的控件是候选：`st.multiselect`
      的 `default`、`st.dataframe` 的 `on_select`、`st.button` 的 `width`。
    * **`session_state` 冲突告警**（"was created with a default value but also
      had its value set via the Session State API"）——「载入」会给每个参数
      控件写一次 `session_state`，而控件同时又传了 `value=`。`_initial`
      那几个守卫就是为了消掉它（实测 1 → 0 条）。

    两条都不致命，但正是本项目在意的那种"把 stderr 变成不可读的"：
    真正的报错会被十几条噪声淹掉。所以这里跑完整条「扫描 → 载入 → 再跑」
    的路径，然后检查 stderr。
    """

    def test_the_sweep_path_writes_no_warning_to_stderr(self, capsys):
        at = _app().run()
        at.selectbox(key="q_strategy").select("momentum").run()
        at.radio(key="q_mode").set_value("参数扫描").run()
        at.text_input(key=keys.sweep_values_key("days")).set_value("5, 10").run()
        at.multiselect(key=keys.sweep_values_key("cycle")).set_value(["daily"]).run()
        _run_button(at).click().run()
        assert not at.exception, [str(e) for e in at.exception]

        assert not _stderr_noise(capsys), "扫描这条路吐了噪声"

    def test_the_load_path_writes_no_session_state_conflict(
        self, capsys, conflict_warning_armed
    ):
        """★ 「载入」这条路是冲突告警的重灾区——一次载入写好几个控件键。

        而且它是**最不该有噪声**的地方：用户点一下载入，日志里多几条
        看不见的警告，而"载入没生效"这种真故障正好会被它们淹掉。
        """
        at = _two_cell_sweep()
        _run_button(at).click().run()

        at.session_state["q_sweep_table"] = {"selection": {"rows": [1], "columns": []}}
        at.run()
        _run_button(at).click().run()
        assert not at.exception, [str(e) for e in at.exception]

        noise = _stderr_noise(capsys)
        assert not noise, f"载入这条路吐了噪声：{noise[:3]}"

    def test_switching_back_and_forth_reuses_the_parameter_widgets(self):
        """★ 参数控件在两种模式下都存在，切来切去值要留住。

        载入的前提就是"参数控件的 key 在扫描模式下也存在"。如果它们在
        切模式时被销毁，用户扫完切回来会发现参数全变回默认值了。
        """
        at = _app().run()
        at.selectbox(key="q_strategy").select("momentum").run()
        at.number_input(key="q_momentum_days").set_value(7).run()

        at.radio(key="q_mode").set_value("参数扫描").run()
        assert at.number_input(key="q_momentum_days").value == 7

        at.radio(key="q_mode").set_value("单次回测").run()
        assert at.number_input(key="q_momentum_days").value == 7


class TestBrowseMode:
    """★ 第三个模式：数据浏览。

    这一页**不跑策略**——它把回测用的那份行情本身画出来（K 线 + 成交量 +
    缺口 / 涨跌停标记）。所以这里盯的不是图长什么样（那是
    `test_report_figures.py` 的活，标记的算法是 `test_ui_browse.py` 的活），
    而是**接线**：模式切得过去、控件还在、切回来状态不丢、出错了给一句话。

    ★ 整个类走**离线行情**（`conftest.offline_real`）：这一页画的是数据本身，
       不换源的话每条断言都在赌"今天腾讯通不通"、"今天这只标的有没有停牌"，
       而且整个文件会被几十秒的网络往返拖住。
    """

    @pytest.fixture(autouse=True)
    def _offline(self, offline_real):
        """把行情通道换成离线的。返回值用不到——`offline_real` 只做副作用。"""

    def _browse(self) -> AppTest:
        at = _app().run()
        at.radio(key="q_mode").set_value("数据浏览").run()
        return at

    def test_the_radio_offers_three_modes(self):
        at = _app().run()
        assert list(at.radio(key="q_mode").options) == [
            "单次回测", "参数扫描", "数据浏览"
        ]

    def test_browse_mode_draws_one_figure_and_raises_nothing(self):
        """★ `st.pyplot` 在 `AppTest` 里出现在 **`at.get("image")`**。

        写 `at.get("pyplot")` 取不到任何东西，于是断言恒绿——这是本项目
        实测过的坑（见计划文件第 16 条）。
        """
        at = self._browse()
        assert not at.exception, [str(e) for e in at.exception]
        assert len(at.get("image")) == 1

    def test_the_counts_line_is_always_printed(self):
        """★ 计数行**永远**打印，含 0。

        「数据缺口 0 天」和「那一行坏了」在屏幕上必须能区分开。
        """
        line = _counts_line(self._browse())
        assert line.startswith("区间内")
        for word in ("数据缺口", "一字板", "开盘贴板", "零成交"):
            assert word in line, line

    def test_the_figure_title_carries_the_code_and_the_window(self):
        """★ 标题**必须带标的代码**。

        `selectbox` 在当前值不在选项集里时会**静默退回第一项**（实测），
        用户取消勾选正在浏览的那只标的之后，图会变成另一只而没有任何提示。
        标题是唯一能让人看见"现在画的是哪一只"的地方。

        这条**绕过 AppTest 直接调适配器**：标题在 matplotlib 的 `Figure` 里，
        从 `AppTest` 那一侧看不见（它只看得见"有一张图"）。
        """
        from quant.ui.browse import build_browse
        from quant.ui.runner import RunSpec

        code = REAL_CODE_PRESETS[0]
        spec = RunSpec(
            strategy="buy_and_hold", codes=(code,),
            params={"weights": {code: 1.0}},
            start="2022-01-01", end="2022-06-30", benchmark=None,
        )
        data = build_browse(spec, code)
        title = views._kline_figure(data).axes[0].get_title()

        assert code in title, title
        assert f"{data.start:%Y-%m-%d}" in title
        assert f"{data.end:%Y-%m-%d}" in title

    def test_the_run_button_is_gone_but_the_parameter_widgets_remain(self):
        """★ 藏掉的是**按钮**，不是控件。

        按钮没有状态，藏掉不丢任何东西；而参数控件一旦不渲染，它们的
        key 就会被 Streamlit 清理，切回单次回测时**静默重置**成默认值。
        所以这里同时断言"没有运行按钮"和"那一组控件仍在"。
        """
        at = self._browse()
        assert not [b for b in at.button if b.key == "q_run"]
        assert at.selectbox(key=keys.STRATEGY)
        assert at.radio(key=keys.COST)
        assert at.radio(key=keys.FILL)
        assert at.number_input(key=keys.weight_key("buy_and_hold", "weights",
                                                  REAL_CODE_PRESETS[0]))

    def test_the_strategy_and_parameters_survive_a_browse_round_trip(self):
        """★ 去浏览一趟再回来，策略与参数还在。

        ★ **非空性**：把 `widgets._backtest_container` 临时改成
        `if mode != MODE_BROWSE` 不渲染（而不是折进 expander），这条会立刻
        变红——这正是它要防的那种"看着没坏、值悄悄没了"。
        """
        at = _app().run()
        at.selectbox(key="q_strategy").select("momentum").run()
        at.number_input(key="q_momentum_days").set_value(7).run()

        at.radio(key="q_mode").set_value("数据浏览").run()
        assert not at.exception, [str(e) for e in at.exception]
        assert at.number_input(key="q_momentum_days").value == 7

        at.radio(key="q_mode").set_value("单次回测").run()
        assert at.selectbox(key="q_strategy").value == "momentum"
        assert at.number_input(key="q_momentum_days").value == 7

    def test_a_backtest_result_survives_a_trip_to_the_browse_page(self):
        """切过去看一眼行情，不该把刚跑出来的净值丢掉。

        浏览页是**只读**的：它一个 `session_state` 都不写（除了那个控件键
        自己的值），所以 `OUTCOME` 原样留着。
        """
        at = _app().run()
        _run_button(at).click().run()
        assert at.session_state["q_outcome"].ok

        at.radio(key="q_mode").set_value("数据浏览").run()
        assert at.session_state["q_outcome"].ok

        at.radio(key="q_mode").set_value("单次回测").run()
        assert len(at.metric) >= 4

    def test_deselecting_the_browsed_code_falls_back_to_another(self):
        """★ 取消勾选**正在浏览**的那只标的。

        `selectbox` 会静默退回第一项（无异常、无提示），所以这里既断言
        "不崩、落到别的标的"，也断言**图与计数跟着换**——否则屏幕上会是
        "标题还是旧标的、画的是新标的"。
        """
        at = self._browse()
        first = at.session_state["q_browse_code"]
        before = _counts_line(at)

        remaining = [c for c in REAL_CODE_PRESETS if c != first]
        at.text_input(key=keys.REAL_CODES).set_value(", ".join(remaining)).run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.session_state["q_browse_code"] in remaining
        assert at.session_state["q_browse_code"] != first
        assert _counts_line(at) != before, "计数行没跟着换标的"
        assert len(at.get("image")) == 1

    def test_the_remembered_code_survives_a_trip_to_another_mode(self):
        """★ 切走再切回，还是刚才那一只。

        `q_browse_code` 是**控件键**：浏览页不渲染它时，Streamlit 会把它的
        key 清理掉，于是下次重建控件时会**静默回到第一项**（实测）。
        所以另存了一个非控件键 `BROWSE_TARGET` 当记忆。

        ★ 必须选**第二项**才有意义：第一项是默认值，即使记忆完全失效，
        断言也照样通过。
        """
        at = self._browse()
        first = at.session_state["q_browse_code"]
        # ★ 取**原始值**，不要取 `at.selectbox(...).options[1]`：`options` 里
        #   装的是 `format_func` **格式化之后**的标签（"代码（ETF · T+1…）"），
        #   而 `set_value` 会再对它套一次 `format_func` → 查不到 → `ValueError`。
        second = REAL_CODE_PRESETS[1]
        assert second != first
        at.selectbox(key=keys.BROWSE_CODE).set_value(second).run()
        assert at.session_state["q_browse_code"] == second
        counts = _counts_line(at)

        at.radio(key="q_mode").set_value("参数扫描").run()
        assert "q_browse_code" not in at.session_state

        at.radio(key="q_mode").set_value("数据浏览").run()
        assert at.session_state["q_browse_code"] == second, "记忆没起作用"
        assert _counts_line(at) == counts, "记忆起来了，但画的还是别的标的"

    def test_clearing_every_code_falls_back_to_the_benchmark(self):
        """★ 代码框清空、基准还在：浏览页画的是**基准**，不是空态。

        候选清单是「标的 + 基准」（`widgets._render_sidebar`），因为基准那份
        行情也值得看一眼。所以"清空代码框"并不等于"没有可浏览的标的"——
        这一页会继续画 `510500`，而且画得完全正常。

        ★ 这条是**行为**断言，不是接线断言：没有它的话，哪天有人把候选
        清单缩成"只有标的"，症状是清空代码框后突然变成一句话——而
        `test_clearing_every_code_and_the_benchmark_shows_the_empty_state`
        照样绿。
        """
        from quant.ui.presets import DEFAULT_BENCHMARK

        at = self._browse()
        at.text_input(key=keys.REAL_CODES).set_value("").run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.session_state["q_browse_code"] == DEFAULT_BENCHMARK
        assert len(at.get("image")) == 1

    def test_clearing_every_code_and_the_benchmark_shows_the_empty_state(self):
        """★ 候选一个都不剩时，浏览页给的是**一句话**，不是一张空图。

        ★ `at.session_state` **没有 `.get()`**（实测会 `AttributeError`），
        而控件不渲染时它的 key 会被 Streamlit 清掉、索引会 `KeyError`。
        所以这里用 `in` 判断，不取值。
        """
        at = self._browse()
        at.text_input(key=keys.REAL_CODES).set_value("").run()
        at.text_input(key=keys.REAL_BENCHMARK).set_value("").run()

        assert not at.exception, [str(e) for e in at.exception]
        assert "q_browse_code" not in at.session_state
        assert not at.get("image")
        assert any("标的" in info.value for info in at.info), \
            [i.value[:40] for i in at.info]

    def test_a_reversed_window_is_a_sentence_not_a_traceback(self):
        """★ 浏览模式**不走 `_preflight`**（它不需要策略参数）。

        所以 `start > end` 这条规则只剩 `build_browse` 里的 `check_window`
        兜着；少了它，用户看到的是一屏 traceback。
        """
        from datetime import date

        at = self._browse()
        at.date_input(key="q_start").set_value(date(2025, 1, 1)).run()
        at.date_input(key="q_end").set_value(date(2022, 1, 1)).run()

        assert not at.exception, [str(e) for e in at.exception]
        assert any("必须早于" in e.value for e in at.error), \
            [e.value[:60] for e in at.error]

    def test_the_rejection_table_and_the_chart_agree(self):
        """★ 跨页一致性：拒单表里那些"一字板"日子，浏览页必须也标出来。

        这条是真正把两个页面绑在一起的断言。**只要求单向包含**：浏览页会
        多标"生成器造了板、但标的自己的规则允许成交"的日子（合成器对所有
        标的都用 ±10%，而跨境 ETF 没有涨跌幅限制），那是故意的。
        """
        from quant.ui.browse import build_browse

        at = _app().run()
        at.selectbox(key="q_strategy").select("momentum").run()
        _run_button(at).click().run()
        assert not at.exception, [str(e) for e in at.exception]

        outcome = at.session_state["q_outcome"]
        result = outcome.result
        locked_fills = result.rejections[
            result.rejections["reason"].str.contains("一字")
        ]
        assert len(locked_fills) > 0, "这段区间上居然一笔一字板拒单都没有？"

        cached: dict = {}
        for _, row in locked_fills.iterrows():
            code = row["code"]
            if code not in cached:
                cached[code] = build_browse(outcome.spec, code)
            assert row["date"] in cached[code].locked, \
                f"{code} {row['date']:%Y-%m-%d} 在拒单表里，却没被标出来"

    def test_the_browse_path_writes_no_warning_to_stderr(self, capsys):
        at = self._browse()
        assert not at.exception, [str(e) for e in at.exception]
        assert not _stderr_noise(capsys), "浏览这条路吐了噪声"


class TestTheQuoteSourcePath:
    """侧栏「标的」那一块 + 一次真实口径的运行。**全程离线**：通道被换掉，
    缓存落到 `tmp_path`（见 `conftest.make_offline_real`）。

    ★ 这个类原来叫 `TestRealSourceMode`，测的是侧栏那个「数据源：合成/真实」
    开关。**那个开关删掉了**——界面只剩真实行情一条路，所以"切过去会怎样"
    不再是问题，剩下的是"这条路本身对不对"：代码框收不收中文简称、结束日
    拨不拨到最近已收盘交易日、一次运行落不落盘、页面上说不说清楚数据口径。

    ★ 这里测的**不是**取数（那是 `test_data_web_source.py`，联网、
    `SOXA_LIVE=1` 才收集），而是**接线**。真实通道换成 `SyntheticSource`
    之后，这条路径在离线环境下与联网时**走的是同一份代码**。
    """

    def test_the_end_date_is_pulled_to_the_last_closed_session(self, offline_real):
        """结束日的初值**自动**是最近已收盘交易日，不用天天手改。

        用户要的就是"取到最近有效交易日"。今天（2026-09-13，周日）的口径
        是 09-11。
        """
        from quant.data.calendar import latest_closed_session

        at = _app().run()
        assert at.date_input(key=keys.END).value == latest_closed_session().date()

    def test_a_name_in_the_code_box_becomes_its_code(self, offline_real, monkeypatch,
                                                     tmp_path):
        """★ 代码框里可以直接填名字，而框里最后留下的是**代码**。

        取数只认代码，框里留着名字会让"写的"和"跑的"分家——而两边看着都挺
        正常。所以翻译成功之后要把它**改写**成代码，并且把名字写在旁边，
        让用户看见自己填的东西变成了什么。

        表是注入的：名字 → 代码**先查表、查不到才联网**，这条用例验的是
        "查表就够了"这一半。
        """
        from quant.data import names

        monkeypatch.setattr(names, "_TABLE", names.NameTable(
            [names.NameRow("600519", "贵州茅台"), names.NameRow("000001", "平安银行")],
            path=tmp_path / "names.csv",
        ))

        at = _app().run()
        at.text_input(key=keys.REAL_CODES).set_value("贵州茅台, 000001").run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.text_input(key=keys.REAL_CODES).value == "600519, 000001"
        assert any("贵州茅台" in str(c.value) for c in at.caption), \
            [str(c.value)[:40] for c in at.caption]
        assert not _run_button(at).disabled

    def test_an_ambiguous_name_asks_which_one(self, offline_real, monkeypatch,
                                              tmp_path):
        """★ 重名的名字**绝不替他挑**：列出来让他点，点之前框里不动。

        "沪深300ETF"实测对应四只（510300 / 510310 / 159919 / 510330），
        静默挑一只的后果是屏幕上那串代码和他敲的名字对不上。这里断言的是
        选中的那一只**替换**掉那个名字，而不是追加——否则跑的就成了两只。
        """
        from quant.data import names

        monkeypatch.setattr(names, "_TABLE", names.NameTable(
            [names.NameRow("510300", "沪深300ETF"),
             names.NameRow("510310", "沪深300ETF")],
            path=tmp_path / "names.csv",
        ))

        at = _app().run()
        at.text_input(key=keys.REAL_CODES).set_value("沪深300ETF").run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.button(key=keys.name_hit_key("510300"))
        assert at.button(key=keys.name_hit_key("510310"))
        assert at.text_input(key=keys.REAL_CODES).value == "沪深300ETF", \
            "点之前框里不该动"

        at.button(key=keys.name_hit_key("510310")).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.text_input(key=keys.REAL_CODES).value == "510310"

    def test_a_name_that_resolves_to_nothing_is_refused(self, offline_real):
        """★ 查不到的名字必须**当场**被拦下，而不是等几十秒网络往返。

        `_preflight` 是最后一道防线，侧栏这一层给的是**更早、更近**的反馈：
        按钮禁用 + 一行红字。两者都要在，因为 AppTest 里按钮禁用不代表
        runner 会拒绝（用户可以直接改 `session_state`）。

        ★ 这里的搜索通道是 `offline_real` 堵住的（`DataSourceUnavailable`），
        所以这一条同时验了：表里没有、网又不通时，给的是一句话而不是
        traceback。
        """
        at = _app().run()
        at.text_input(key=keys.REAL_CODES).set_value("沪深300ETF").run()

        assert not at.exception, [str(e) for e in at.exception]
        # 侧栏的校验信息走 `st.warning`（`_render_errors`），不是 `st.error`
        # ——后者留给"跑挂了"那种更硬的失败。
        assert any("6 位" in w.value for w in at.warning), \
            [w.value[:60] for w in at.warning]
        assert _run_button(at).disabled

    def test_a_run_produces_metrics_and_writes_the_cache(self, offline_real):
        """★ 点一次运行：跑得通，而且**真的落盘**了。

        "跑出指标"证明数据从通道经缓存进了引擎；"盘上有文件"证明那次取数
        不是只在内存里过了一遍——没有落盘的话，同一天里每跑一次都要重新
        联网，而界面上完全看不出来。

        通道是内存里的合成源，所以这一段与联网时走的是同一条代码路径。
        """
        at = _app().run()
        _run_button(at).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert not at.error, [e.value for e in at.error]
        outcome = at.session_state["q_outcome"]
        assert outcome.ok, outcome.failure
        assert len(at.metric) >= 4

        files = sorted(p.name for p in offline_real.root.rglob("*.csv"))
        assert files, f"缓存目录里一个 CSV 都没有：{list(offline_real.root.rglob('*'))}"
        assert "_meta.json" in {p.name for p in offline_real.root.rglob("_meta.json")}

    def test_the_headline_cards_compare_with_the_benchmark(self, offline_real):
        """★ KPI 卡下面那行 = **策略 − 基准的同名指标**，不是基准自己的水平值。

        这两者看着像同一个数，读起来完全是两回事：把基准的收益率挂在策略卡
        下面，用户会读成"策略在这个数附近"；只有差值的**符号**才回答"跑赢没有"。

        ★ 期望值**从 `benchmark_metrics` 现算**，不写死数字——写死等于把合成
        行情的一份采样钉进测试，行情一变就得来改。这里要钉的是**口径**
        （减的是同名指标、格式是几位小数），不是那个数本身。
        """
        at = _app().run()
        _run_button(at).click().run()

        outcome = at.session_state[keys.OUTCOME]
        result = outcome.result
        bm = _summary.benchmark_metrics(result)
        assert bm, "默认配置是带基准的——空字典说明这条用例什么也没验到"

        cards = {m.label: m for m in at.metric}
        assert "累计收益" in cards and "夏普比率" in cards

        total = outcome.metrics["total_return"]
        assert cards["累计收益"].delta == f"{total - bm['total_return']:+.1%} vs 基准"
        assert cards["夏普比率"].delta.endswith("vs 基准")

        # 没有对应基准项的两张卡：**整行不显示**，而不是显示 0 或 nan。
        assert not cards["最大回撤"].delta
        assert not cards["成交笔数"].delta

    def test_the_run_says_where_the_data_came_from(self, offline_real):
        """★ 取数口径必须写在屏幕上。

        用户没法从一张净值曲线看出这是不是前复权价——而口径错了，
        除权日的跳空会被策略当成真实跌幅，图上完全看不出来。
        """
        at = _app().run()
        _run_button(at).click().run()

        text = " ".join(str(m.value) for m in at.markdown) + " ".join(
            str(c.value) for c in at.caption)
        assert "前复权" in text, text[:200]

    def test_browsing_does_not_call_a_gap_a_suspension(self, offline_real):
        """★ 跨页一致：浏览页那一行说的是「数据缺口」，不是「停牌」。

        判据是"交易日历上有、这份行情里没有"，而**成因至少三种**（真停牌 /
        还没上市 / 通道那天没拿到），从 frame 上分不出来。这一页是用户唯一
        能"看见数据"的地方，在这里把猜测写成事实比不给数据更坏。
        """
        at = _app().run()
        at.radio(key=keys.MODE).set_value("数据浏览").run()

        assert not at.exception, [str(e) for e in at.exception]
        line = _counts_line(at)
        assert "数据缺口" in line
        assert "停牌" not in line

    def test_searching_by_name_lists_candidates_and_fills_the_code_box(
            self, offline_real, monkeypatch):
        """★ 中文名 → 代码这条线：**列出候选让用户点**，绝不自动取第一个。

        「沪深300ETF」在沪市和深市各有一只（510300 / 159919）。静默替他挑一只
        的后果是：屏幕上那串代码和他敲的名字对不上，而数字看着完全正常——
        正是这个项目一路在防的那种失败。所以这里断言两件事：候选**都在**，
        而且点之前代码框**没有**变。

        搜索通道被换掉了，所以这一段离线也在跑。
        """
        from quant.data.sources.web_source import SearchHit
        from quant.ui import widgets

        monkeypatch.setattr(widgets, "search_instruments", lambda q, **kw: [
            SearchHit(code="510300", name="沪深300ETF华泰柏瑞", kind="ETF", market="sh"),
            SearchHit(code="159919", name="沪深300ETF嘉实", kind="ETF", market="sz"),
        ])

        at = _app().run()
        before = at.text_input(key=keys.REAL_CODES).value
        at.text_input(key=keys.REAL_SEARCH).set_value("沪深300ETF").run()
        at.button(key=keys.REAL_SEARCH_RUN).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.button(key=keys.real_search_hit_key("510300"))
        assert at.button(key=keys.real_search_hit_key("159919"))
        assert at.text_input(key=keys.REAL_CODES).value == before,             "光搜索不该动代码框——要等用户点某一个候选"

        at.button(key=keys.real_search_hit_key("159919")).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        value = at.text_input(key=keys.REAL_CODES).value
        assert "159919" in value, value
        assert "600519" in value, f"是**追加**，不是替换：{value}"
        assert not _run_button(at).disabled

    def test_an_already_listed_code_is_not_added_twice(self, offline_real, monkeypatch):
        """★ 重复追加会让 `_preflight` 报「标的不能重复」——而用户什么都没做错，
        他只是点了自己刚才已经填过的那一只。"""
        from quant.data.sources.web_source import SearchHit
        from quant.ui import widgets

        monkeypatch.setattr(widgets, "search_instruments", lambda q, **kw: [
            SearchHit(code="510300", name="沪深300ETF华泰柏瑞", kind="ETF", market="sh"),
        ])

        at = _app().run()
        at.text_input(key=keys.REAL_SEARCH).set_value("hs300").run()
        at.button(key=keys.REAL_SEARCH_RUN).click().run()
        before = at.text_input(key=keys.REAL_CODES).value
        at.button(key=keys.real_search_hit_key("510300")).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.text_input(key=keys.REAL_CODES).value == before
        assert any("已经在" in str(c.value) for c in at.caption),             [str(c.value)[:40] for c in at.caption]

    def test_a_dead_search_channel_does_not_break_the_page(self, offline_real, monkeypatch):
        """★ 搜不动只是一句话，不是崩溃：代码框里已经填好的东西照常能跑。

        把"通道不通"和"没搜到"混成同一句话，或者让它炸成 traceback，都会让
        用户以为是自己填错了——而其实只是网络抖了一下。
        """
        from quant.exceptions import DataSourceUnavailable
        from quant.ui import widgets

        def dead(q, **kw):
            raise DataSourceUnavailable("连不上")

        monkeypatch.setattr(widgets, "search_instruments", dead)

        at = _app().run()
        at.text_input(key=keys.REAL_SEARCH).set_value("贵州茅台").run()
        at.button(key=keys.REAL_SEARCH_RUN).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert any("搜索失败" in str(c.value) for c in at.caption),             [str(c.value)[:40] for c in at.caption]
        assert not _run_button(at).disabled


def _counts_line(at: AppTest) -> str:
    """主页面上那行计数（含 0 的那行）。

    ★ 按**内容**找，不按下标：`at.caption` 的顺序会随侧栏与主区各自的
    渲染分支变（实测空态与正常态的顺序就不一样），按下标取迟早会取错，
    而取错了通常还是一条能通过的断言。
    """
    matches = [c.value for c in at.caption if str(c.value).startswith("区间内")]
    assert len(matches) == 1, [m[:40] for m in matches]
    return matches[0]
