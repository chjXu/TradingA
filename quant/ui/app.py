"""入口。**很薄**——配置面板在 `widgets.py`，结果渲染在 `views.py`。

```bash
streamlit run quant/ui/app.py
```

## 这个文件只做四件事

1. 画左侧面板、拿回配置；
2. 点运行 → `runner.run()`；
3. 把结果写进 `session_state`；
4. 渲染。

所有真实逻辑都在 `runner.py`（不依赖 streamlit，可单测）。这里刻意
不写任何判断——`if strategy == ...`、`if costs == zero` 这类分支一个
都不该出现在这里，它们属于 `schema.py` 和 `views.py`。

## 为什么不用 `st.form`

表单提交按钮在 `AppTest` 里的取用方式和普通按钮不同，而 v1 只需要
"改配置 → 点运行"，普通按钮足够。用普通按钮还多一个好处：**每改一个
控件就重跑一次脚本**，于是"结果已过期"的警示能立刻出现，而表单要等
提交才更新——那就没机会提示了。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

# ★ 入口脚本必须先把**仓库根**放进 `sys.path`，而且必须用绝对导入。
#
# Streamlit 把入口脚本当成一个**孤立的模块**执行（`exec(code, module.__dict__)`），
# `__package__` 是空的——所以 `from . import runner` 会抛
# `ImportError: attempted relative import with no known parent package`。
# 这个错误在 `streamlit run` 和 `AppTest` 下**一模一样**地发生。
#
# 而 Streamlit 只把**脚本所在目录**（`quant/ui/`）加进 `sys.path`，
# 不是当前工作目录，所以 `import quant` 也找不到——除非用户恰好从仓库根
# 启动并且根目录也在路径上。与其要求启动方式，不如自己把根接上：
# `parents[2]` 就是仓库根（app.py → ui → quant → 仓库根）。
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from quant.exceptions import ConfigError, QuantError        # noqa: E402
from quant.ui import keys, presets, runner, sweep, views, widgets  # noqa: E402
from quant.ui.browse import build_browse                    # noqa: E402
from quant.ui.runner import RunOutcome, RunSpec             # noqa: E402
from quant.ui.schema import params_from_ui                  # noqa: E402


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_run(spec_json: str) -> RunOutcome:
    """跑一次回测，按配置指纹缓存。

    ★ 缓存边界**只吃字符串**。不直接把 `RunSpec` 交给 `st.cache_data`：
    那要靠 Streamlit 内部怎么哈希 dataclass / dict，是实现细节，改了会让
    缓存静默失效，或者更糟——两个不同配置命中同一个键。

    而 `spec_cache_key()` 的输出本身就是一份合法的 `to_payload()`，
    所以"键"和"载荷"是同一个字符串，不需要两套序列化。
    """
    return runner.run(RunSpec.from_payload(json.loads(spec_json)))


@st.cache_data(show_spinner=False, max_entries=512)
def _cached_cell(spec_json: str) -> sweep.CellOutcome:
    """跑一格回测，只留能进缓存的那点东西。

    ★ 和 `_cached_run` 是**两条互不相干**的缓存，不能合并。

    `_cached_run` 是 `max_entries=8` 而且返回**整个 `RunOutcome`**（含七百
    多行的净值与权重 DataFrame）。36 格的扫描会立刻把它们互相驱逐——等于
    没有缓存，每轮重跑 36 次——并且吃掉几百 MB。而 `max_entries=512` 配上
    只有标量的 `CellOutcome`，几十格扫描是几十 KB。

    代价：扫完点某一格「载入」时，那一格会被**重跑一次**（约 1.3 秒）。
    这个代价换的是单次回测那条路的内存不被扫描污染。
    """
    return sweep.cell_outcome(
        runner.run(RunSpec.from_payload(json.loads(spec_json)))
    )

#: `session_state` 的键。**定义在 `keys.py`**——「载入」那边也要拼同一批
#: 字符串，散在两处迟早会漂，而漂了不报错。
_KEY_RESULT = keys.OUTCOME       # 上一次成功的 RunOutcome
_KEY_KEY = keys.RESULT_KEY       # 那份结果对应的配置指纹
_KEY_FAILURE = keys.FAILURE      # 上一次失败，失败时结果保持不变

st.set_page_config(page_title="量化回测", page_icon="📈", layout="wide")

#: 页级样式。**只管观感，不含任何判断**——它在这里而不是在 `views.py`，
#: 是因为它和 `set_page_config` 是同一件事（页面外壳），而 `views` 负责的是
#: 「结果长什么样」。
#:
#: ★ 配色**不在这里**，在仓库根的 `.streamlit/config.toml`（theme 那一段）。
#:   两处分开是有意的：那个文件只在工作目录是仓库根时被读到，而这段样式
#:   无论从哪个目录启动都生效——所以观感的**骨架**（间距、卡片、标题）走
#:   这段 CSS，**配色**走配置。
#:
#: ★ 选择器只用 `data-testid`，不用 class 名（`st-emotion-cache-xxxx` 那种
#:   哈希每次发版都变，写它的样式会在某次升级后**静默失效**——页面看着
#:   只是"没那么紧凑了"，没人会去查）。`stMain` / `stMetric` 这些是
#:   streamlit 自己的测试锚点，比 class 稳。
_CSS = """
<style>
  /* 主区整体收紧一档：出厂间距在宽屏上等于把信息摊开，一屏放不下三行。 */
  [data-testid="stMain"] .block-container { padding-top: 2.2rem; padding-bottom: 2rem; }
  [data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: 0.6rem; }

  /* 小节标题加一条左侧色条——页面上"这一段在讲什么"要能一眼扫出来，
     出厂的全靠字号差一档，长页面里扫不动。 */
  [data-testid="stMain"] h3 {
    font-size: 1.02rem;
    padding: 0.1rem 0 0.1rem 0.55rem;
    border-left: 3px solid #2f6fdd;
  }

  /* 指标卡：数字放大、标签压小，差值一行不换行。 */
  [data-testid="stMetric"] {
    background: #fbfcfe;
    border: 1px solid #e3e8ef;
    border-radius: 8px;
    padding: 0.55rem 0.7rem;
  }
  [data-testid="stMetricValue"] { font-size: 1.45rem; line-height: 1.2; }
  [data-testid="stMetricLabel"] p { font-size: 0.78rem; color: #5b6673; }
  [data-testid="stMetricDelta"] { font-size: 0.78rem; }

  /* 侧栏：标题压小，控件之间收紧 */
  [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.55rem; }
  [data-testid="stSidebar"] h1 { font-size: 1.25rem; }
  [data-testid="stSidebar"] h3 { font-size: 0.95rem; }

  /* 表格头稍微加深，和卡片边框同一族颜色 */
  [data-testid="stDataFrame"] { border: 1px solid #e3e8ef; border-radius: 8px; }
</style>
"""


def _inject_css() -> None:
    """把上面那段样式塞进页面。必须在 `set_page_config` 之后调用。"""
    st.markdown(_CSS, unsafe_allow_html=True)


def _current_spec(ui: dict) -> RunSpec:
    """界面原始值 → `RunSpec`。翻译全在 `schema`/`runner` 里做。

    用 `params_from_ui`（而不是 `spec_from_ui`）是刻意的：`RunSpec.params`
    不接受 `name`/`codes`，而那两个键**正是** `spec_from_ui` 会加上的。
    """
    return RunSpec(
        strategy=ui["strategy"],
        codes=ui["codes"],
        params=params_from_ui(ui["strategy"], ui["raw_params"], ui["codes"]),
        start=ui["start"],
        end=ui["end"],
        initial_cash=ui["initial_cash"],
        benchmark=ui["benchmark"],
        cost_preset=ui["cost_preset"],
        fill=ui["fill"],
        warmup=ui["warmup"],
        # ★ `seed` 由 `RunSpec` 的默认值兜住，界面不暴露它（真实行情不看它）。
    )


def main() -> None:
    _inject_css()
    _apply_pending_load()

    ui, errors = widgets.render_sidebar()

    right = st.container()

    if ui["mode"] == presets.MODE_SWEEP:
        with right:
            _sweep_page(ui, errors)
        return

    # ★ 浏览模式的**分派必须在 `_current_spec` 之前**：这一页不跑策略，
    # 也就不该因为"权重之和不是 1"这类与它无关的问题而渲染不了。参数控件
    # 仍然照常渲染（折在 expander 里），所以 `_current_spec` 照样能跑通——
    # 它只是构造数据源要的那几个字段。
    if ui["mode"] == presets.MODE_BROWSE:
        with right:
            _browse_page(ui)
        return

    try:
        spec = _current_spec(ui)
        current_key = runner.spec_cache_key(spec)
    except Exception:
        # 兜底。**这条路理论上走不到**：`spec_from_ui` 对任何策略名都能给出
        # 配置（未知策略得到空参数），`codes=()` 也合法。
        #
        # 留着是因为真抛了就意味着 schema 有 bug，而此时给用户一个"还没跑"
        # 的可用界面，比让 Streamlit 甩一屏 traceback 好——用户至少还能
        # 改配置自救。注意这里**不是**在兜框架 bug 的底：渲染期的异常由
        # app 外面那层 Streamlit 自己的错误界面负责。
        with right:
            views.render_empty()
        return

    # 只有**按钮按下且配置合法**时才真的跑。`errors` 非空时按钮是禁用的，
    # 这个条件是对"禁用没生效"这类前端问题的兜底。
    if ui["submitted"] and not errors:
        _run_and_store(current_key)

    with right:
        # 过期的结果**照样显示**（用户要能对着旧数字看），只是顶上挂一条
        # 警示。所以这里只调它、不看返回值：没有"因为过期就不显示"这条路径。
        views.render_stale_warning(current_key, st.session_state.get(_KEY_KEY))

        failure = st.session_state.get(_KEY_FAILURE)
        outcome = st.session_state.get(_KEY_RESULT)

        if failure is not None:
            views.render_failure(failure)
        if outcome is not None:
            views.render_results(outcome)
        elif failure is None:
            views.render_empty()


def _run_and_store(cache_key: str) -> None:
    """跑一次，把结果或失败写进 `session_state`。

    ★ 失败时**不清掉上一次的结果**：用户改了参数跑挂了，右边还有
    一份能看的旧结果 + 一条错误说明，比整屏变空好得多。

    指纹只在**成功**时更新。失败时屏幕上那份结果仍然是更早某一次的，
    此时更新指纹会让它被标成"和当前配置一致"——正好说反。
    """
    with st.spinner("正在跑回测……"):
        outcome = _cached_run(cache_key)

    if outcome.ok:
        st.session_state[_KEY_RESULT] = outcome
        st.session_state[_KEY_FAILURE] = None
        st.session_state[_KEY_KEY] = cache_key
    else:
        st.session_state[_KEY_FAILURE] = outcome
        # 指纹**不更新**：屏幕上显示的结果还是更早那一次的，指着它说
        # "和当前配置一致"是错的。


# ------------------------------------------------------------------ 数据浏览

def _browse_page(ui: dict) -> None:
    """浏览模式的右半屏。

    ★ 这一页**不写任何 `session_state`**：它是只读的。上一次单次回测的结果
    仍然留在 `OUTCOME` 里，切回去还在（用户切过来看一眼行情，不该丢掉
    刚跑出来的净值）。

    ★ `_current_spec` 与 `build_browse` 都可能抛（`ConfigError` /
    `NoDataError` / `ValueError`）——都变成**一句话**，不给 traceback。
    `start > end` 是最容易撞上的一个：浏览模式不走 `_preflight`，所以那条
    规则由 `build_browse` 里的 `check_window` 兜住。其余异常**照旧不接**：
    那是框架 bug，需要完整调用栈。
    """
    code = ui.get("browse_code")
    if not code:
        views.render_browse_empty()
        return

    try:
        data = build_browse(_current_spec(ui), code)
    except (QuantError, ValueError) as exc:
        views.render_browse_blocked(str(exc) or type(exc).__name__)
        return

    views.render_browse(data)


# ------------------------------------------------------------------ 参数扫描

def _apply_pending_load() -> None:
    """把上一次「载入」写下的参数倒进真正的控件键。

    ★ **必须在最开头、`render_sidebar()` 之前。**

    行选发生在 `views._render_sweep_table` 里，那一刻 `render_sidebar()`
    早就跑完了——直接写参数控件的 key 会抛
    `StreamlitWidgetAlreadyInstantiatedError`（实测）。所以「载入」先写一个
    **非控件键** `PENDING_LOAD`，再 `st.rerun()`；到这里才倒进真正的控件键。

    `st.rerun()` 不能省：少了它，载入会**晚一整轮**才生效——用户点完什么
    都不会发生，只会以为按钮坏了（实测：加了它，点击当轮就能读到新值）。
    """
    pending = st.session_state.pop(keys.PENDING_LOAD, None)
    if not pending:
        return
    for key, value in pending.items():
        st.session_state[key] = value


def _sweep_page(ui: dict, errors: list) -> None:
    """扫描模式的右半屏。"""
    axes = ui["sweep_axes"]
    if axes is None or errors:
        views.render_sweep_blocked(errors)
        return

    try:
        base = _current_spec(ui)
    except Exception:
        views.render_sweep_blocked(errors)
        return

    # 基准配置改过之后，屏幕上那份结果已经不对应了——但**照样显示**，
    # 只是顶上挂一条警示（和单次回测同一条规矩）。
    result = st.session_state.get(keys.SWEEP_RESULT)
    if result is not None:
        views.render_stale_warning(
            runner.spec_cache_key(base), runner.spec_cache_key(result.base)
        )

    if ui["submitted"]:
        _run_sweep(base, axes)
        result = st.session_state.get(keys.SWEEP_RESULT)

    if result is None:
        views.render_sweep_empty(axes)
        return

    views.render_sweep(result, metric_key=ui["sweep_metric"], on_load=_load_cell)


def _run_sweep(base: RunSpec, axes: tuple) -> None:
    """逐格跑，带进度，结果写进 `session_state`。"""
    total = len(axes[0].values) * len(axes[1].values)

    with st.status(f"正在扫 {total} 格……", expanded=False) as status:
        bar = st.progress(0.0)

        def tick(done: int, count: int) -> None:
            bar.progress(done / count, text=f"{done} / {count} 格")

        try:
            result = sweep.run_sweep(base, axes, _run_one, progress=tick)
        except ConfigError as exc:
            # `check_axes` 已经在侧栏挡过一道，这里是兜底。**不能让它抛出去**：
            # 抛出去整个页面只剩一屏 traceback，而用户刚才的网格是合法的
            # 之外的某种边界，改一下就好。
            status.update(label="扫描配置有问题", state="error")
            st.error(str(exc))
            return

        bar.progress(1.0, text=f"{total} / {total} 格")
        status.update(
            label=f"扫完 {total} 格"
                  + (f"，其中 {result.n_failed} 格没跑出来" if result.n_failed else ""),
            state="complete",
        )

    st.session_state[keys.SWEEP_RESULT] = result


def _run_one(spec: RunSpec) -> sweep.CellOutcome:
    """一格。走轻量缓存，键还是那份配置指纹。"""
    return _cached_cell(runner.spec_cache_key(spec))


def _load_cell(cell: sweep.Cell) -> None:
    """把某一格的参数写进 `PENDING_LOAD`，然后立刻重跑。

    ★ `st.rerun()` 是**必须的**——见 `_apply_pending_load`。这三行就是
    `sweep.values_for_load` 之外的全部胶水；"哪些控件键取什么值"的判断
    在 `sweep` 里，可单测。
    """
    st.session_state[keys.PENDING_LOAD] = sweep.values_for_load(cell)
    st.rerun()


main()
