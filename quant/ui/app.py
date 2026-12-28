"""量化研究工作台入口。使用 streamlit run quant/ui/app.py 启动。"""

from __future__ import annotations

import sys
from pathlib import Path
from zipfile import BadZipFile

import streamlit as st

# Streamlit 直接执行入口脚本，从任意工作目录启动时都能定位 quant。
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from quant.exceptions import QuantError
from quant.ui import archive, dashboard, keys, library, presets, runner, sweep, views, widgets, workspace
from quant.ui.schema import params_from_ui


def _current_spec(ui: dict) -> runner.RunSpec:
    params = ui["raw_params"]
    if not ui["plan"]:
        params = params_from_ui(ui["strategy"], params, ui["codes"])
    fields = ("strategy", "codes", "start", "end", "initial_cash", "benchmark",
              "cost_preset", "fill", "warmup", "risk", "rf", "common_start", "offline")
    return runner.RunSpec(params=params, **{name: ui[name] for name in fields})


def _scan(spec, ui) -> None:
    axes = ui["sweep_axes"]
    state = st.session_state
    if ui["submitted"]:
        state.pop(keys.SWEEP_RESULT, None)
        state.pop(keys.SWEEP_TABLE, None)
        progress = st.progress(0, text="准备共享行情快照")
        try:
            sample = runner.prepare(spec)
            state[keys.SWEEP_RESULT] = sweep.run_sweep(
                spec, axes,
                lambda item: sweep.cell_outcome(runner.run(item, sample=sample)),
                progress=lambda i, n: progress.progress(i / n, text=f"参数扫描　{i} / {n}"),
            )
            try:
                path = archive.save_scan(state[keys.SWEEP_RESULT], ui["sweep_metric"])
                state[keys.HISTORY] = path.name
                st.toast("扫描结果已保存至历史记录。", icon=":material/check:")
            except (OSError, QuantError, ValueError, TypeError) as exc:
                st.warning(f"扫描已完成，但未能写入历史记录。{exc}")
        except (QuantError, ValueError, OSError) as exc:
            st.error(f"扫描未完成。{exc}")
        finally:
            progress.empty()
    result = state.get(keys.SWEEP_RESULT)
    if result is None or result.base != spec or result.axes != axes:
        if result:
            st.info("扫描配置已更改，请重新运行。")
        views.render_sweep_empty(axes)
        dashboard.preview(spec)
        return
    views.render_sweep(result, metric_key=ui["sweep_metric"],
                       on_load=lambda cell: library.restore(cell.spec, rerun=False))


def _experiment(spec, ui) -> None:
    state = st.session_state
    plan = ui["plan"]
    key = keys.VALIDATED if plan else keys.OUTCOME
    original = library.original_source(spec, plan)
    if ui["submitted"]:
        sample = None
        if original:
            try:
                sample = archive.original_sample(original, spec)
            except (QuantError, OSError, BadZipFile, ValueError, KeyError, TypeError, IndexError) as exc:
                st.error(f"无法读取原行情。请重新载入记录或关闭「沿用原行情」。{exc}")
                return
        else:
            state.pop(keys.ARCHIVED, None)
        state.pop(key, None)
        progress = st.progress(0, text="读取日线并准备回测")
        try:
            outcome = runner.run(
                spec, plan=plan, sample=sample,
                progress=lambda i, n: progress.progress(i / n, text=f"滚动验证　{i} / {n}"),
            )
        finally:
            progress.empty()
        bundle, warning = None, None
        if outcome.ok:
            state[keys.LAST_RESULT] = outcome
            state[keys.SNAPSHOT] = "session"
            try:
                bundle = archive.bundle(outcome)
                path = archive.save(*bundle)
                state[keys.SNAPSHOT] = path.name
                state[keys.HISTORY] = path.name
            except (OSError, QuantError, ValueError, TypeError) as exc:
                warning = f"实验归档失败。{exc}"
        state[key] = outcome, bundle, warning

    saved = state.get(key)
    if saved is None and library.show_saved(spec, plan):
        return
    if saved is None or saved[0].spec != spec or saved[0].plan != plan:
        if saved:
            st.info("配置已更改，当前展示新配置预览。运行后可查看对应结果。")
        dashboard.preview(spec, plan)
        return
    outcome, bundle, warning = saved
    if not outcome.ok:
        views.render_failure(outcome)
        return
    if warning:
        st.warning(warning)
    if bundle:
        name, data = bundle
        with st.sidebar:
            st.download_button("下载实验档案", data, name, "application/zip",
                               icon=":material/download:", width="stretch", on_click="ignore")
            if not warning:
                st.caption(f"已存入历史记录 · {outcome.result.manifest.run_id}")
    views.render_results(outcome)


def main() -> None:
    st.set_page_config(page_title="Qstock · A 股量化工作台", page_icon=":material/query_stats:",
                       layout="wide", initial_sidebar_state="expanded")
    # 已绘制控件不能在同一轮改值。载入配置统一在下一轮绘制前执行。
    pending = st.session_state.pop(keys.PENDING_LOAD, None)
    if pending:
        st.session_state.update(pending)
        st.toast("已载入配置，可继续修改。", icon=":material/check:")
    section, account = workspace.shell()
    if section != "回测":
        workspace.render(section, account)
        with st.sidebar:
            library.recent()
        return
    history_slot = st.sidebar.container()
    ui, errors = widgets.render_config_panel(presets.BACKTEST_MODES)
    if ui["mode"] == presets.MODE_COMPARE:
        library.render()
    elif ui["strategy"] == presets.ALLOCATION_STRATEGY:
        from quant.ui import allocation_panel

        allocation_panel.render_validation()
    elif not errors:
        spec = _current_spec(ui)
        if ui["mode"] == presets.MODE_SWEEP:
            _scan(spec, ui)
        else:
            _experiment(spec, ui)
    # 先占据侧栏顶部的位置，再读取本轮刚刚落盘的记录。参数无效时也可恢复。
    with history_slot:
        library.recent()


if __name__ == "__main__":
    main()
