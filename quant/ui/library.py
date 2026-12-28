"""本地实验对比与完整配置恢复。"""

from __future__ import annotations

from datetime import date, datetime
from zipfile import BadZipFile

import pandas as pd
import streamlit as st

from ..backtest.validation import WalkForward
from ..data import names
from ..data.instrument import AssetClass, Instrument
from ..exceptions import QuantError
from . import archive, charts, comparison, keys, presets, sweep
from .dashboard import chart, control_comparison
from .runner import RunSpec
from .schema import cycle_label, default_params
from .widgets import _asset_choices, _asset_labels, _COST_LABELS, _FILL_LABELS


def restore(spec: RunSpec, plan: dict | None = None, *,
            record: archive.Record | archive.ScanRecord | None = None,
            rerun: bool = True) -> None:
    category = ("ETF" if Instrument.from_code(spec.codes[0]).asset_class is AssetClass.ETF
                else "个股")
    table = names.default_table()
    if record:
        # 老档案可继续用原名称表。新档案还能补齐本机遗失的名称。
        saved_names = record.info.get("names", {})
        table.update(names.NameRow(code, saved_names[code]) for code in spec.codes
                     if not table.name_of(code) and code not in presets.ASSET_DEFAULT_NAMES
                     and isinstance(saved_names.get(code), str) and saved_names[code])
    options, _ = _asset_choices(category, table)
    if not set(spec.codes).issubset(options):
        options, _ = _asset_choices(category, names.reload_table())
    if not set(spec.codes).issubset(options):
        st.error(f"部分标的未收录，请更新{category}名单后再载入。")
        return
    values = {
        keys.NAV: "回测", keys.MODE: presets.MODE_VALIDATE if plan else presets.MODE_SINGLE,
        keys.ASSET_CATEGORY: category, keys.asset_codes_key(category): list(spec.codes),
        keys.REAL_BENCHMARK: spec.benchmark or "none", keys.START: date.fromisoformat(spec.start),
        keys.END: date.fromisoformat(spec.end), keys.CASH: float(spec.initial_cash),
        keys.COST: spec.cost_preset, keys.RF: spec.rf * 100,
        keys.MAX_WEIGHT: round(spec.risk.max_weight * 100),
        keys.MAX_EXPOSURE: round(spec.risk.max_exposure * 100),
        keys.STOP: round(spec.risk.drawdown_stop * 100),
        keys.COMMON_START: spec.common_start, keys.OFFLINE: spec.offline,
        keys.PREMIUM_FILTER: spec.params.get("premium_filter", False),
    }
    if spec.strategy in presets.VIX_STRATEGIES:
        # VIX 的单标的选择独立于多标的池。
        values.pop(keys.ASSET_CATEGORY)
        values.pop(keys.asset_codes_key(category))
        if spec.strategy in presets.VIX_THRESHOLD_STRATEGIES:
            values[keys.param_key(spec.strategy, "category")] = category
            values[keys.param_key(spec.strategy, f"asset_{category}")] = spec.codes[0]
        if spec.strategy == "vix_extreme":
            values[keys.param_key(spec.strategy, "exit_mode")] = presets.vix_exit_mode(spec.params)
    if spec.strategy in presets.VALIDATION_STRATEGIES:
        values.update({keys.STRATEGY: spec.strategy, keys.VALIDATION_STRATEGY: spec.strategy})
    if plan:
        values.update({
            keys.TRAIN: plan["train"], keys.TEST: plan["test"], keys.OBJECTIVE: plan["objective"],
            keys.CANDIDATES: ", ".join(map(str, plan["candidates"])),
            keys.VALIDATION_STRATEGY: spec.strategy, keys.VALIDATION_WARMUP: spec.warmup,
            keys.VALIDATION_CYCLE: spec.params["cycle"],
        })
        if spec.strategy == "managed_momentum":
            values[keys.VALIDATION_VOL] = spec.params["target_vol_pct"]
            values[keys.VALIDATION_FILTER] = spec.params["market_filter"]
            values[keys.VALIDATION_WEAK_CAP] = spec.params.get("weak_cap_pct", 0)
        elif spec.strategy == "momentum":
            values[keys.VALIDATION_CASH] = spec.params["hold_cash_when_negative"]
    else:
        values.update({keys.STRATEGY: spec.strategy, keys.FILL: spec.fill, keys.WARMUP: spec.warmup})
        for key, value in {**default_params(spec.strategy, spec.codes), **spec.params}.items():
            if key in ("premium_filter", "keep_half", "idle_bond"):
                continue
            if key == "weights":
                weights = value if isinstance(value, dict) else dict(zip(spec.codes, value, strict=True))
                for code, weight in weights.items():
                    values[keys.weight_key(spec.strategy, key, code)] = float(weight)
            else:
                values[keys.param_key(spec.strategy, key)] = value
    values[keys.ARCHIVED] = None
    if isinstance(record, archive.ScanRecord):
        grid = record.result
        values[keys.MODE] = presets.MODE_SWEEP
        values[keys.SWEEP_RESULT] = grid
        values[keys.SWEEP_METRIC] = next(m.label for m in sweep.HEAT_METRICS
                                         if m.key == record.info["metric"])
        for axis_key, axis in zip((keys.SWEEP_AXIS_Y, keys.SWEEP_AXIS_X), grid.axes):
            values[axis_key] = axis.key
            values[keys.sweep_values_key(axis.key)] = (
                ", ".join(map(str, axis.values)) if axis.spec.numeric else list(axis.values)
            )
        st.session_state.pop(keys.SWEEP_TABLE, None)
    else:
        # 即使两次请求参数相同，也可能使用了不同日期的行情。
        st.session_state.pop(keys.VALIDATED if plan else keys.OUTCOME, None)
        values[keys.ARCHIVED] = record
        if record:
            values[keys.SNAPSHOT] = record.path.name
        values[keys.USE_ARCHIVED_BARS] = spec.offline
    st.session_state[keys.PENDING_LOAD] = values
    if rerun:  # 从控件回调载入时，Streamlit 会自动重新绘制页面。
        st.rerun()


def _open(record: archive.Record | archive.ScanRecord) -> None:
    try:
        restore(RunSpec.from_payload(record.info["spec"]), record.info.get("plan"), record=record)
    except (QuantError, ValueError, TypeError, KeyError, OverflowError) as exc:
        st.warning(f"这份记录无法载入。{exc}")


def _recent_label(record) -> str:
    info = record.info
    spec = info["spec"]
    created = datetime.fromisoformat(info["created"]).astimezone()
    strategy = presets.STRATEGY_LABELS[spec["strategy"]]
    if spec["strategy"] == "vix_extreme":
        strategy += " · 起始日建仓" if spec.get("entry_on_start") else " · 旧版空仓起步"
        if spec["params"].get("keep_half"):
            strategy += " · 保留半仓"
        elif spec["params"].get("idle_bond"):
            strategy += " · 清仓转十年国债"
    if spec["params"].get("premium_filter"):
        strategy += " · 溢价过滤"
    if isinstance(record, archive.ScanRecord):
        kind = f"扫描 · {strategy} · {len(record.result.cells)} 组"
    else:
        kind = f"滚动验证 · {strategy}" if info["plan"] else strategy
        if spec["strategy"] in presets.VIX_THRESHOLD_STRATEGIES:
            p = spec["params"]
            kind += f" · 买入 ≥ {p.get('buy_threshold', 35)} · 卖出 ≤ {p.get('sell_threshold', 15)}"
        if spec["strategy"] == "managed_momentum":
            p = spec["params"]
            kind += f" · 波动 {p.get('target_vol_pct', 12)}%"
            kind += f" · 弱市 {p.get('weak_cap_pct', 0)}%" if p.get("market_filter", True) else " · 不过滤"
        if "cycle" in spec["params"]:
            kind += f" · {cycle_label(spec['params']['cycle'])}"
        kind += f" · {info['return']:+.2%}"
    return f"{created:%Y-%m-%d %H:%M} · {kind} · {record.path.stem[:6]}"


def _asset_summary(record) -> str:
    codes = record.info["spec"]["codes"]
    assets = _asset_labels(codes)
    saved = record.info.get("names", {})
    return "、".join(saved.get(c) or assets[c] for c in codes)


def recent() -> None:
    records, skipped = archive.history(include_scans=True)
    with st.expander(f"历史记录 · {len(records)}", icon=":material/history:"):
        if skipped:
            st.caption(f"已跳过 {skipped} 份无效或不兼容的记录。")
        if not records:
            st.caption("回测、滚动验证和参数扫描完成后会自动保存在本机。")
            return
        lookup = {r.path.name: r for r in records}
        labels = {k: f"{_recent_label(r)} · {_asset_summary(r)}" for k, r in lookup.items()}
        if len(set(labels.values())) < len(labels):
            labels = {k: f"{label} · {lookup[k].path.stem[-8:]}" for k, label in labels.items()}
        if st.session_state.get(keys.HISTORY) not in lookup:
            st.session_state.pop(keys.HISTORY, None)
        selected = st.selectbox("选择历史记录", list(lookup), key=keys.HISTORY,
                                format_func=labels.get, label_visibility="collapsed")
        record = lookup[selected]
        spec = record.info["spec"]
        st.caption(_asset_summary(record))
        st.caption(f"{spec['start']} 至 {spec['end']} · ¥{spec['initial_cash']:,.0f}")
        if st.button("继续修改", key=keys.CONTINUE, icon=":material/edit:", width="stretch"):
            _open(record)


def original_source(spec: RunSpec, plan: WalkForward | None) -> archive.Record | None:
    record = st.session_state.get(keys.ARCHIVED)
    if not record or bool(record.info["plan"]) != bool(plan):
        return None
    if not archive.can_reuse(record, spec):
        if "inputs" in record.info:
            st.sidebar.caption("行情请求已变化，运行时将按当前行情来源取数。")
        return None
    if st.sidebar.toggle("沿用原行情", key=keys.USE_ARCHIVED_BARS,
                         help="使用这份记录中保存的日线，不联网，也不读取更新后的行情缓存。"):
        st.sidebar.caption(f"固定使用 {record.info['start']} 至 {record.info['end']} 的归档行情。")
        return record
    return None


def show_saved(spec: RunSpec, plan: WalkForward | None) -> bool:
    record = st.session_state.get(keys.ARCHIVED)
    if not record or bool(record.info["plan"]) != bool(plan):
        return False
    data = record.info
    original_plan = WalkForward(**data["plan"]) if data["plan"] else None
    if original_plan != plan or RunSpec.from_payload(data["spec"]) != spec:
        st.caption("已修改配置。重新运行将保存新结果，原记录仍在历史记录中。")
        return False
    try:
        nav = record.nav()
    except (QuantError, ValueError, TypeError, OSError, BadZipFile, KeyError) as exc:
        st.warning(f"配置已恢复，历史净值暂时无法读取。{exc}")
        return False
    st.subheader("历史结果", icon=":material/history:")
    st.caption(f"{_recent_label(record)}　·　{data['start']} 至 {data['end']}　·　"
               "已载入原参数和保存时的净值，修改后请重新运行。")
    if data["checks_failed"]:
        st.warning("原实验有待复核项目，" + "、".join(data["checks_failed"]))
    for col, label, value in zip(st.columns(4), ("累计收益", "最大回撤", "成交笔数", "交易成本"),
                                 (f"{data['return']:+.2%}", f"{data['drawdown']:.2%}",
                                  data["fills"], f"¥{data['costs']:,.2f}")):
        col.metric(label, value)
    if data.get("control_run_id"):
        try:
            control_comparison(nav, record.control_nav(), spec.rf,
                               premium=spec.params.get("premium_filter", False))
        except (QuantError, ValueError, TypeError, OSError, BadZipFile, KeyError) as exc:
            st.warning(f"无法读取对照净值。{exc}")
    else:
        chart(charts.line_chart((nav - 1).to_frame("历史累计收益")))
    return True


def _label(record):
    data = record.info
    name = presets.STRATEGY_LABELS.get(data["spec"]["strategy"], data["spec"]["strategy"])
    if data["spec"]["params"].get("premium_filter"):
        name += " · 溢价过滤"
    if data["plan"]:
        name += " · 样本外"
    return f"{name} · {data['run_id'][:6]} · {record.path.stem[-4:]}"


def render() -> None:
    records, skipped = archive.history()
    st.sidebar.subheader("本地实验", icon=":material/folder_open:")
    if skipped:
        st.sidebar.warning(f"已跳过 {skipped} 份无效或不兼容的档案。")
    if not records:
        st.info("完成单次回测或滚动验证后，实验将自动保存在本机，供跨会话对比。")
        return
    lookup = {r.path.stem: r for r in records}
    titles = {k: _label(r) for k, r in lookup.items()}
    selected = st.sidebar.multiselect("选择实验", list(lookup), default=list(lookup)[:3],
                                       max_selections=4, format_func=titles.get)
    st.sidebar.caption(f"共 {len(records)} 份 · 最多同时比较 4 份")
    if not selected:
        st.info("请在侧栏选择实验。")
        return
    subset = [lookup[k] for k in selected]
    descriptions = {r.path.stem: comparison.describe(r, _asset_labels(r.info["spec"]["codes"]))
                    for r in subset}
    st.subheader("共同区间表现")
    try:
        curves, stats = archive.compare(subset)
    except (QuantError, OSError, BadZipFile, KeyError, ValueError) as exc:
        st.warning(f"无法对齐实验数据。{exc}")
    else:
        st.caption(f"{curves.index[0]:%Y-%m-%d} 至 {curves.index[-1]:%Y-%m-%d}　·　"
                   f"{len(curves)} 个共同交易日　·　以首日收盘净值为 1 重新计算，"
                   "首日开盘至收盘的收益不计入对比。")
        chart(charts.line_chart((curves - 1).rename(columns=titles)))
        metrics = comparison.METRICS
        st.dataframe(stats[list(metrics)].rename(index=titles, columns=metrics).rename_axis("实验"),
                     column_config={metrics[k]: st.column_config.NumberColumn(format="percent")
                                    for k in comparison.PERCENT})
        st.download_button("导出交互报告", lambda: comparison.html(curves, stats, titles, descriptions),
                           "comparison.html", "text/html", on_click="ignore",
                           icon=":material/download:")
    st.subheader("原始实验")
    rows, assumptions = [], set()
    for record in subset:
        data = record.info
        s = RunSpec.from_payload(data["spec"])
        assumptions.add((s.fill, s.cost_preset, s.rf))
        rows.append({"实验": _label(record), "开始": data["start"], "截止": data["end"],
                     "收益": f"{data['return']:+.2%}", "回撤": f"{data['drawdown']:.2%}",
                     "成交": data["fills"], "交易成本": f"¥{data['costs']:,.2f}",
                     "撮合": _FILL_LABELS[s.fill], "成本": _COST_LABELS[s.cost_preset],
                     "无风险利率": f"{s.rf:.2%}", "待复核": "、".join(data["checks_failed"]) or "无"})
    if len(assumptions) > 1:
        st.warning("各实验的撮合方式、成本或无风险利率有差异，比较时请核对假设。")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    for record in subset:
        data = record.info
        with st.expander(_label(record)):
            st.write(descriptions[record.path.stem])
            left, middle, right = st.columns(3)
            if left.button("载入配置", key=f"restore_{record.path.stem}", icon=":material/input:"):
                _open(record)
            if middle.button("原行情复算", key=f"replay_{record.path.stem}",
                             disabled="inputs" not in data, icon=":material/replay:"):
                _replay(record)
            try:
                right.download_button("下载原始档案", record.path.read_bytes(), record.path.name,
                                      "application/zip", key=f"zip_{record.path.stem}",
                                      on_click="ignore", icon=":material/download:")
            except OSError as exc:
                st.error(f"档案读取失败。{exc}")
    st.caption("载入配置后可修改参数并重新取数。原行情复算只使用档案中的日线和当前引擎，保留原档案。")


def _replay(record: archive.Record) -> None:
    progress = st.progress(0, text="正在使用归档行情复算")
    try:
        outcome = archive.replay(record, progress=lambda i, n: progress.progress(i / n))
        if not outcome.ok:
            st.error(outcome.failure.detail)
            return
        current = outcome.result
        archived = record.nav()
        same_grid = current.nav.index.equals(archived.index)
        gap = (current.nav - archived).abs().max() if same_grid else None
        same_id = current.manifest.run_id == record.info["run_id"]
        if same_grid and gap < 1e-10 and same_id:
            st.success(f"运行编号一致，{len(archived)} 个交易日净值最大差异 {gap:.3g}。")
        else:
            note = f"每日净值最大差异 {gap:.6g}" if same_grid else "交易日序列有变化"
            st.warning(f"复算编号 {current.manifest.run_id}，{note}。请核对引擎、配置和行情指纹。")
    except (QuantError, ValueError, TypeError, IndexError, OSError, KeyError, BadZipFile) as exc:
        st.error(f"无法使用档案复算。{exc}")
    finally:
        progress.empty()
