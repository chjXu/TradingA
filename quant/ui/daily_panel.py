"""日报中心。默认只查看本地报告，手动运行和调度控制需要点击。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pandas as pd
import streamlit as st

from .. import closing, forward
from ..report import daily as report
from . import charts, close_day, daily_run as jobs, forward_day
from .dashboard import chart
from .research_panel import _metrics

VIEWS = ("收盘日报", "预警记录", "运行与设置")


def _run(day=None):
    with st.spinner("核对前向凭证并生成日报…" if day else "检查行情、三组模拟账户和日报…"):
        row = jobs.run(trigger="工作台" if not day else "离线重建", report_day=day)
    st.session_state["daily_notice"] = row
    st.rerun()


def _notice(row):
    status = row["status"]
    send = (st.warning if status in (jobs.FAILED, jobs.MISSING) else
            st.success if status in (jobs.DONE, jobs.EXISTS) else st.info)
    send(f"{status}　·　{row.get('stage', '')}　{row.get('detail') or '请稍后刷新查看。'}")


def _native(action):
    if action not in ("Status", "Enable", "Disable") or os.name != "nt":
        raise ValueError("此功能需要本机 Windows 任务计划程序。")
    path = Path(__file__).resolve().parents[2] / "daily-task.ps1"
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    run = subprocess.run([str(powershell), "-NoProfile", "-NonInteractive", "-File", str(path),
                          "-Action", action], capture_output=True, timeout=20, encoding="utf-8",
                         errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
    if run.returncode:
        raise ValueError(run.stderr.strip()[:500] or "任务状态不可用。")
    return json.loads(run.stdout)


def _task():
    with st.container(key="desk_card_daily_task"):
        st.subheader("Windows 自动运行")
        st.caption("北京时间周一至周五 17:30 主运行，20:30 和 08:15 补查。"
                   "仅限当前用户已登录时运行，无需打开工作台。休市沿用最近收盘日，已完成时不重复记账。")
        action = "Status" if st.button("检查任务状态", key="daily_status", icon=":material/sync:") else None
        task = st.session_state.get("daily_task")
        if task and task["state"] in ("Ready", "Disabled", "Running"):
            paused = task["state"] == "Disabled"
            if st.button("恢复每日任务" if paused else "暂停每日任务", key="daily_switch"):
                action = "Enable" if paused else "Disable"
        if action:
            try:
                task = _native(action)
                st.session_state["daily_task"] = task
                st.rerun()
            except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
                st.session_state.pop("daily_task", None)
                st.warning(f"未能读取或更改本机任务。{exc}")
                return
        if not task:
            return
        if task["state"] == "Absent":
            st.info("当前电脑尚未安装计划任务。可在项目根目录使用 PowerShell 注册。")
            st.code(".\\daily-task.ps1 -Action Install", language="powershell")
            return
        label = {"Ready": "已启用", "Running": "运行中", "Disabled": "已暂停"}.get(task["state"], task["state"])
        times = "、".join(task.get("times", []))
        st.write(f"**{label}**　·　触发时间 {times}　·　下次 {task.get('next') or '—'}")
        if task.get("last"):
            st.caption(f"上次触发 {task['last']}　·　任务计划程序返回码 {task['result']}")


def _operations(log):
    _task()
    st.subheader("运行记录")
    if not log:
        st.info("尚未运行日报任务。")
    else:
        frame = pd.DataFrame(log)[["started", "day", "trigger", "status", "stage", "detail"]].copy()
        frame["started"] = frame.started.str[:19].str.replace("T", " ")
        frame.columns = ["开始时间", "目标交易日", "触发方式", "结果", "最后阶段", "说明"]
        st.dataframe(frame, hide_index=True, width="stretch", height="content" if len(frame) <= 6 else 300)
        for r in log[:10]:
            if r["status"] == jobs.FAILED:
                with st.expander(f"最近一次失败　{r['started'][:19]}"):
                    st.text(r["detail"])
                    st.caption("网络或数据问题修复后可再次运行。已封存的日期直接复核原始凭证，不重新成交。")
                break
    rows = forward.history(forward_day.ledger())
    if rows:
        with st.expander("从封存记录离线重建"):
            date = st.selectbox("封存日期", [r["date"] for r in reversed(rows)], key="daily_rebuild_date")
            st.caption("仅重建所选日期的报告文件，不联网，不改动前向记录。")
            if st.button("重建所选日报", key="daily_rebuild"):
                _run(date)


def _alerts(dates):
    events, history, skipped = [], [], []
    for date in dates[:60]:
        try:
            doc = report.load(jobs.root() / date)
        except close_day.ERRORS:
            skipped.append(date)
            continue
        history.append({"日期": pd.Timestamp(date), **{a["name"]: a["drawdown"] for a in doc["accounts"]}})
        events.extend({"日期": date, "等级": a["level"], "对象": a["subject"], "详情": a["detail"]}
                      for a in doc["alerts"])
    if skipped:
        st.warning(f"以下日报未通过文件校验，可在运行与设置中重建。{'、'.join(skipped)}")
    st.subheader("最近 60 份日报")
    warnings = sum(e["等级"] == "预警" for e in events)
    _metrics([("已核对日报", str(len(history))), ("预警", str(warnings)), ("关注", str(len(events)-warnings))])
    if len(history) > 1:
        st.write("**各组当前回撤**")
        chart(charts.line_chart(pd.DataFrame(history).set_index("日期").sort_index(), height=245))
    if events:
        kind = st.segmented_control("等级", ["全部", "预警", "关注"], default="全部", required=True, key="daily_level")
        frame = pd.DataFrame(events)
        if kind != "全部":
            frame = frame[frame["等级"] == kind]
        st.dataframe(frame, hide_index=True, width="stretch")
    else:
        st.info("当前没有已记录的预警或关注事项。")
    st.caption("预警按交易日统计，持续触发会逐日记录。未生成日报的运行失败请查看「运行与设置」。")


def _show(doc, folder):
    from . import macro_panel
    macro_panel.companion(doc["date"], "daily_macro")
    with st.container(key="desk_card_daily_summary"):
        _metrics(report.metrics(doc))
        st.write(report.headline(doc))
        for alert in doc["alerts"]:
            send = st.warning if alert["level"] == "预警" else st.info
            send(f"**{alert['subject']}**　{alert['detail']}")
    for title, caption, columns, rows in report.sections(doc):
        if not rows:
            st.caption(f"{title}　·　本期无记录")
            continue
        st.subheader(title)
        st.caption(caption)
        st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True, width="stretch")
    with st.expander("判定规则与报告来源"):
        for note in report.footnotes(doc):
            st.write(note)
    with st.container(horizontal=True):
        for name, mime in (("投资研究日报.html", "text/html"), ("投资研究日报.md", "text/markdown"),
                           ("日报.zip", "application/zip")):
            st.download_button("下载 " + name, (folder / name).read_bytes(), f"{doc['date']}_{name}",
                               mime, icon=":material/download:", on_click="ignore")


def _page():
    target = str(closing.closing_session().date())
    log = jobs.history()
    with st.container(horizontal=True, vertical_alignment="center"):
        view = st.segmented_control("日报内容", VIEWS, default=VIEWS[0], required=True,
                                    key="daily_view", label_visibility="collapsed")
        if st.button("运行今日任务", key="daily_run", icon=":material/play_arrow:", type="primary",
                     help="按封存时段更新六只 ETF、推进已启动的三组模拟并发布日报。已有封存时直接复核。"):
            _run()
        st.button("刷新", key="daily_refresh", icon=":material/refresh:")
    notice = st.session_state.pop("daily_notice", None)
    if notice:
        _notice(notice)
    elif log and log[0]["status"] in (jobs.RUNNING, jobs.FAILED, jobs.MISSING, jobs.IDLE):
        _notice(log[0])
    dates = jobs.dates()
    if view == VIEWS[2]:
        _operations(log)
    elif view == VIEWS[1]:
        _alerts(dates)
    elif not dates:
        st.info("暂无日报。请先在「研究 → 前向验证」确认三组起点，再运行今日任务。已有封存可在「运行与设置」重建。")
    else:
        with st.container(horizontal=True, vertical_alignment="center"):
            selected = st.selectbox("日报日期", dates, key=f"daily_date_{dates[0]}", width=195)
            if selected != target:
                st.caption(f"正在查看历史日报　·　最近应到 {target}")
            if log:
                st.caption(f"最近运行 {log[0]['started'][:19].replace('T', ' ')}　·　{log[0]['status']}")
        if dates[0] < target:
            st.warning(f"最新日报截至 {dates[0]}，尚未生成 {target} 日报。")
        folder = jobs.root() / selected
        _show(report.load(folder), folder)


def render():
    try:
        _page()
    except close_day.ERRORS as exc:
        st.warning(f"日报读取或运行未完成。可在「运行与设置」复核。{exc}")
