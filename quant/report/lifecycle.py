"""离线策略复核单。只使用指定报告当时的系统判断和与其匹配的研究意见。"""
from __future__ import annotations

from html import escape
import json

from .. import lifecycle
from ..analytics import lifecycle as rules
from .daily import pct


def timetable(doc):
    life = doc["lifecycle"]
    if life["clean"] >= rules.WINDOW:
        return f"最近 {rules.WINDOW} 个交易日区间均有完整封存，可检查相对表现。"
    first = lifecycle.earliest(doc)
    forecast = f"若后续无漏封，最早可在 {first} 收盘后比较。" if first else "请先更新交易日历。"
    return f"还需 {rules.WINDOW-life['clean']} 个连续封存区间。{forecast}"


def agenda(state):
    if state["task"]:
        return state["task"]
    if state["due"]:
        return f"{state['due']} 复核"
    if state["projected"]:
        return f"预计 {state['projected']}"
    return "已归档" if state["state"] == lifecycle.ARCHIVED else "待更新日历"


def guidelines():
    return [
        "原收盘策略只检查自身风险。固定国债组对比原策略，滚动组分别对比原策略和固定组。",
        f"单日亏损达到 {rules.LOSS:.0%}、当前回撤达到 {rules.DRAWDOWN:.0%}、本期漏封，"
        f"或近 {rules.WINDOW} 日落后任一对照至少 {100*rules.UNDERPERFORM:g} 个百分点时，提示重点观察。",
        f"相对同一对照连续 {rules.PERSIST} 期触发落后条件，或回撤达到 {rules.SEVERE:.0%}、触发熔断，提示重新研究。",
        "漏封会重置比较窗口和连续落后计数。相邻的滚动窗口有重叠，连续提示不能视为多次独立验证。",
    ]


def files(doc, events):
    """按需导出。人工意见不进入定时发布的日报。"""
    events = [e for e in events if e["date"] <= doc["date"]]
    states = lifecycle.statuses(doc, events)
    archive = dict(date=doc["date"], snapshot=doc["snapshot"], lifecycle=doc["lifecycle"],
                   statuses=states, reviews=events)
    return (html(doc, states, events).encode(),
            json.dumps(archive, ensure_ascii=False, indent=2, allow_nan=False).encode())


_STYLE = """
*{box-sizing:border-box}body{margin:0;background:#eff4f5;color:#1a3444;font:15px/1.7 system-ui,'Microsoft YaHei',sans-serif;
font-variant-numeric:tabular-nums}main{max-width:1120px;margin:auto;padding:30px 20px 50px}
header{color:white;background:#113047;border-radius:16px;padding:24px 30px;border-top:5px solid #2dd4bf}
nav,.title,li{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
nav{color:#91e6db;font-weight:600}h1{font-size:29px;margin:18px 0 0}h2{font-size:18px;margin:0}
header p{margin:4px 0 18px;color:#d3e6ee}progress{display:block;width:100%;height:10px;accent-color:#29c1ae}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
section,article,details{background:white;border:1px solid #d6e3e8;border-radius:14px;margin-top:15px;padding:19px}
.badge{background:#e0f6f1;border-radius:6px;color:#007465;padding:2px 8px;font-weight:600;font-size:13px}
.risk{color:#8c4616;background:#fff1d8}small,footer,summary{color:#516b7c}small{font-size:13px}
dt{color:#546b79}dd{margin:0;text-align:right;font-weight:600}dl{display:grid;grid-template-columns:auto 1fr;gap:6px}
ul{padding:0;margin:10px 0 0}li{padding:10px 0;border-top:1px solid #e5edf0}
li p{margin:0;flex:1 1 340px;overflow-wrap:anywhere;white-space:pre-wrap}
summary{cursor:pointer;font-weight:600}footer{font-size:13px;margin-top:16px;overflow-wrap:anywhere}
@media(max-width:850px){.grid{grid-template-columns:1fr}main{padding:12px}header{padding:18px}}
@media print{body{background:white;font-size:11px}main{padding:0}article,section,li{break-inside:avoid}
*{print-color-adjust:exact}.grid{grid-template-columns:repeat(3,minmax(0,1fr))}h2{font-size:15px}}
"""


def html(doc, states, events):
    life = doc["lifecycle"]
    date = escape(doc["date"])
    count = sum(bool(s["task"]) for s in states.values())
    out = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width,initial-scale=1">',
           f'<title>策略复核单 · {date}</title><style>{_STYLE}</style></head><body><main>',
           f'<header><nav><span>Qstock　/　前向研究</span><time>封存日　{date}</time></nav>',
           f'<h1>策略复核单</h1><p>{escape(timetable(doc))}</p>',
           f'<progress value="{min(life["clean"], rules.WINDOW)}" max="{rules.WINDOW}"></progress>',
           f'<div class="title"><span>连续观测 {life["clean"]} 个区间　·　漏封 {life["missed"]} 日</span>'
           f'<span>待复核 {count} 组　·　人工记录 {len(events)} 条</span></div></header>']
    if life["same_parameters"]:
        out.append('<section><b>参数重合</b>　滚动组与固定国债组本期使用相同参数。历史持仓和成本仍可能不同。</section>')
    out.append('<div class="grid">')
    for account in doc["accounts"]:
        name = account["name"]
        s, state = life["groups"][name], states[name]
        style = "badge risk" if s["phase"] in (rules.WATCH, rules.REVISIT) else "badge"
        out.append(f'<article><div class="title"><h2>{escape(name)}</h2>'
                   f'<span class="{style}">{escape(s["phase"])}</span></div>'
                   f'<small>自 {escape(s["since"])} 起</small><p>{escape(s["reason"])}</p><dl>')
        for label, value in (("人工状态", state["state"]), ("复核安排", agenda(state)),
                             ("累计收益", pct(account["total"]) if doc["sessions"] else "—"),
                             (f"近 {rules.WINDOW} 日", pct(s["recent"])), ("最大回撤", f"{s['worst']:.2%}"),
                             ("累计成本", f"{s['cost']:,.2f} 元")):
            out.append(f'<dt>{label}</dt><dd>{escape(value)}</dd>')
        out.append('</dl></article>')
    out.append('</div><section><h2>人工复核记录</h2><ul>')
    for e in events:
        out.append(f'<li><div><b>{escape(e["name"])}</b>　{escape(e["before"])} → {escape(e["state"])}'
                   f'<br><small>{escape(e["created"][:19].replace("T"," "))} · 对应 {escape(e["date"])} 收盘'
                   f' · 下次 {escape(e["due"] or "—")}</small></div><p>{escape(e["note"])}</p></li>')
    if not events:
        out.append('<li>尚无人工复核记录。系统提示不会自动更改人工状态。</li>')
    out.append('</ul></section><section><h2>系统阶段变化</h2><ul>')
    for item in reversed(life["changes"]):
        out.append(f'<li><small>{escape(item["date"])}</small><b>{escape(item["name"])}</b>'
                   f'<span>{escape(item["before"] or "起点")} → {escape(item["phase"])}</span>'
                   f'<p>{escape(item["reason"])}</p></li>')
    out.append('</ul></section><details open><summary>判断依据</summary>')
    out.extend(f'<p>{escape(text)}</p>' for text in guidelines())
    out.append(f'</details><footer>共同起点 {escape(doc["inception"])}　·　快照 {escape(doc["snapshot"])}'
               f'　·　规则版本 {life["version"]}<br>仅供模拟研究。归档和复核不会触发真实委托。'
               '</footer></main></body></html>')
    return "".join(out)
