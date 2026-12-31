"""再平衡报告。HTML、工作台和 CSV 共用同一套已对账的持仓与交易明细。"""
from __future__ import annotations

from html import escape
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from .. import rebalance
from ..analytics import allocation as alloc


def pct(v):
    return "—" if v is None else f"{v:.2%}"


def constraints(doc):
    parts = "　·　".join(f"{label} {cap:.1%}" for label, cap in doc["caps"].items())
    return f"总仓位取各上限中的最低值。{parts}。单只、分组和波动约束仍可能进一步降仓。"


def comparison(doc):
    return [dict(方案=p["name"], 试算仓位=pct(p["exposure"]), 年化波动=pct(p["volatility"]),
                 持仓部分波动=pct(p["invested_vol"]), 美股组合=pct(p["us"]), 单只最大=pct(p["largest"]), 双边换手=pct(p["turnover"]),
                 成本=f"{p['cost']:,.2f}", 剩余现金=f"{p['cash']:,.2f}",
                 限制检查="、".join(p["issues"]) or "通过") for p in doc["plans"]]


def positions(doc, plan):
    rows = []
    for f, p in zip(doc["funds"], plan["positions"], strict=True):
        rows.append(dict(基金=f["name"], 代码=p["code"], 当前=pct(p["held"]), 初配=pct(p["wish"]),
                         约束目标=pct(p["target"]), 待调百分点=f"{100*(p['target']-p['held']):+.2f}",
                         试算=pct(p["weight"]), 调前份额=f"{p['initial']:,}", 调后份额=f"{p['final']:,}",
                         说明=p["reason"]))
    return rows


def tickets(plan):
    return [dict(代码=o["code"], 方向="买入" if o["side"] == "buy" else "卖出", 份额=f"{o['shares']:,}",
                 收盘=f"{o['close']:.3f}", 含滑点价=f"{o['fill']:.5f}", 成交额=f"{o['gross']:,.2f}",
                 佣金=f"{o['commission']:.2f}", 过户费=f"{o['transfer']:.2f}", 印花税=f"{o['stamp']:.2f}",
                 滑点=f"{o['slippage']:.2f}",
                 现金变动=f"{o['change']:+,.2f}", 结余=f"{o['balance']:,.2f}") for o in plan["orders"]]


def risk_rows(doc, plan):
    rows = []
    for f, prev, new in zip(doc["funds"], doc["plans"][0]["positions"], plan["positions"], strict=True):
        rows.append(dict(基金=f["name"], 代码=f["code"], 历史年化波动=pct(f["volatility"]),
                         预算占比=pct(f["budget"]), 当前风险贡献=pct(prev["contribution"]),
                         试算风险贡献=pct(new["contribution"]), 历史溢价=pct(f["premium"]), 溢价规则=f["restriction"]))
    return rows


def scenarios(doc, shocks):
    results = []
    for p in doc["plans"]:
        s = rebalance.stress(p, shocks)
        results.append(dict(方案=p["name"], 价格冲击=f"{s['impact']:+,.2f}", 含成本净损益=f"{s['net']:+,.2f}",
                            相对原权益=pct(s["net"]/doc["equity"]), 情景权益=f"{s['equity']:,.2f}"))
    return results


def assumptions(d):
    lim, cost = d["limits"], d["costs"]
    yield (f"{d['source']}　·　{d['market']}　·　观察期 {d['start']} 至 {d['date']}。"
           f"最近登记日 {d['entry'] or '示例'}。未录入的交易、分红和出入金不计入试算。")
    yield (f"现金最低 {lim['cash']:.0%}，单只最高 {lim['single']:.0%}，三只美股 ETF 合计最高 {lim['us']:.0%}，"
           f"年化波动上限 {lim['volatility']:.0%}，调仓偏离带 {lim['band']*100:g} 个百分点。")
    yield (f"收盘风控{'开启' if lim['market'] else '关闭'}。市场状态 {d['state']}，"
           f"VIX {d['vix']:.2f}（{d['vix_date']}），溢价观测日 {d['premium_date']}，账户回撤 {d['drawdown']:.2%}。"
           "开启时叠加强弱、VIX、回撤和溢价限制。超过限额的部分留作现金。")
    yield (f"使用 {lim['window']} 个完整日收益和 252 日年化系数。优化时将样本协方差向对角阵收缩 10%，"
           "限额检查和风险展示采用原样本。最小方差按可用仓位求解，风险预算按方差贡献分配，约束和取整可能改变贡献。")
    yield (f"假设佣金万分之 {cost['commission_rate']*1e4:g}，有佣金时单笔最低 {cost['commission_min']:g} 元，"
           f"过户费万分之 {cost['transfer_fee_rate']*1e4:g}，滑点 {cost['slippage_bps']:g} 基点。"
           f"每手 {cost['lot_size']} 份。假设全部份额可卖，清仓可含零头，卖出资金可当次使用。")
    yield ("持仓部分波动先剔除现金，再按各基金在持仓中的占比计算。用收盘价估算，先卖后买。"
           "滑点已计入成交价。双边换手为买卖成交额之和除以原权益。目标清零或超限时不受偏离带保护。"
           "历史波动和冲击情景不预测未来。试算不生成真实委托。")


def _table(rows):
    if not rows:
        return '<p>没有模拟委托。</p>'
    head = ''.join(f'<th>{escape(c)}</th>' for c in rows[0])
    body = ''.join('<tr>'+''.join(f'<td>{escape(v)}</td>' for v in row.values())+'</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


_STYLE = """
*{box-sizing:border-box}body{margin:0;background:#eff4f6;color:#15334a;font:14px/1.7 system-ui,'Microsoft YaHei',sans-serif;
font-variant-numeric:tabular-nums}main{max-width:1240px;margin:auto;padding:26px 18px 42px}
header{background:#112f45;color:white;border-radius:16px;padding:24px 28px;border-top:5px solid #23bcab}
nav,.metrics,.label{display:flex;justify-content:space-between;gap:16px;align-items:center;flex-wrap:wrap}
nav{color:#8fe2d9;font-weight:600}h1{margin:18px 0 3px;font-size:28px}h2{margin:0;font-size:18px}
header p{color:#daebf3;margin:4px 0 20px}strong{font-size:22px;display:block}small{color:#bdd4df}
section,details{background:white;margin:14px 0;border:1px solid #d9e4eb;border-radius:14px;padding:18px 22px}
summary{cursor:pointer;font-size:17px;font-weight:650}p,footer{color:#547080}footer{overflow-wrap:anywhere}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:13px}
th,td{text-align:right;padding:9px 8px;border-bottom:1px solid #e7eef2}th{background:#f2f6f8;color:#506778}
td:first-child,th:first-child{text-align:left;font-weight:600}h3{margin:16px 0 8px;font-size:15px}
.bar{display:flex;height:15px;background:#e2edf2;border-radius:6px;overflow:hidden}.bar i{display:block}
.legend{display:flex;flex-wrap:wrap;gap:12px;margin:5px 0 12px;font-size:12px}.key{display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:4px}
.alert{color:#8c4c14;background:#fff1db;padding:9px 14px;border-radius:6px}
@media(max-width:700px){main{padding:10px}header,section,details{padding:14px}h1{font-size:23px}}
@media print{*{print-color-adjust:exact}body{background:white}main{padding:0}th,td{padding:4px;font-size:9px}table{white-space:normal}tr,h3,.bar{break-inside:avoid}}
"""


def _bar(plan):
    colors = ("#15877e", "#3d75b4", "#9a72c4", "#e7953e", "#59adbf", "#cedee7")
    slices = [(p["code"], p["weight"]) for p in plan["positions"]] + [("现金", 1-plan["exposure"])]
    bars, legend = [], []
    for color, (code, weight) in zip(colors, slices):
        if weight <= 1e-10:
            continue
        bars.append(f'<i style="background:{color};width:{100*weight:.5f}%"></i>')
        legend.append(f'<span><i class="key" style="background:{color}"></i>{escape(code)} {weight:.1%}</span>')
    return '<div class="bar">'+''.join(bars)+'</div><div class="legend">'+''.join(legend)+'</div>'


def html(doc, selected, shocks):
    active = next(p for p in doc["plans"] if p["name"] == selected)
    day = escape(doc["date"])
    title = f"{escape(doc['source'])} · 再平衡试算"
    out = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width,initial-scale=1">',
           f'<title>{title} · {day}</title><style>{_STYLE}</style></head><body><main>',
           f'<header><nav><span>Qstock　/　配置研究</span><time>{day} 收盘</time></nav><h1>{title}</h1>',
           f'<p>{escape(doc["market"])}　·　{escape(doc["state"])}　·　选中 {escape(selected)}　·　仅供本地模拟</p>',
           '<div class="metrics">']
    for name, value in [("原账户权益（元）", f"{doc['equity']:,.2f}"), ("有效仓位上限", pct(doc["ceiling"])),
                        ("试算年化波动", pct(active["volatility"])), ("预计成本（元）", f"{active['cost']:,.2f}")]:
        out.append(f'<div><small>{name}</small><strong>{value}</strong></div>')
    out.append('</div></header>')
    if doc["date"] != doc["asof"]:
        out.append(f'<p class="alert">历史试算　·　生成时最近应到 {escape(doc["asof"])}</p>')
    out.append(f'<section><h2>方案对比</h2><p>{escape(next(assumptions(doc)))}</p>'
               f'<p>{escape(constraints(doc))}</p>{_table(comparison(doc))}')
    for plan in (doc["plans"][0], active) if selected != alloc.HOLD else [active]:
        out.append(f'<h3>{escape(plan["name"])}</h3>{_bar(plan)}')
    out.append('</section>')
    for p in sorted(doc["plans"], key=lambda a: a["name"] != selected):
        opened = " open" if p["name"] == selected else ""
        out.append(f'<details{opened}><summary>{escape(p["name"])}　·　{len(p["orders"])} 笔试算</summary>')
        if p["issues"]:
            out.append('<p class="alert">'+escape("、".join(p["issues"]))+'</p>')
        if p["retry"] > 0:
            out.append('<p>为满足限额，已取消偏离带并按扣费后权益重新取整。</p>')
        out.append(f'<p>显性费用 {p["fees"]:,.2f} 元　·　滑点 {p["slippage"]:,.2f} 元　·　'
                   f'试算权益 {p["equity"]:,.2f} 元　·　剩余现金 {p["cash"]:,.2f} 元</p>')
        out.append(_table(positions(doc, p))+'<h3>模拟调仓明细</h3>'+_table(tickets(p))+'</details>')
    out.append(f'<section><h2>风险贡献　·　{escape(selected)}</h2><p>贡献可为负数，空仓时无贡献占比。</p>')
    out.append(_table(risk_rows(doc, active))+'<h3>压力测试</h3><p>')
    out.append("　".join(f'{escape(c)} {x:+.1%}' for c, x in shocks.items())+'</p>')
    out.append(_table(scenarios(doc, shocks))+'</section><section><h2>数据与假设</h2>')
    out.extend(f'<p>{escape(t)}</p>' for t in assumptions(doc))
    out.append(f'</section><footer>快照 {escape(doc["snapshot"])}　·　采集 {escape(doc["fetched"])}'
               '</footer></main></body></html>')
    return "".join(out)


def export(doc, selected, shocks):
    page = html(doc, selected, shocks).encode()
    data = dict(doc, selected=selected, shocks=shocks)
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        z.writestr("再平衡试算.html", page)
        z.writestr("计算明细.json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode())
        for key, title in (("positions", "持仓"), ("orders", "模拟调仓")):
            rows = [dict(plan=p["name"], **r) for p in doc["plans"] for r in p[key]]
            if rows:
                z.writestr(title+".csv", pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"))
        codes = [f["code"] for f in doc["funds"]]
        corr = pd.DataFrame(doc["correlation"], index=codes, columns=codes)
        z.writestr("收益相关性.csv", corr.to_csv().encode("utf-8-sig"))
    return page, buf.getvalue()
