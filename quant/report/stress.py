"""个人组合静态压力回放，工作台、HTML 与明细包共用同一份结果。"""
from html import escape
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from ..analytics import macro, stress
from . import rebalance


def money(value):
    return f"{value:+,.2f}" if abs(value) >= .005 else "0.00"


def headline(d):
    return (f"{d['sampling']}　·　{d['start']} 至 {d['end']}　·　{d['horizon']} 个交易日　·　"
            f"起点{d['state']}　·　{d['triggers'] or '无已知触发项'}")


def metrics(d):
    return [("当前持仓损益", money(d["held"])), (d["selected"]+"损益", money(d["active"])),
            ("较当前增减", money(d["delta"])), ("所选方案期末权益", f"{d['equity']+d['active']:,.2f}")]


def plans(d):
    equity = d["equity"]
    return [{"方案": p["name"], "投入资金占比": f"{p['invested']/equity:.1%}",
             "同段净损益（元）": money(p["selected"]), "同段收益": f"{p['selected']/equity:+.2%}",
             "较当前（元）": money(p["delta"]), "自身最差收益": f"{p['worst']/equity:+.2%}",
             "自身最差起点": p["worst_start"], "最差 5% 均值": "—" if p["tail"] is None else f"{p['tail']/equity:+.2%}",
             "触线区间数": str(p["breaches"]), "成本（元）": f"{p['cost']:,.2f}"} for p in d["plans"]]


def funds(d):
    return [{"基金": f"{f['code']}　{f['name']}", "历史涨跌": f"{f['move']:+.2%}",
             "当前贡献（元）": money(f["held"]), "方案贡献（元）": money(f["active"]),
             "贡献变化（元）": money(f["active"]-f["held"])} for f in d["funds"]]


def decompose(d):
    return [("仓位变化", d["size"]), ("配比变化", d["mix"]), ("调仓成本", -d["cost"])]


GROUP_NOTE = ("固定使用全部有效区间，方便和上方筛选结果比较。按起点状态分组时各组互斥。"
              "同一天可以触发多个单项条件，后六行不能直接相加。")


def coverage(d):
    counts = {r["label"]: r["base_count"] for r in d["groups"]}
    total = counts[stress.ALL]
    if not total:
        return f"全部 {d['total']} 个区间中，当前持仓没有在期末触及 {d['limit']:.2%} 亏损线。"
    flagged = counts["关注"]+counts["高压"]
    return (f"当前持仓有 {total} 个区间在期末触及 {d['limit']:.2%} 亏损线。"
            f"起点为关注或高压的有 {flagged} 个，常态 {counts['常态']} 个，"
            f"资料不足 {counts[macro.UNAVAILABLE]} 个。")


def groups(d):
    def worst(value):
        return "—" if value is None else f"{value/d['equity']:+.2%}"
    return [{"起点状态或条件": r["label"], "样本数": str(r["samples"]),
             "当前触线数": str(r["base_count"]), "所选触线数": str(r["active_count"]),
             "当前最差收益": worst(r["base_worst"]), "所选最差收益": worst(r["active_worst"])}
            for r in d["groups"]]


def examples(study, d):
    starts = stress.ordered(study, d["condition"])
    rows = []
    for day in stress.distinct(study, starts):
        w = study.windows.loc[day]
        base, active = study.profits.at[day, stress.BASE], study.profits.at[day, d["selected"]]
        rows.append({"区间起点": str(day.date()), "区间终点": str(w.end.date()), "起点状态": w.state,
                     "已触发": w.triggers or "—", "当前损益（元）": money(base),
                     "所选损益（元）": money(active), "差额（元）": money(active-base)})
    return rows


def trace(study, d, paths):
    return [{"日期": str(day.date()), "当前损益（元）": money(values[stress.BASE]),
             "所选损益（元）": money(values[d["selected"]]), "当日状态": study.timeline.at[day, "state"],
             "已触发": study.timeline.at[day, "triggers"] or "—"} for day, values in paths.iterrows()]


def notes(d):
    if d["date"] != d["asof"]:
        yield f"报告生成时最近收盘日为 {d['asof']}，本次按历史估值日 {d['date']} 试算。"
    yield (f"本次用 {d['date']} 的持仓市值和现金，套用 {d['sample_start']} 起的五只 ETF 不复权收盘价变化。"
           "持仓份额固定，现金不计息，忽略区间内分红、出入金和再次调仓。结果仅供压力试算，不能代表账户历史收益或未来损失。")
    yield ("费用和滑点只在起点扣除一次。先按当前基金配比缩放投入金额，再替换为方案配比。"
           "当前全现金时，新增投资的价格损益全部计入仓位变化。每只基金的贡献不含调仓成本。")
    yield (f"共 {d['total']} 个完整区间，剔除 {d['skipped']} 个缺少收盘价或有效成交的区间。"
           f"「{d['condition']}」保留 {d['samples']} 个。亏损达到期初权益的 {d['limit']:.2%}（{d['threshold']:,.2f} 元）计为触线。"
           "触线只看区间终点。滚动区间可能重叠，次数不代表独立事件或未来概率。")
    yield ("同段比较固定起止日。自身最差按各方案分别排序，最差 5% 取样本数乘 5% 向上取整后的净收益均值。"
           "不足 20 期时隐藏该均值。互不重叠的区间按当前持仓损益从低到高逐段选取。")
    if d["context"]:
        yield (f"宏观快照采集于 {d['context']}。仅按区间起点的状态或单项条件筛选，取当地日期早于起点的境外行情。"
               f"全部样本中有 {d['unknown']} 个起点综合状态资料不足，单项已知条件仍可单独筛选。历史序列可能事后修订。")
    if d["note"]:
        yield d["note"]
    if d["omitted"]:
        yield "未形成可行组合，未纳入对照的方案包括"+"、".join(d["omitted"])+"。"
    lim, cost = d["limits"], d["costs"]
    yield (f"方案用 {lim['window']} 日估计窗口，现金最低 {lim['cash']:.1%}，单只最高 {lim['single']:.1%}，"
           f"美股合计最高 {lim['us']:.1%}，年化波动上限 {lim['volatility']:.1%}，偏离带 {lim['band']*100:g} 个百分点。"
           f"收盘风控{'开启' if lim['market'] else '关闭'}。当前持仓只用作比较，可能超过试算限额。")
    yield (f"佣金万分之 {cost['commission_rate']*1e4:g}，有佣金时单笔最低 {cost['commission_min']:g} 元，"
           f"过户费万分之 {cost['transfer_fee_rate']*1e4:g}，滑点 {cost['slippage_bps']:g} 基点。")
    ledger = f"账本最近登记日为 {d['entry']}。未登记的流水不计入估值。" if d["entry"] else "使用只读示例组合。"
    yield f"估值来自{d['market']}，行情版本 {d['snapshot']}，采集于 {d['fetched']}。{ledger}"


def _curve(d, paths):
    names = list(dict.fromkeys([stress.BASE, d["selected"]]))
    low = min(0., paths[names].min().min())
    high = max(0., paths[names].max().max())
    def y(value):
        return 15+136*(high-value)/max(high-low, .01)
    out = ['<svg viewBox="0 0 920 182" width="100%" role="img" aria-label="区间内累计损益走势">',
           f'<path d="M100 {y(0)} H908" stroke="#9aafbd" stroke-dasharray="5 4"/>']
    for v in dict.fromkeys([high, low]):
        out.append(f'<text x="1" y="{y(v)+4}" fill="#47617a" font-size="13">{v:,.0f}</text>')
    for name, color in zip(names, ("#557499", "#008675")):
        points = [(100+i*808/(len(paths)-1), y(v)) for i, v in enumerate(paths[name])]
        coords = " ".join(f"{x:.1f},{p:.1f}" for x, p in points)
        out.append(f'<polyline stroke="{color}" stroke-width="3" fill="none" points="{coords}"/>')
        for (x, p), (day, value) in zip(points, paths[name].items(), strict=True):
            out.append(f'<circle cx="{x}" cy="{p}" r="3" fill="{color}">'
                       f'<title>{escape(name)} · {day:%Y-%m-%d} · {money(value)} 元</title></circle>')
    out.append(f'<text x="100" y="178" fill="#47617a">{d["start"]}</text>'
               f'<text x="908" y="178" text-anchor="end" fill="#47617a">{d["end"]}</text></svg>')
    return "".join(out)


def html(study, d, paths):
    title = f'{d["source"]} · 历史压力测试'
    specs = "".join(f'<div><small>{escape(k)}</small><strong>{v}</strong></div>' for k, v in metrics(d))
    explain = "　＋　".join(f"{label}（{money(value)}）" for label, value in decompose(d))
    context = "".join(f"<p>{escape(line)}</p>" for line in notes(d))
    group_section = (f'<section><h2>触线区间的起点状态</h2><p>{coverage(d)}</p>'
                     f'{rebalance._table(groups(d))}<p>{GROUP_NOTE}</p></section>') if d["groups"] else ""
    return (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title>'
            f'<style>{rebalance._STYLE}</style></head><body><main><header>'
            f'<nav><b>Qstock　/　组合风险</b><span>估值日 {d["date"]}　·　金额单位为元</span></nav>'
            f'<h1>{escape(title)}</h1><p>{escape(headline(d))}</p><div class="metrics">{specs}</div></header>'
            f'<section><h2>同一段行情下的损益路径</h2><p>按估值日持仓模拟历史涨跌，结果不代表当期实际业绩。</p>'
            f'<p>期初权益 {d["equity"]:,.2f} 元　·　'
            f'<b style="color:#557499">当前持仓</b>　/　<b style="color:#008675">{escape(d["selected"])}</b>　'
            f'·　亏损线 {d["threshold"]:,.2f} 元</p>{_curve(d, paths)}'
            f'<p>{explain}　＝　差额 {money(d["delta"])} 元</p>{rebalance._table(funds(d))}</section>'
            f'<section><h2>方案比较　·　{escape(d["condition"])}　·　{d["samples"]} 个区间</h2>'
            f'<p>同段使用上方日期。自身最差的日期因方案而异。触线统计按期末损失达到 {d["limit"]:.2%} 计算。</p>'
            f'{rebalance._table(plans(d))}</section><section><h2>当前持仓表现最弱的互不重叠区间</h2>'
            f'{rebalance._table(examples(study, d))}</section>{group_section}<section><h2>所选区间逐日核对</h2>'
            f'{rebalance._table(trace(study, d, paths))}</section><section><h2>数据与计算口径</h2>'
            f'{context}</section><footer>本地静态试算，未生成委托。报告包含账户估值信息，请妥善保管。</footer></main></body></html>')


def export(study, d, paths):
    page = html(study, d, paths).encode()
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as archive:
        archive.writestr("历史压力测试.html", page)
        archive.writestr("试算摘要.json", json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False))
        def csv(name, frame):
            archive.writestr(name+".csv", frame.to_csv(index=False).encode("utf-8-sig"))
        dates = study.filters[d["condition"]]
        rows = study.windows.loc[dates, ["end", "state", "triggers"]].join(study.profits)
        rows = rows.rename(columns={"end": "终点", "state": "起点状态", "triggers": "起点触发项"})
        csv("全部入选区间净损益", rows.reset_index(names="起点"))
        csv("逐日净损益", study.timeline.loc[paths.index].join(paths).reset_index(names="日期"))
        csv("基金贡献", pd.DataFrame(d["funds"]))
        csv("方案统计", pd.DataFrame(d["plans"]))
        csv("试算持仓市值", study.amounts.reset_index(names="代码"))
        csv("回放收盘价", study.prices.reset_index(names="日期"))
        if d["groups"]:
            csv("起点状态统计", pd.DataFrame(d["groups"]))
    return page, buf.getvalue()
