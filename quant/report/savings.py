"""定投回放与长期规划的页面表格和离线导出。两类数据单独成册。"""
from html import escape
from io import BytesIO
import json
import math
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from .. import savings
from . import rebalance


def amount(value):
    return f"{value:,.2f}"


def required(value):
    return "无法通过月供实现" if value is None else amount(math.ceil(value*100-1e-7)/100)


def performance(study):
    return [{"方式": r["method"], "期末权益": amount(r["final"]), "净损益": amount(r["profit"]),
             "年化资金收益": rebalance.pct(r["xirr"]), "时间加权收益": rebalance.pct(r["twr"]),
             "最大回撤": rebalance.pct(r["drawdown"]), "平均仓位": rebalance.pct(r["exposure"]),
             "成交笔数": str(r["fills"]), "费用与滑点": amount(r["cost"]),
             "期末现金": amount(r["cash"]), "其中暂缓": amount(r["pending"])}
            for r in study.summary]


def allocation(study):
    return [("持仓市值", [r["final"]-r["cash"] for r in study.summary], "#319e9b"),
            ("暂缓资金", [r["pending"] for r in study.summary], "#e3aa50"),
            ("可用余款", [max(0., r["cash"]-r["pending"]) for r in study.summary], "#739ff5")]


def positions(study, method):
    return [{"基金": study.settings["names"][r["code"]], "份额": f"{r['shares']:,}",
             "收盘价": f"{r['price']:.3f}", "市值": amount(r["value"]),
             "暂缓资金": amount(r["pending"]), "可用余款": amount(r["loose"])}
            for r in study.holdings if r["method"] == method]


def tickets(study, method, date):
    return [{"代码": r["code"], "净值日": r["observed"] or "—", "折溢价": rebalance.pct(r["premium"]),
             "分位": rebalance.pct(r["rank"]), "当期分配": amount(r["payment"]), "本期释放": amount(r["release"]),
             "买入份额": str(r["quantity"]), "成交价": f"{r['fill']:.5f}" if r["fill"] else "—",
             "实际支出": amount(r["paid"]), "成本": amount(r["fees"]+r["slip"]),
             "暂缓余额": amount(r["pending"]), "可用余款": amount(r["loose"]), "原因": r["reason"]}
            for r in study.records if r["method"] == method and r["date"] == date]


def periods(study, method):
    records = pd.DataFrame([r for r in study.records if r["method"] == method])
    rows = []
    for day, frame in records.groupby("date"):
        values = study.daily[method].loc[day]
        rows.append({"计划日": frame.scheduled.iloc[0], "决策日": frame.signal.iloc[0], "入金日": day,
                     "入金金额": amount(frame.payment.sum()), "买入支出": amount(frame.paid.sum()),
                     "成交笔数": str(frame.quantity.gt(0).sum()), "暂缓资金": amount(frame.pending.sum()),
                     "可用余款": amount(frame.loose.sum()), "当日收盘权益": amount(values.equity)})
    return rows


def history_notes(s):
    yield (f"每月 {s['day']} 日入金，境内休市顺延到下一交易日。前一交易日收盘确定资金分配，"
           "使用已滞后 3 个交易日的折溢价。各组同日入金，每只基金独立记账，不跨基金挪用或卖出。")
    yield ("固定定投按月买入。受限暂缓在任一限制档暂停，首次不受限的定投日一并释放积存资金。"
           "分档定投在最高限制档暂停，一般限制档释放一半，正常档释放当期预算。"
           "不受限且折价或分位不高于 20% 时，最多再动用半期预算的暂缓资金。两种信号方案缺资料时暂缓。")
    yield ("暂缓余额是尚未释放的入金，可用余款是已释放但未花完的资金。"
           "有新释放时一并参与整手试算。没有有效开盘成交时保留余款。现金不计息，使用不复权行情，不另计分红。")
    costs = s["costs"]
    yield (f"按开盘价加 {costs['slippage_bps']:g} 基点模拟成交，每手 {costs['lot_size']} 份。"
           f"佣金万分之 {costs['commission_rate']*1e4:g}，每笔最低 {costs['commission_min']:g} 元，"
           f"过户费万分之 {costs['transfer_fee_rate']*1e4:g}。滑点已含在成交价中，未扣期末卖出成本。")
    yield ("资金收益按实际入金日期与期末权益求年化内部收益率，按 365 天计，不足一年时留空。"
           "每日收益以昨收权益加当日入金为分母，逐日连乘得时间加权收益。最大回撤基于该净值计算。")
    yield ("历史样本可能包含事后修订。回放结果不代表个人账本收益，不向长期测算传入历史收益率。")


def scenarios(result):
    return [{"情景": r["name"], "年收益假设": f"{r['rate']:.1%}", "累计本金": amount(r["deposits"]),
             "期末名义资产": amount(r["total"]), "折合今天购买力": amount(r["real"]),
             "较目标差额": f"{r['gap']:+,.2f}", "所需起始月供": required(r["payment"]),
             "期末达标": "是" if r["achieved"] else "否"} for r in result["scenarios"]]


def annual(result, name):
    return [{"年份": str(row["month"]//12), "当年月供": amount(row["payment"]),
             "累计本金": amount(row["deposits"]), "累计增值": amount(row["gain"]),
             "名义资产": amount(row["total"]), "折合今天购买力": amount(row["real"]),
             "当年名义目标": amount(row["target"])} for row in result["paths"][name][11::12]]


def goal_notes(result):
    p = result["plan"]
    yield (f"初始资产 {p['initial']:,.2f} 元（{result.get('initial_source', '规划参数')}），"
           f"起始月供 {p['monthly']:,.2f} 元，每满一年调整 {p['step']:+.1%}。"
           f"期限 {p['years']} 年，目标按今天的购买力计为 {p['goal']:,.2f} 元。")
    yield (f"假设扣费后年收益 {p['annual']:.1%}，年通胀 {p['inflation']:.1%}。按有效年率折算月率。"
           "先计当月增长，再在月末入金。累计本金包括初始资产。实际购买力按通胀折回起点。")
    yield (f"下跌情景在第 1 年或最后一年的第 12 个月，在当月入金前额外下跌 {p['shock']:.1%}，"
           f"其余月份沿用基准假设。停投情景仅在第 {(p['years']+1)//2} 年暂停，其他年份仍按原递增节奏入金。")
    yield ("所需月供按各情景的目标终值反求，保留到分并向上取整。"
           "各情景都是假设，不代表收益承诺、市场预测或达标概率。")


def _layout(title, subtitle, metrics, sections, notes):
    cards = "".join(f"<div><small>{escape(k)}</small><strong>{escape(v)}</strong></div>" for k, v in metrics)
    body = "".join(f"<section><h2>{escape(name)}</h2>{content}</section>" for name, content in sections)
    text = "".join(f"<p>{escape(note)}</p>" for note in notes)
    return (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>{escape(title)}</title>'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><style>{rebalance._STYLE}</style></head>'
            f'<body><main><header><nav>Qstock　/　ETF 定投与财富规划<span>金额单位为元</span></nav>'
            f'<h1>{escape(title)}</h1><p>{escape(subtitle)}</p><div class="metrics">{cards}</div></header>'
            f'{body}<section><h2>计算口径</h2>{text}</section><footer>本地研究试算，未创建账户或发送委托。</footer>'
            '</main></body></html>').encode()


def _package(title, page, data, frames):
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        z.writestr(title+".html", page)
        z.writestr("计算摘要.json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
        for name, frame in frames.items():
            z.writestr(name+".csv", frame.to_csv(index=False).encode("utf-8-sig"))
    return page, buf.getvalue()


def history_export(study):
    s = study.settings
    m = s["market"]
    title = "ETF定投对照"
    weights = "　".join(f"{c} {w:.1%}" for c, w in s["weights"].items())
    parts = allocation(study)
    bars = []
    for i, name in enumerate(savings.METHODS):
        total = study.summary[i]["final"]
        bars.append(f"<h3>{name}</h3><div class='bar'>")
        bars.extend(f'<i title="{label} {amount(values[i])}" style="width:{values[i]/total:.5%};background:{color}"></i>'
                    for label, values, color in parts)
        bars.append('</div><div class="legend">'+"".join(
            f'<span><i class="key" style="background:{color}"></i>{label} {amount(values[i])}</span>'
            for label, values, color in parts)+'</div>')
    sections = [("同额入金对照", rebalance._table(performance(study))), ("期末资金去向", "".join(bars))]
    for name in savings.METHODS:
        sections.append((name, "<h3>期末持仓</h3>"+rebalance._table(positions(study, name))+
                         "<h3>逐期现金流</h3>"+rebalance._table(periods(study, name))))
    page = _layout(title, weights, [("每月入金", amount(s["monthly"])), ("实际期数", str(s["periods"])),
                   ("累计入金", amount(study.summary[0]["deposits"])), ("估值日", s["end"])], sections,
                   [f"{s['start']} 至 {s['end']}，{m['source']}，行情版本 {m['key']}，采集于 {m['fetched']}。",
                    *history_notes(s)])
    daily = study.daily.copy()
    daily.columns = ["_".join(c) for c in daily]
    return _package(title, page, dict(settings=s, summary=study.summary),
                    {"逐日权益": daily.reset_index(names="日期"), "逐笔分配与成交": pd.DataFrame(study.records),
                     "期末持仓": pd.DataFrame(study.holdings)})


def goal_export(result):
    title = "长期财富规划"
    base = result["scenarios"][0]
    rows = result["paths"][base["name"]]
    ceiling = max(result["plan"]["goal"], result["plan"]["initial"],
                  max(r[k] for k in ("total", "target", "deposits") for r in rows))
    out = ['<svg viewBox="0 0 900 218" width="100%" role="img" aria-label="基准资产与目标走势">']
    for i, (k, label, color) in enumerate((("target", "目标随通胀变化", "#b67420"),
                                           ("deposits", "累计本金", "#5775b3"), ("total", "名义资产", "#15877e"))):
        values = [result["plan"]["goal" if k == "target" else "initial"]]+[r[k] for r in rows]
        points = " ".join(f"{15+865*j/len(rows):.2f},{185-146*v/ceiling:.2f}" for j, v in enumerate(values))
        out.append(f'<text x="{15+i*290}" y="20" fill="{color}">{label}　{amount(values[-1])}</text>'
                   f'<polyline points="{points}" stroke="{color}" stroke-width="3" fill="none"/>')
    out.append(f'<text x="15" y="210">起点</text><text x="880" y="210" text-anchor="end">'
               f'第 {result["plan"]["years"]} 年</text></svg>')
    sections = [("基准情景 · 本金、资产与目标", "".join(out)),
                ("不同假设下的期末结果", rebalance._table(scenarios(result))),
                ("基准情景逐年核对", rebalance._table(annual(result, base["name"])))]
    page = _layout(title, "目标按今天的购买力设定，收益率为独立输入假设。",
                   [("名义目标", amount(base["target"])), ("期末名义资产", amount(base["total"])),
                    ("折合今天购买力", amount(base["real"])), ("所需起始月供", required(base["payment"]))],
                   sections, goal_notes(result))
    months = [dict(scenario=name, **r) for name, rows in result["paths"].items() for r in rows]
    return _package(title, page, dict(plan=result["plan"], scenarios=result["scenarios"],
                                      initial_source=result.get("initial_source", "规划参数")),
                    {"逐月推演": pd.DataFrame(months)})
