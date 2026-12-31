"""估值页面、离线简报与逐次建仓明细。"""
from html import escape
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from .. import entry
from ..analytics.environment import PREMIUM
from ..strategy.allocation import US
from . import rebalance


def board(market):
    return [{"代码": d["code"], "基金": d["name"], "收盘价": f"{d['close']:.3f}",
             "信号观测日": d["observed"], "观测折溢价": f"{d['premium']:+.2%}",
             "历史分位": f"{d['rank']:.1%}", "历史中位": f"{d['median']:+.2%}",
             "回到中位时价格变化": f"{d['reversion']:+.2%}", "原策略规则": d["rule"]}
            for d in (f.overview for f in market.funds.values())]


def pairs(market):
    return [{"代码": d["code"], "最新配对日": d["latest"], "同日收盘价": f"{d['latest_price']:.3f}",
             "单位净值": f"{d['latest_nav']:.4f}", "配对折溢价": f"{d['latest_premium']:+.2%}",
             "有效信号数": str(d["signals"]), "预热配对": str(d["warmup"]), "重叠核对": str(d["overlap"]),
             "来源提示": d["note"] or "已核对"} for d in (f.overview for f in market.funds.values())]


def changes(fund):
    def rate(v):
        return "—" if v is None else f"{v:+.2%}"
    return [{"区间": f"{r['days']} 日", "起点": r["start"], "终点": r["end"],
             "价格涨跌": rate(r["price"]), "人民币净值涨跌": rate(r["nav"]),
             "折溢价贡献": f"{100*r['impact']:+.2f} 个百分点", "美元兑人民币": rate(r["fx"]),
             "假设剔除汇率后": rate(r["residual"])} for r in fund.changes]


def scenarios(rows):
    return [{"情景": r["label"], "假设净值": f"{r['nav']:.4f}", "折溢价": f"{r['premium']:+.2%}",
             "情景价格": f"{r['price']:.4f}", "较观测价": f"{r['change']:+.2%}",
             "每百份变化（元）": f"{r['per_lot']:+,.2f}"} for r in rows]


def stats(rows):
    return [{"方式": r["method"], "平均收益": f"{r['mean']:+.2%}", "中位收益": f"{r['median']:+.2%}",
             "最差收益": f"{r['worst']:+.2%}", "平均收益差": f"{r['delta']*100:+.2f} 个百分点",
             "胜 / 负": "基准" if r["method"] == entry.NOW else f"{r['better']} / {r['worse']}",
             "全程空仓": str(r["idle"]), "平均投入比例": f"{r['deployed']:.1%}",
             "平均成本（元）": f"{r['cost']:,.2f}"} for r in rows]


def cross(studies, *, independent=False):
    rows = []
    for code, study in studies.items():
        n, summary = entry.independent(study) if independent else (len(study.cases), study.summary)
        rows.append({"基金": code, "样本数": str(n),
                     **{name: f"{r['mean']:+.2%}" for name, r in zip(entry.METHODS, summary)},
                     "等待组空仓": str(summary[-1]["idle"]) if n else "—"})
    return pd.DataFrame(rows).reindex(columns=["基金", "样本数", *entry.METHODS, "等待组空仓"]).fillna("—").to_dict("records")


def collection(market, studies, pages):
    """五份单基金明细另按原精度打包，汇总只做横向展示，不合并不同基金的样本。"""
    m = market.meta
    s = next(iter(studies.values())).settings
    subtitle = (f'{s["condition"]}　·　每期 {s["cash"]:,.0f} 元　·　{s["horizon"]} 个交易日　·　'
                f'滑点 {s["slip"]:g} 基点')
    out = [f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>五只 ETF 估值与建仓对照</title>'
           f'<meta name="viewport" content="width=device-width,initial-scale=1"><style>{rebalance._STYLE}</style>'
           f'</head><body><main><header><nav><b>Qstock　/　ETF 研究</b>收盘日 {m["day"]}</nav>'
           f'<h1>五只 ETF 估值与建仓对照</h1><p>{escape(subtitle)}</p></header>',
           _section("估值信号", board(market), "回到历史中位时假设配对观测日的单位净值不变。"),
           _section("同日配对核对", pairs(market), NOTES[0])]
    if s["overlap"]:
        out.append(_section("滚动区间的平均收益", cross(studies),
                            "每只基金单独筛选起点。不同基金的样本日期不同，表中数字不能直接视为同一时期的组合收益。"))
    out.append(_section("剔除重叠区间后的平均收益", cross(studies, independent=True),
                        "按时间顺序保留互不重叠的收益区间。两表差异大或样本很少时，结论可能受少数行情影响。"))
    links = "".join(f'<p><a href="{escape(path.name)}">{code}　{escape(market.funds[code].overview["name"])}'
                    f'　·　查看详细研究</a></p>' for code, path in pages.items())
    out.append(f'<section><h2>单只基金详报</h2>{links}</section><section><h2>研究口径</h2>')
    out.extend(f"<p>{escape(line)}</p>" for line in NOTES[1:])
    out.append(f'</section><footer>{escape(m["source"])} · 采集于 {escape(m["fetched"])}</footer></main></body></html>')
    page = "".join(out).encode()
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        z.writestr("五只ETF研究总览.html", page)
        for path in pages.values():
            z.write(path, path.name)
            z.write(path.with_suffix(".zip"), path.with_suffix(".zip").name)
    return page, buf.getvalue()


def positions(case):
    return [{"方式": name, "成交批数": str(len(r["orders"])), "份额": f"{r['shares']:,}",
             "剩余现金": f"{r['cash']:,.2f}", "费用与滑点": f"{r['cost']:,.2f}",
             "期末权益": f"{r['final']:,.2f}", "收益": f"{r['net']:+.2%}", "说明": r["reason"] or "已成交"}
            for name, r in case["runs"].items()]


def tickets(case):
    return [{"方式": name, "决策日": o["signal"], "成交日": o["date"], "开盘价": f"{o['price']:.3f}",
             "模拟成交价": f"{o['fill']:.5f}", "份额": str(o["shares"]), "显性费用": f"{o['fees']:.2f}",
             "滑点": f"{o['slip']:.2f}", "成交后现金": f"{o['balance']:,.2f}"}
            for name, run in case["runs"].items() for o in run["orders"]]


def sample_text(study):
    s = study.settings
    mode = "滚动区间，样本可能重叠" if s["overlap"] else "按先后顺序排除重叠区间"
    return (f"{s['condition']}　·　{s['samples']} 个样本　·　{mode}。每期预算 {s['cash']:,.0f} 元，"
            f"持有期 {s['horizon']} 个交易日，滑点 {s['slip']:g} 基点。"
            f"缺少起点信号 {s['missing']} 期，行情缺口 {s['gaps']} 期，条件排除 {s['filtered']} 期，"
            f"重叠排除 {s['skipped']} 期。")


NOTES = (
    "按同一日期的不复权收盘价除以单位净值再减一。信号滞后 3 个境内交易日，分位只用观测日前 252 对有效数据。"
    "固定延迟近似披露时点，配对折溢价仅供事后核对。不同市场收盘时间有差异，历史净值可能修订。",
    "沿用原策略规则。正溢价且分位达到 80% 或溢价达到 20% 时禁止加仓，"
    "正溢价且分位达到 95% 或溢价达到 30% 时禁加且目标减半。当前折价不受限。",
    "净值变化与折溢价贡献合计为价格变化，交互项归入折溢价。美股组假设完全暴露于美元，"
    "用同日美元兑人民币变化从人民币净值中反推剩余变化。缺少任一端报价时留空。汇率已含在净值假设中，不重复加总。",
    "每个起点独立试算。一次买入在下一交易日开盘使用全部预算。分四批在第 1、6、11、16 个交易日开盘"
    "各释放四分之一预算，余款结转。等待组从起点起最多观察 10 个收盘，首次不受限后次日开盘买入，"
    "资料不足时继续等。未解除限制则全程持有现金，所有方案在同一日期结束。",
    "按开盘价加滑点折算整手，假设可成交，计入佣金和过户费。期末按收盘价估值，不做卖出，不计现金收益、分红和额外资金。"
    "平均投入比例按实际支出与占用天数计算。胜负和平均收益差以一次买入为基准，持平不计胜负。",
    "这是静态估值情景和历史研究，无法确定实时净值或未来收益。未写入账户、变更策略或发送委托。",
)


def _section(title, rows, note=""):
    table = rebalance._table(rows) if rows else "<p>没有可用样本。</p>"
    return f"<section><h2>{escape(title)}</h2><p>{escape(note)}</p>{table}</section>"


def html(market, fund, study, scenarios_data, case):
    m, d = market.meta, fund.overview
    name = escape(d["code"]+"　"+d["name"])
    summary = [("观测折溢价", f"{d['premium']:+.2%}"), ("历史分位", f"{d['rank']:.1%}"),
               ("回到净值时价格变化", f"{d['parity']:+.2%}"), ("原策略规则", d["rule"])]
    cards = "".join(f'<div><small>{k}</small><strong>{v}</strong></div>' for k, v in summary)
    out = [f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>{name} · 估值与建仓</title>'
           f'<meta name="viewport" content="width=device-width,initial-scale=1"><style>{rebalance._STYLE}</style>'
           f'</head><body><main><header><nav><b>Qstock　/　ETF 估值与建仓时机</b>收盘日 {m["day"]}</nav>'
           f'<h1>{name}</h1><p>信号观测日 {d["observed"]}　·　同日收盘 {d["price"]:.3f}　·　'
           f'单位净值 {d["nav"]:.4f}　·　仅供历史研究</p><div class="metrics">{cards}</div></header>',
           _section("五只 ETF 的信号对照", board(market), "回到历史中位的情景保持观测日净值不变。"),
           _section("最新同日配对", pairs(market), NOTES[0]),
           _section("价格变化拆分", changes(fund), NOTES[2]),
           _section("折溢价回落情景", scenarios(scenarios_data), scenario_text(fund, scenarios_data)),
           _section("建仓时机对照", stats(study.summary), sample_text(study))]
    if study.settings["overlap"] and study.cases:
        n, rows = entry.independent(study)
        out.append(_section("剔除重叠区间后", stats(rows),
                            f"按日期由早到晚保留 {n} 期。样本数较少时不宜据此选择建仓方式。"))
    if case:
        out.append(_section("单期复盘", positions(case), case_text(case)))
        if tickets(case):
            out.append(_section("模拟成交明细", tickets(case)))
    out.append("<section><h2>计算口径</h2>"+"".join(f"<p>{escape(n)}</p>" for n in NOTES)+"</section>")
    out.append(f'<footer>{escape(m["source"])} · {escape(m["key"])} · 采集于 {escape(m["fetched"])}'
               f' · 汇率采集 {escape(m["fx_fetched"] or "—")} {escape(m["fx_note"])}</footer></main></body></html>')
    return "".join(out)


def case_text(case):
    return (f"{case['start']} 至 {case['end']}　·　起点信号取自 {case['observed']}　·　"
            f"折溢价 {case['premium']:+.2%}　·　分位 {case['rank']:.1%}　·　{PREMIUM[case['tier']]}")


def scenario_text(fund, rows):
    d = fund.overview
    assumptions = (f"假设美元资产变化 {rows[0]['move']:+.2%}，美元兑人民币变化 {rows[0]['fx']:+.2%}。"
                   if fund.code in US else "")
    return (f"以 {d['observed']} 的配对收盘价 {d['price']:.3f} 为比较基准。"
            f"{assumptions}人民币单位净值变化 {rows[0]['nav']/d['nav']-1:+.2%}，未计交易费用。")


def export(market, fund, study, scenarios_data, case=None):
    if case is None and study.cases:
        case = study.cases[-1]
    page = html(market, fund, study, scenarios_data, case).encode()
    data = dict(meta=market.meta, board=[f.overview for f in market.funds.values()],
                settings=study.settings, changes=fund.changes, scenarios=scenarios_data,
                summary=study.summary, selected=case)
    n, summary = entry.independent(study)
    data["nonoverlap"] = dict(samples=n, summary=summary)
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        z.writestr("估值与建仓.html", page)
        z.writestr("研究摘要.json", json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))
        def csv(name, frame):
            z.writestr(name+".csv", frame.to_csv(index=False).encode("utf-8-sig"))
        csv("行情与滞后信号", fund.frame.reset_index(names="日期"))
        if len(fund.seed):
            csv("预热配对", fund.seed.reset_index(names="日期"))
        if case:
            csv("所选区间收益路径", entry.path(fund, study, case).reset_index(names="日期"))
        rows, orders = [], []
        for c in study.cases:
            for name, r in c["runs"].items():
                rows.append({**{k: v for k, v in c.items() if k != "runs"},
                             **{k: v for k, v in r.items() if k != "orders"}})
                orders.extend(dict(start=c["start"], method=name, **o) for o in r["orders"])
        if rows:
            csv("逐期对照", pd.DataFrame(rows))
        if orders:
            csv("模拟成交", pd.DataFrame(orders))
    return page, buf.getvalue()
