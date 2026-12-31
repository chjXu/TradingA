"""全球监测与对照报告。表格口径供工作台和离线导出共用。"""
from html import escape
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from ..analytics.macro import MAX_AGE, RATES, RULES
from ..data.macro import CONTEXT, MARKETS, NAMES


def level(key, item):
    if not item:
        return "—"
    if key in RATES or key in CONTEXT:
        return f"{item['value']:.2f}%"
    return format(item["value"], ",.4f" if key == "cny" else ",.2f")


def change(key, value):
    if value is None:
        return "—"
    return f"{value:+.1f} bp" if key in RATES else f"{value:+.2%}"


def market_rows(doc):
    rows = []
    for key, info in MARKETS.items():
        item = doc["levels"].get(key, {})
        state = ("缺失" if not item else "过期" if not item["valid"] else
                 "沿用缓存" if key in doc["errors"] else "可用")
        rows.append({"市场": info.name, "观测日": item.get("observed", "—"), "水平": level(key, item),
                     "单位": info.unit, **{f"近 {n} 期": change(key, item.get(f"move{n}")) for n in (1, 5, 20)},
                     "状态": state})
    return rows


def flag_rows(doc):
    return [{"监测项": key, "状态": {1: "触发", 0: "未触发", None: "资料不足"}[doc["flags"][key]],
             "判断条件": rule} for key, (_, rule) in RULES.items()]


def context_rows(doc):
    rows = []
    for key, label in CONTEXT.items():
        item = doc["background"].get(key, {})
        period = item.get("observed", "—")
        rows.append({"经济指标": label, "观测期": period if key == "effr" else period[:7],
                     "水平": level(key, item), "状态": "缺失" if not item else "过期" if not item["valid"]
                     else "沿用缓存" if key in doc["errors"] else "采集时可见"})
    return rows


def comparisons(meta):
    return [{"方案": p["name"], "滑点": f"{p['slip']} bp", "累计收益": f"{p['total']:+.2%}",
             "最大回撤": f"{p['drawdown']:.2%}", "平均仓位": f"{p['exposure']:.2%}",
             "交易成本（元）": f"{p['cost']:,.2f}", "成交笔数": str(p["trades"])} for p in meta["summary"]]


def comparison_text(meta):
    a, b = meta["summary"][:2]
    return (f"{meta['start']} 至 {meta['end']} 的 {meta['intervals']} 个区间中，"
            f"{meta['tightened']} 期附加上限低于 100%，{meta['missing']} 期资料不足，沿用原规则。"
            f"在 2 基点滑点下，附加限制相对原策略的收益差为 {(b['total']-a['total'])*100:+.2f} 个百分点，"
            f"最大回撤幅度变化为 {(abs(b['drawdown'])-abs(a['drawdown']))*100:+.2f} 个百分点。")


def periods(meta):
    return [{"区间": r["label"], "方案": r["name"], "起点": r["start"], "截止": r["end"],
             "收益": f"{r['total']:+.2%}", "区间最大回撤": f"{r['drawdown']:.2%}"} for r in meta["periods"]]


def grouped(meta):
    return [{"当日状态": r["state"], "样本数": str(r["count"]), "原策略次日均值": f"{r['base']:+.3%}",
             "附加限制次日均值": f"{r['overlay']:+.3%}", "原策略最差单日": f"{r['worst']:+.2%}"}
            for r in meta["grouped"]]


def corr_rows(experiment):
    rows = []
    for key, row in experiment["corr"].iterrows():
        rows.append({"外部市场": NAMES[key], "有效区间": str(experiment["counts"][key]),
                     **{c: f"{x:+.2f}" if pd.notna(x) else "—" for c, x in row.items()}})
    return rows


IMPACT_NOTE = ("按收盘时每项条件是否触发，分组统计 ETF 从当日收盘到下一交易日收盘的收益。"
               "排除条件未知和未到下一收盘日的样本。各组少于 5 期时隐藏该组统计。"
               "同一条件可连续触发，样本可能重叠，仅用于描述历史。")


def impact_rows(experiment, fund=None):
    def pct(value):
        return "—" if value is None else f"{value:+.3%}"

    rows = []
    for r in experiment["impacts"]:
        if fund is not None and fund != r["code"]:
            continue
        rows.append({"ETF": r["code"], "条件": r["label"], "触发期数": str(r["active"]),
                     "触发后均值": pct(r["mean"]),
                     "触发后下跌占比": "—" if r["losses"] is None else f"{r['losses']:.1%}",
                     "未触发期数": str(r["inactive"]), "未触发后均值": pct(r["other"])})
    return rows


def title(experiment):
    if not experiment:
        return "全球宏观监测"
    return "跨市场策略对照" if "meta" in experiment else "跨市场ETF联动"


NOTES = (
    f"按境内收盘日回看。统一只用日期严格早于当日的境外行情，超过 {MAX_AGE} 个自然日视为过期。"
    "各市场先在自身观测序列上计算变化。收益率变化按基点计，其他市场按相对变化计。",
    "六组条件各计一次。触发 0 至 1 项为常态，2 项为关注，3 项以上为高压。任一组资料不足时不作综合判断。"
    "黄金、2 年期美债和经济背景数据不计入压力项数。",
    "仅在对照实验里，关注时将权益上限收紧至 60%，高压时收紧至 30%，与原上限取低值。"
    "每组从 10 万元现金开始，收盘决策，次日开盘模拟撮合，计入手续费和滑点。未调整个人账本或三组前向策略。",
    "使用当前快照的历史序列，可能含事后修订。期货连续报价可能有换月跳变。"
    "按日期滞后是研究假设，并非当时逐笔采集记录。经济指标按采集时所见展示，未用于历史信号。",
)


def _table(rows):
    head = "".join(f"<th>{escape(h)}</th>" for h in rows[0])
    body = "".join("<tr>"+"".join(f"<td>{escape(v)}</td>" for v in row.values())+"</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


_STYLE = """
*{box-sizing:border-box}body{margin:0;background:#eff4f7;color:#19354b;font:14px/1.65 system-ui,'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1110px;margin:auto;padding:28px 18px 46px}header{border-top:5px solid #32c9b2;border-radius:16px;
background:#102e46;padding:24px 28px;color:white}nav,aside{display:flex;justify-content:space-between;flex-wrap:wrap;gap:15px}
nav{color:#8ae2d3;font-weight:600}h1{font-size:27px;margin:16px 0 8px}aside{margin-top:19px}strong{display:block;font-size:22px}
section{background:white;margin-top:15px;border:1px solid #d9e4e9;border-radius:14px;padding:18px 23px}
h2{margin:0 0 10px;font-size:18px}p,footer{color:#536c7e}footer{padding:18px;overflow-wrap:anywhere}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{font-size:13px;text-align:right;
border-bottom:1px solid #e6edf0;padding:8px}td:first-child,th:first-child{text-align:left;font-weight:600}th{background:#f2f6f9}
.track{display:flex;gap:2px;height:38px;align-items:flex-end}.track i{flex:1;min-width:1px;border-radius:2px}
@media(max-width:720px){main{padding:10px}section,header{padding:14px}}
@media print{main{padding:0}body{background:white}tr,section,header{break-inside:avoid}td,th{font-size:10px;padding:5px;white-space:normal}*{print-color-adjust:exact}}
"""


def html(doc, result, experiment=None):
    heading = title(experiment)
    score = "—" if doc["score"] is None else f"{doc['score']:.0f} / 6"
    spread = "—" if doc["spread"] is None else f"{doc['spread']:+.0f} bp"
    trace = "、".join(doc["triggers"]) or "暂无已触发条件"
    out = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width,initial-scale=1">',
           f'<title>{heading} · {escape(doc["day"])}</title><style>{_STYLE}</style></head><body><main>',
           f'<header><nav><span>Qstock　/　跨市场研究</span><time>境内收盘日 {escape(doc["day"])}</time></nav>',
           f'<h1>{heading}</h1>已触发　{escape(trace)}　·　采集于 {escape(doc["fetched"])}'
           + ('　·　事后回看' if doc["fetched"][:10] > doc["day"] else '') + '<aside>']
    for key, text in (("压力状态", doc["state"]), ("触发项数", score), ("10 年减 2 年", spread),
                      ("VIX", level("vix", doc["levels"].get("vix")))):
        out.append(f'<div>{key}<strong>{escape(text)}</strong></div>')
    out.append('</aside></header><section><h2>近 60 个交易日的压力项数</h2><div class="track">')
    for day, n in result.daily["count"].tail(60).items():
        color = "#abb8c1" if pd.isna(n) else "#be5156" if n >= 3 else "#d9962e" if n >= 2 else "#139b91"
        label = "资料不足" if pd.isna(n) else str(int(n))
        height = 4 if pd.isna(n) else 4+int(n)*5
        out.append(f'<i title="{day:%Y-%m-%d} · {label}" style="height:{height}px;background:{color}"></i>')
    out.append('</div><p>青色为常态，橙色为关注，红色为高压，灰色为资料不足。</p>'+_table(flag_rows(doc))+'</section>')
    if doc["errors"]:
        out.append('<section><h2>采集异常</h2>')
        out.extend(f'<p>{escape(NAMES[k])}　{escape(v)}</p>' for k, v in doc["errors"].items())
        out.append('</section>')
    out.append('<section><h2>境外市场日线</h2>'+_table(market_rows(doc))+'</section>')
    out.append('<section><h2>经济背景</h2><p>按采集时可见的最新版本列示，仅供观察。</p>'+_table(context_rows(doc))+'</section>')
    if experiment and "meta" in experiment:
        meta = experiment["meta"]
        out.append(f'<section><h2>收盘策略对照</h2><p>{escape(comparison_text(meta))}</p>'+_table(comparisons(meta))+
                   '<h3>按时间分段　·　2 基点滑点</h3>'+_table(periods(meta))+
                   '<h3>按收盘状态观察下一交易日</h3>'+_table(grouped(meta))+'</section>')
    if experiment:
        out.append(f'<section><h2>近 {experiment["window"]} 个交易日的 ETF 联动</h2>'
                   f'<p>{escape(experiment["start"])} 至 {escape(experiment["end"])}　·　'
                   f'境内数据版本 {escape(experiment["snapshot"])}</p>'
                   '<p>境内日收益与当期已知的境外变动做同期相关。跳过重复报价，不推断因果。</p>'+
                   _table(corr_rows(experiment))+'<h3>条件触发后的 ETF 表现</h3>'
                   f'<p>{escape(IMPACT_NOTE)}</p>'+_table(impact_rows(experiment))+'</section>')
    out.append('<section><h2>方法与边界</h2>'+''.join(f'<p>{escape(n)}</p>' for n in NOTES)+'</section>')
    out.append('<footer>数据来源　美国财政部、纽约联储、美国劳工统计局、Cboe、Yahoo Finance。仅供本地研究。</footer></main></body></html>')
    return ''.join(out)


def files(doc, result, experiment=None):
    page = html(doc, result, experiment).encode()
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        z.writestr("监测简报.html", page)
        z.writestr("监测摘要.json", json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2))
        def csv(name, frame):
            z.writestr(name+".csv", frame.to_csv(index_label="日期").encode("utf-8-sig"))
        csv("历史压力条件", result.daily.join(result.flags))
        if experiment and "meta" in experiment:
            z.writestr("策略对照.json", json.dumps(experiment["meta"], ensure_ascii=False, allow_nan=False, indent=2))
            csv("净值对照", experiment["nav"])
        if experiment:
            z.writestr("联动矩阵.csv", pd.DataFrame(corr_rows(experiment)).to_csv(index=False).encode("utf-8-sig"))
            z.writestr("条件触发后表现.csv", pd.DataFrame(impact_rows(experiment)).to_csv(index=False).encode("utf-8-sig"))
    return page, buf.getvalue()
