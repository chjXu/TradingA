"""同一份已核对的日报，输出离线网页、Markdown、机器可读明细和下载包。"""
from __future__ import annotations

from hashlib import sha256
from html import escape
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from ..analytics.daily import FORMAT
from ..data.closing import _publish


def pct(value):
    return "—" if value is None else f"{value:+.2%}"


def delta(value):
    return "—" if value is None else f"{value*100:+.2f}"


def headline(doc):
    m = doc["market"]
    return (f"五只权益 ETF 中，{m['strong']} 只站上 60 日均线，{m['candidates']} 只进入动量候选，"
            f"其中 {m['blocked']} 只受溢价限制。仅考虑强弱与 VIX，复核时权益上限为 {m['ceiling']:.0%}。")


def metrics(doc):
    m = doc["market"]
    return [("池内强弱与 VIX", m["state"]), (f"VIX · {m['vix_date']}", f"{m['vix']:.2f}"),
            ("已观察交易日", str(doc["sessions"])), ("预警 / 关注", f"{doc['warning_count']} / "
             f"{len(doc['alerts'])-doc['warning_count']}")]


def sections(doc):
    m, params, rules = doc["market"], doc["parameter"], doc["rules"]
    window = rules["window"]
    groups = doc["accounts"]
    start = "今天只封存起点，尚无前向收益。" if doc["sessions"] == 0 else ""
    yield ("三组模拟账户", f"{start}每组起始本金 {doc['cash']:,.2f} 元。收益与回撤从 {doc['inception']} 收盘起算。",
           ["账户", "权益（元）", "当日", "累计", "当前回撤", "权益仓位", "国债仓位", "现金（元）", "应收（元）"],
           [[a["name"], f"{a['equity']:,.2f}", pct(a["daily"]), pct(a["total"]) if doc["sessions"] else "—",
             f"{a['drawdown']:.2%}", f"{a['equity_weight']:.1%}", f"{a['bond_weight']:.1%}",
             f"{a['cash']:,.2f}", f"{a['receivable']:,.2f}"] for a in groups])
    yield ("收盘行情与溢价", f"不复权日线。溢价观测日为 {m['premium_date']}，滞后 3 个交易日。国债不参与排名。",
           ["基金", "代码", "收盘", "日涨跌", "80 日动量", "历史溢价", "252 日分位", "复核约束", "候选"],
           [[f["name"], f["code"], f"{f['close']:.3f}", pct(f["change"]), pct(f.get("momentum")),
             pct(f.get("premium")), f"{f['rank']:.1%}" if "rank" in f else "—", f.get("limit", "—"),
             "入围" if f.get("candidate") else "—"] for f in doc["funds"]])
    yield (f"{doc['next_date']} 开盘模拟计划",
           f"滚动组最近训练于 {doc['trained']}，中度受限新增额度放行 {params['release']}%，"
           f"余款的 {params['bond']}% 配置国债。零份额表示不足整手，未列出的账户没有新委托。",
           ["账户", "代码", "方向", "份额", "当前权重", "目标权重", "原因"],
           [[o["group"], o["code"], "买入" if o["side"] == "buy" else "卖出", f"{o['shares']:,}",
             f"{o['held']:.2%}", f"{o['target']:.2%}", next(a["reason"] for a in groups if a["name"] == o["group"])]
            for o in doc["orders"]])
    yield ("上次计划执行结果", "实际模拟成交价已包含滑点，成本为显性费用和滑点之和。",
           ["账户", "日期", "代码", "方向", "申报 / 成交", "成交价", "成本（元）", "状态", "说明"],
           [[o["group"], o["date"], o["code"], "买入" if o["side"] == "buy" else "卖出",
             f"{o['requested']:,} / {o['filled']:,}", f"{o['price']:.3f}" if o["price"] else "—",
             f"{o['fees'] + o['slippage']:,.2f}", o["status"], o["detail"] or "—"] for o in doc["executions"]])
    yield ("策略相对表现", f"收益差按前者减后者计算，单位为百分点。未满 {window} 个交易日或期间漏封时，"
           "不判断近期表现是否恶化。",
           ["账户", "对照组", f"近 {window} 日差额", "累计差额"],
           [[p["group"], p["control"], delta(p["recent"]), delta(p["cumulative"]) if doc["sessions"] else "—"]
            for p in doc["comparisons"]])
    if "lifecycle" in doc:
        life = doc["lifecycle"]
        note = ("滚动组当前参数与固定组相同，历史持仓可能不同。" if life["same_parameters"] else "")
        yield ("策略生命周期", f"已连续观察 {life['clean']} 个交易日区间，累计漏封 {life['missed']} 日。"
               f"{note}系统提示只用于研究复核，不改变模拟计划。",
               ["策略", "系统提示", "阶段起始", "近期收益", "最大回撤", "判断依据"],
               [[name, item["phase"], item["since"], pct(item["recent"]), f"{item['worst']:.2%}", item["reason"]]
                for name, item in life["groups"].items()])
    if any(a["paid"] or a["dividend"] for a in groups):
        yield ("国债分红", "确权时已计入权益，发放日仅从应收转为现金，不重复计入收益。",
               ["账户", "今日确权（元）", "今日到账（元）", "期末应收（元）"],
               [[a["name"], f"{a['dividend']:,.2f}", f"{a['paid']:,.2f}", f"{a['receivable']:,.2f}"]
                for a in groups])


def footnotes(doc):
    r = doc["rules"]
    return [f"预警条件为当日亏损达到 {r['loss']:.0%}、当前回撤达到 {r['drawdown']:.0%}、"
            f"近 {r['window']} 日落后对照至少 {r['underperform']*100:g} 个百分点，或发生漏封。"
            f"单只基金日涨跌幅达到 {r['price_move']:.0%} 时提示复核。预警不会触发调仓。",
            "只用于本地模拟。五只权益 ETF 未另计现金分红，国债除息时计入应收，到账日才可动用。"
            "收盘信号最早下一交易日开盘模拟成交。历史样本可能不足以判断长期表现。",
            f"采集 {doc['fetched']}　·　封存 {doc['sealed_at']}　·　快照 {doc['snapshot']}"]


def markdown(doc):
    lines = [f"# 投资研究日报　{doc['date']}", "", headline(doc), "",
             "　·　".join(f"{k} {v}" for k, v in metrics(doc)), "", "## 需要关注", ""]
    lines.extend([f"- **{a['level']} · {a['subject']}**　{a['detail']}" for a in doc["alerts"]] or ["本期没有触发提示。"])
    for title, caption, columns, rows in sections(doc):
        lines.extend(["", f"## {title}", "", caption, ""])
        if not rows:
            lines.append("本期无记录。")
            continue
        for row in [columns, ["---"]*len(columns), *rows]:
            lines.append("| " + " | ".join(x.replace("|", "／") for x in row) + " |")
    lines.extend(["", "## 数据与规则", "", *["- " + v for v in footnotes(doc)]])
    return "\n".join(lines) + "\n"


_STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f1f5f7;color:#172c40;font:15px/1.65 system-ui,'Microsoft YaHei',sans-serif;
font-variant-numeric:tabular-nums}main{max-width:1130px;margin:auto;padding:32px 22px}
header{background:#102c42;color:white;border-radius:16px;padding:30px 36px;border-top:5px solid #20b7a7}
nav{display:flex;justify-content:space-between;gap:12px;font-weight:600;letter-spacing:1px;color:#86e0d7}
h1{margin:22px 0 4px;font-size:31px}header p{margin:0;color:#d6e1eb}
aside{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-top:26px}
b{display:block;font-size:23px}small{color:#aec4d3;font-size:13px}
section{background:white;border:1px solid #dde6eb;border-radius:14px;margin-top:16px;padding:19px 24px}
h2{margin:0;font-size:18px}section p,footer{color:#50677b;font-size:13px;margin:5px 0 10px}
.table{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}
th,td{text-align:right;padding:10px 9px;border-bottom:1px solid #e5ebef}th{background:#eff5f8;color:#49647b}
tr:last-child td{border-bottom:none}td:first-child,th:first-child{text-align:left}td:first-child{font-weight:600}
.alert{margin:14px 0;padding:12px 18px;border-left:4px solid #c18a2d;background:#fff6e4;color:#78511e}
.high{border-color:#c24040;background:#ffecec;color:#992f35}footer{padding:10px;overflow-wrap:anywhere}
@media(max-width:760px){aside{grid-template-columns:1fr 1fr}main{padding:12px}header,section{padding:16px}b{font-size:18px}}
@media print{main{padding:0}body{background:white}header,section{break-inside:avoid}table{font-size:10px}td,th{padding:6px 3px}
*{print-color-adjust:exact}header{padding:16px}section{padding:9px}}
"""


def html(doc):
    out = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width,initial-scale=1">',
           f'<title>投资研究日报 · {escape(doc["date"])}</title><style>{_STYLE}</style><main>',
           f'<header><nav><span>Qstock　/　收盘研究</span><time>{escape(doc["date"])}</time></nav>',
           f'<h1>投资研究日报</h1><p>{escape(headline(doc))}</p><aside>']
    for k, v in metrics(doc):
        out.append(f'<div><small>{escape(k)}</small><b>{escape(v)}</b></div>')
    out.append('</aside></header>')
    for a in doc["alerts"]:
        cls = "high" if a["level"] == "预警" else ""
        out.append(f'<div class="alert {cls}"><strong>{escape(a["level"])} · {escape(a["subject"])}</strong>'
                   f'　{escape(a["detail"])}</div>')
    for title, caption, columns, rows in sections(doc):
        out.append(f'<section><h2>{escape(title)}</h2><p>{escape(caption)}</p>')
        if rows:
            out.append('<div class="table"><table><thead><tr>' +
                       ''.join(f'<th>{escape(name)}</th>' for name in columns) + '</tr></thead><tbody>')
            for row in rows:
                out.append('<tr>' + ''.join(f'<td>{escape(cell)}</td>' for cell in row) + '</tr>')
            out.append('</tbody></table></div>')
        else:
            out.append('<p>本期无记录。</p>')
        out.append('</section>')
    out.append('<footer>' + ''.join(f'<p>{escape(x)}</p>' for x in footnotes(doc)) + '</footer></main></html>')
    return "".join(out)


def files(doc):
    data = {"日报.json": json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False).encode(),
            "投资研究日报.html": html(doc).encode(), "投资研究日报.md": markdown(doc).encode()}
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        for name, content in data.items():
            z.writestr(name, content)
    data["日报.zip"] = buf.getvalue()
    return data


def publish(root: Path, doc):
    folder = root / doc["date"]
    outputs = files(doc)
    hashes = {name: sha256(data).hexdigest() for name, data in outputs.items()}
    for name, content in outputs.items():
        _publish(folder / name, content)
    # 最后替换清单。生成中断的目录不会被当作成功日报。
    _publish(folder / "manifest.json", json.dumps(hashes, ensure_ascii=False).encode())


def load(folder: Path):
    hashes = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name in ("日报.json", "投资研究日报.html", "投资研究日报.md", "日报.zip"):
        data = (folder / name).read_bytes()
        if sha256(data).hexdigest() != hashes[name]:
            raise ValueError(f"{name} 与发布清单不一致，请重建该期日报。")
        if name == "日报.json":
            doc = json.loads(data)
    if doc["date"] != folder.name or doc["format"] != FORMAT:
        raise ValueError("日报日期或版本不一致，请重建。")
    return doc
