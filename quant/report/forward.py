"""只汇总已经封存的实际前向路径，不拼入训练期或预览。"""
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from ..forward import GROUPS


def brief(records):
    latest = records[-1]
    count = sum(len(r["accounts"][GROUPS[0]]["daily"]) for r in records) - 1
    lines = [f"# 前向模拟　{latest['date']}", "",
             f"自 {records[0]['date']} 收盘起，每组模拟本金 {latest['cash']:,.2f} 元。"
             f"已封存 {len(records)} 次，观察 {count} 个交易日，漏封 {sum(r['missed'] for r in records)} 日。", ""]
    if not count:
        lines.extend(["本期仅记录起点。首批订单尚未成交，暂无前向收益。", ""])
    lines.extend(["| 账户 | 权益（元） | 收益 | 最大回撤 | 可用现金（元） | 应收（元） | 总成本（元） |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for r in summary(records).itertuples():
        lines.append(f"| {r.group} | {r.equity:,.2f} | {r.total:+.2%} | {r.drawdown:.2%} | "
                     f"{r.cash:,.2f} | {r.receivable:,.2f} | {r.cost:,.2f} |")
    lines.extend(["", f"## {latest['next_date']} 开盘模拟计划", ""])
    for name, state in latest["accounts"].items():
        orders = [f"{'买入' if o['side'] == 'buy' else '卖出'} {o['code']} {o['shares']:,} 份"
                  for o in state["orders"] if o["shares"]]
        lines.append(f"- **{name}**　{state['reason']}。{'，'.join(orders) or '无整手委托'}。")
    param = latest["accounts"][GROUPS[2]]["parameter"]
    lines.extend(["", f"滚动组于 {latest['trained']} 完成最近一次筛选。中度溢价受限额度放行 "
                  f"{param['release']}%，权益目标之外的余款按 {param['bond']}% 配置国债。", "",
                  f"使用独立快照 `{latest['snapshot']}`，封存于 {latest['sealed_at']}。"
                  "权益 ETF 使用不复权价，未另计现金分红。以上为本地模拟，不连接券商。"])
    return "\n".join(lines) + "\n"


def paths(records):
    cash = records[0]["cash"]
    rows = []
    for record in records:
        for name, account in record["accounts"].items():
            for day in account["daily"]:
                rows.append(dict(group=name, **day, nav=day["equity"]/cash))
    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame.date)
    return frame


def summary(records):
    daily = paths(records)
    rows = []
    for name in GROUPS:
        group = daily.loc[daily.group == name]
        last = group.iloc[-1]
        orders = [o for r in records for o in r["accounts"][name]["executions"]]
        rows.append(dict(group=name, equity=last.equity, total=last.nav-1,
                         drawdown=group.drawdown.min(), cash=last.cash, receivable=last.receivable,
                         cost=group.cost.sum(), fills=sum(o["filled"] > 0 for o in orders),
                         incomplete=sum(o["filled"] != o["requested"] or o["filled"] == 0 for o in orders)))
    return pd.DataFrame(rows)


def bundle(records):
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        def csv(label, frame):
            z.writestr(label + ".csv", frame.to_csv(index=False).encode("utf-8-sig"))

        z.writestr("前向简报.md", brief(records))
        csv("账户汇总", summary(records))
        csv("逐日估值", paths(records))
        z.writestr("封存记录.json", json.dumps(records, ensure_ascii=False, indent=2))
        for key, label in [("orders", "模拟委托"), ("executions", "模拟成交")]:
            items = [dict(group=name, sealed_day=r["date"], **o) for r in records
                     for name, a in r["accounts"].items() for o in a[key]]
            if items:
                csv(label, pd.DataFrame(items))
        csv("滚动训练", pd.DataFrame([dict(date=r["date"], **trial) for r in records for trial in r["trials"]]))
    return buf.getvalue()
