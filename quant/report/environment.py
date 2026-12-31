"""将两组独立实验、信号及其成交凭证导出为本地研究包。"""
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from .. import research
from ..analytics.environment import PREMIUM
from ..data import treasury
from ..data.premium import LAG, WINDOW


def _summary(group):
    lines = ["| 方案 | 收益 | 最大回撤 | 平均总仓位 | 成本（元） | 成交 | 拒单 | 期末应收（元） |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in group.summary.itertuples():
        lines.append(f"| {r.Index} | {r.total:+.2%} | {r.drawdown:.2%} | {r.exposure:.2%} | "
                     f"{r.cost:,.2f} | {r.fills} | {r.rejected} | {r.receivable:,.2f} |")
    return lines


def brief(study: research.Study) -> str:
    daily = study.environment.daily
    last = daily.iloc[-1]
    cash = study.strategy.runs[research.BASE].initial_cash
    groups = study.grouped()
    lines = [
        f"# 五只 ETF 研究简报　{last.name:%Y-%m-%d}", "",
        f"{daily.index[0]:%Y-%m-%d} 至 {last.name:%Y-%m-%d}，共 {len(daily)} 个交易日。"
        f"每组从 {cash:,.2f} 元现金起步，首日收盘复核，次日开盘撮合。含费用和滑点，现金不计息。",
        "", "## 观察日环境", "",
        f"**{last.state}**。{last.strong} 只高于 60 日均线。"
        f"VIX 取 {last.vix_date:%Y-%m-%d} 收盘值 {last.vix:.2f}。"
        f"仅考虑这两项，复核时权益上限为 {last.ceiling:.0%}。"
        f"当日按 80 日动量入围 {last.candidates} 只，其中 {last.blocked} 只受溢价限制。",
        "", f"溢价按 {last.premium_date:%Y-%m-%d} 的收盘价和单位净值计算。分位参考此前 252 对观测。",
        "", "| 代码 | 收盘 | 80 日动量 | 溢价 | 分位 | 入围 | 溢价约束 |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for r in study.environment.funds.loc[last.name].sort_values("momentum", ascending=False).itertuples():
        lines.append(f"| {r.Index} | {r.close:.3f} | {r.momentum:+.2%} | {r.premium:+.2%} | "
                     f"{r.premium_rank:.1%} | {'是' if r.candidate else '否'} | {PREMIUM[r.tier]} |")
    lines.extend(["", "## 策略对照", "", *_summary(study.strategy), "",
                  "持有组在期初按原权重买入后不再调仓。其余两组各取消一项约束，保留其他规则。", "",
                  "### 与观察日相同的环境", ""])
    if last.state in groups.index:
        row = groups.loc[last.state]
        lines.append(f"在「{last.state}」的 {int(row.samples)} 个已知次日结果中，"
                     f"收盘策略有 {int(row.exposed)} 次持仓，平均次日收益 {row.strategy:+.3%}，"
                     f"原权重持有组为 {row.control:+.3%}，日均差 {row.excess*10000:+.2f} 基点。")
        if not row.exposed:
            lines.append("这些区间策略均持有现金，差值完全来自对照组的涨跌。")
    else:
        lines.append("没有与观察日环境相同且已知次日收益的样本。")
    lines.extend(["", "按当日环境分组，比较两次收盘间的账户收益，任一端持有基金即算持仓。"
                  "末日不参与。相邻观测可能相关，短窗口无法证明长期有效。", "", "## 现金与国债", ""])
    if study.defence:
        days = study.defence.nav.index
        lines.extend([f"共同区间为 {days[0]:%Y-%m-%d} 至 {days[-1]:%Y-%m-%d}，各组独立重算。"
                      f"沿用现金组的权益目标。{treasury.CODE} 分红按除息前份额确权，期末应收已计入净值。",
                      "", *_summary(study.defence), "",
                      "空仓组仅在权益目标为零时配置国债，余款组配置剩余目标权重。"
                      "仅在权益信号日调整，回撤熔断时均退回现金。平均总仓位包含国债。"])
    else:
        lines.append(study.defence_note)
    lines.extend(["", "## 核对口径", "",
                  f"- 使用收盘快照 `{study.snapshot}` 和策略 `{research.VERSION}`。"
                  "历史数据可能经过修订。五只 ETF 使用不复权价，未另计其现金分红。",
                  "- 本次只读本地行情，连续回放每个交易日，与个人持仓和已封存计划分别核算。"])
    if study.environment.note:
        lines.append(f"- {study.environment.note}")
    return "\n".join(lines) + "\n"


def bundle(study: research.Study) -> bytes:
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as archive:
        def write(path, frame, *, index=True):
            archive.writestr(path + ".csv", frame.to_csv(index=index).encode("utf-8-sig"))

        info = dict(snapshot=study.snapshot, policy=research.VERSION, weights=study.weights,
                    premium_lag=LAG, premium_window=WINDOW, observation=study.environment.note,
                    bond_checked_through=treasury.DIVIDENDS_THROUGH, defence=study.defence_note,
                    method="不复权，五只 ETF 不另计分红。信号次日开盘撮合。分组按观察日对应下个交易日收盘收益。",
                    defence_method="沿用现金组权益信号。空仓组只在权益目标为零时配国债，余款组配剩余权重。回撤熔断均清仓。")
        archive.writestr("说明.json", json.dumps(info, ensure_ascii=False, indent=2))
        archive.writestr("研究简报.md", brief(study))
        write("每日环境", study.environment.daily)
        write("逐只ETF", study.environment.funds)
        write("观察与次日收益", study.outcomes())
        for key, title in research.GROUPS.items():
            groups = {c: study.grouped(key, c) for c in study.strategy.runs if c != research.BASE}
            write(f"分组/{title}", pd.concat(groups, names=["control_strategy", key]))
        for folder, comparison in (("策略", study.strategy), ("防御", study.defence)):
            if comparison is None:
                continue
            write(f"{folder}/汇总", comparison.summary)
            write(f"{folder}/净值", comparison.nav)
            write(f"{folder}/基准策略目标", comparison.signals)
            for name, r in comparison.runs.items():
                base = f"{folder}/{name}/"
                series = pd.DataFrame(dict(equity=r.equity, cash=r.cash, receivable=r.receivable,
                                           fees=r.fees, slippage=r.slippage, turnover=r.turnover))
                write(base + "资产与权重", series.join(r.weights))
                write(base + "成交", r.fills, index=False)
                write(base + "拒单", r.rejections, index=False)
                if not r.dividends.empty:
                    write(base + "分红", r.dividends, index=False)
                archive.writestr(base + "运行记录.json", json.dumps(
                    r.manifest.to_dict(), ensure_ascii=False, indent=2))
    return buf.getvalue()
