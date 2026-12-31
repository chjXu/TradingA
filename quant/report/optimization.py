"""优化研究报告与可审计的逐窗明细。"""
from dataclasses import asdict
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

from .. import optimization as opt
from ..analytics.research import daily_report
from ..data import treasury


def bond_explanation(result):
    if not result.grid.bond.max():
        return "本次仅比较溢价规则，未配置国债。"
    run = result.runs[opt.ROLLING]
    pnl = result.contributions[opt.ROLLING].get(treasury.CODE, 0.)
    income = run.dividends.amount.sum() if not run.dividends.empty else 0.
    return (f"滚动组国债 ETF 的净损益为 {pnl:+,.2f} 元。其中买卖与期末市值合计贡献 "
            f"{pnl-income:+,.2f} 元，确权分红 {income:,.2f} 元，含期末应收 {run.receivable.iloc[-1]:,.2f} 元。"
            "除息会影响交易价格，分红已计入净值。")


def brief(result: opt.Result) -> str:
    settings, folds, full = result.settings, result.folds, result.complete
    first, last = folds.iloc[0], folds.iloc[-1]
    row = result.stress.iloc[0]
    wins = int(full.excess.gt(1e-12).sum())
    drop = f"{result.without_best*100:+.2f} 个百分点" if len(full) >= 2 else "样本不足"
    lines = [
        "# 策略优化与稳健性验证", "",
        f"**{result.verdict}**。样本外区间为 {first.test_start:%Y-%m-%d} 至 {last.test_end:%Y-%m-%d}，"
        f"共 {folds.sessions.sum()} 个交易日。滚动组相对原收盘策略收益差为 "
        f"{row.excess*100:+.2f} 个百分点。{len(full)} 个完整窗口中有 {wins} 个跑赢。", "",
        f"各组从 {settings.cash:,.2f} 元起步。每轮使用前 {settings.train} 个交易日筛选 "
        f"{len(result.grid)} 种方案，此后验证 {settings.test} 个交易日。"
        "尾窗不足整期时只参与连续净值，不参与完整窗口统计。", "",
        "## 连续账户表现", "",
        "| 账户 | 净收益 | 最大回撤 | 平均权益仓位 | 平均国债仓位 | 平均现金 | 成本（元） | 成交 / 拒单 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in result.summary.itertuples():
        lines.append(f"| {r.Index} | {r.total:+.2%} | {r.drawdown:.2%} | {r.equity_weight:.2%} | "
                     f"{r.bond_weight:.2%} | {r.cash_weight:.2%} | {r.cost:,.2f} | {r.fills} / {r.rejected} |")
    lines.extend(["", bond_explanation(result), "", "## 逐窗选择", "",
                  "| 轮次 | 训练截止 | 验证区间 | 天数 | 方案 | 滚动组 | 原策略 | 收益差（百分点） |",
                  "|---|---|---|---:|---|---:|---:|---:|"])
    for f in folds.itertuples():
        lines.append(f"| {f.fold} | {f.decision:%Y-%m-%d} | {f.test_start:%Y-%m-%d} 至 {f.test_end:%Y-%m-%d} "
                     f"| {f.sessions} | {f.selected} | {f.rolling_return:+.2%} | {f.base_return:+.2%} "
                     f"| {f.excess*100:+.3f} |")
    lines.extend(["", "放行比例只针对正溢价低于 20%、历史分位达到 80% 且低于 95% 时被限制的新增权重。"
                  "国债比例针对剩余目标权重，受整手、实际成交及费用影响。回撤熔断时两类资产目标均为零。",
                  "", "## 稳健性", ""])
    for name, passed in result.checks.items():
        lines.append(f"- {'通过' if passed else '未满足'}　{name}")
    lines.extend(["", f"剔除收益差最大的完整窗口后，将其余完整窗口的两组收益分别连乘，差额为 {drop}。"
                  "该统计沿用原账户路径，不重新训练。", "",
                  "| 单边滑点（基点） | 滚动组 | 原策略 | 收益差（百分点） | 滚动组回撤 | 原策略回撤 |",
                  "|---:|---:|---:|---:|---:|---:|"])
    for s in result.stress.itertuples():
        lines.append(f"| {s.bps} | {s.rolling_return:+.2%} | {s.base_return:+.2%} | "
                     f"{s.excess*100:+.2f} | {s.rolling_drawdown:.2%} | {s.base_drawdown:.2%} |")
    lines.extend(["", "## 核对口径", "",
                  f"- 快照 `{result.snapshot}`，实验版本 `{opt.VERSION}`。{''.join(result.notes)}",
                  "- 评分为训练净收益减最大回撤幅度。候选须有成交且净收益为正，"
                  "回撤加深不超过 1 个百分点，评分至少改善 0.25 个百分点。无合格方案时沿用原策略。",
                  "- 训练末日收盘确定参数，最早下一交易日开盘成交。按原周度节奏复核，"
                  "参数切换本身不触发调仓。样本外账户跨期保留持仓、挂单、回撤峰值和应收红利。",
                  "- 现金不计息。五只 ETF 使用不复权价格，未另计其现金分红。压力测试固定每轮参数，按新滑点重新撮合。",
                  "- 研究使用同一版历史数据，可能包含事后修订。窗口和候选规则为研究假设，"
                  "观察条件不是统计显著性检验。结果不会改变正式策略。"])
    return "\n".join(lines) + "\n"


def bundle(result: opt.Result) -> bytes:
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        def csv(path, frame, index=False):
            z.writestr(path + ".csv", frame.to_csv(index=index).encode("utf-8-sig"))

        z.writestr("验证简报.md", brief(result))
        meta = dict(version=opt.VERSION, snapshot=result.snapshot, settings=asdict(result.settings),
                    notes=result.notes, checks=result.checks, min_score_gain=opt.MIN_GAIN,
                    allowed_drawdown_change=opt.DD_ALLOWANCE, slippage_bps=opt.SLIPPAGE)
        z.writestr("实验设置.json", json.dumps(meta, ensure_ascii=False, indent=2))
        csv("逐窗结果", result.folds)
        csv("训练与筛选", result.trials)
        csv("固定参数敏感性", result.grid)
        csv("滑点压力", result.stress)
        csv("样本外净值", result.nav, True)
        csv("滚动组信号", result.signals, True)
        csv("损益归因", result.contributions, True)
        csv("账户汇总", result.summary, True)
        for name, run in result.runs.items():
            csv(f"{name}/逐日资产与权重", daily_report(run).join(run.weights), True)
            for label, frame in (("成交", run.fills), ("拒单", run.rejections),
                                 ("订单", run.orders), ("分红", run.dividends)):
                csv(f"{name}/{label}", frame)
            z.writestr(f"{name}/运行记录.json", json.dumps(run.manifest.to_dict(), ensure_ascii=False, indent=2))
    return buf.getvalue()
