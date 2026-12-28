"""共同区间报告，可脱离 Streamlit 离线查看。"""

from __future__ import annotations

from html import escape

import pandas as pd
import plotly.io as pio

from . import archive, charts, presets
from .schema import cycle_label


METRICS = {
    "total_return": "累计收益", "annual_return": "年化收益", "max_drawdown": "最大回撤",
    "annual_volatility": "年化波动率", "sharpe": "夏普比率", "calmar": "卡玛比率",
}
PERCENT = ("total_return", "annual_return", "max_drawdown", "annual_volatility")


def describe(record: archive.Record, labels: dict[str, str]) -> str:
    """不依赖 Streamlit 的实验设置摘要。"""
    spec = record.info["spec"]
    params = spec["params"]
    codes = spec["codes"]
    weights = params.get("weights")
    if isinstance(weights, dict):
        total = sum(weights.values())
        weights = [weights[code] / total for code in codes] if total else None
    holdings = "、".join(labels.get(c, "未命名标的") + (f" {weights[i]:.1%}" if weights else "")
                        for i, c in enumerate(codes))
    details = [holdings]
    if spec["strategy"] == "vix_extreme":
        details.append(presets.VIX_EXIT_MODES[presets.vix_exit_mode(params)])
    if "cycle" in params:
        details.append(cycle_label(params["cycle"]))
    if params.get("premium_filter"):
        details.append("动态溢价过滤，历史单位净值滞后 3 个交易日，与此前 252 个有效观测比较。"
                       "正溢价达到第 80 分位暂停加仓，达到第 95 分位将目标上限减半")
    if "target_vol_pct" in params:
        details.append(f"年化波动目标 {params['target_vol_pct']}%")
        details.append(f"弱市仓位上限 {params.get('weak_cap_pct', 0)}%"
                       if params.get("market_filter", True) else "关闭市场过滤")
    plan = record.info["plan"]
    if plan:
        goal = {"sharpe": "夏普比率", "total_return": "累计收益", "calmar": "卡玛比率"}
        details.append(f"训练 {plan['train']} 日，验证 {plan['test']} 日，按{goal[plan['objective']]}选择"
                       f"回看期 {', '.join(map(str, plan['candidates']))} 日")
    elif "days" in params:
        details.append(f"回看 {params['days']} 日")
    if "hold_cash_when_negative" in params:
        fallback = "持有现金" if params["hold_cash_when_negative"] else "保留持仓"
        details.append(f"无正动量时{fallback}")
    limits = spec.get("risk", {})
    if limits.get("drawdown_stop"):
        details.append(f"回撤熔断 {limits['drawdown_stop']:.0%}")
    if limits.get("max_weight", 1) < 1 or limits.get("max_exposure", 1) < 1:
        details.append(f"单标的上限 {limits['max_weight']:.0%}，组合上限 {limits['max_exposure']:.0%}")
    cost = "含模拟交易成本" if spec["cost_preset"] == "realistic" else "零成本"
    details.extend([f"初始资金 ¥{spec['initial_cash']:,.0f}", cost, presets.FILL_MODES[spec["fill"]],
                    f"无风险利率 {spec['rf']:.2%}"])
    return "　·　".join(details)


def html(curves: pd.DataFrame, stats: pd.DataFrame, titles: dict[str, str],
         descriptions: dict[str, str]) -> str:
    """所有指标与曲线都来自 archive.compare，不混入原始区间收益。"""
    table = stats[list(METRICS)].rename(index=titles).rename_axis("实验")
    for col in METRICS:
        fmt = "{:.2%}" if col in PERCENT else "{:.2f}"
        table[col] = table[col].map(lambda value: fmt.format(value) if pd.notna(value) else "—")
    rows = table.rename(columns=METRICS).reset_index().to_html(index=False, border=0, justify="left")
    plots = []
    labels = {key: escape(value) for key, value in titles.items()}
    for name, data in (("累计收益", curves - 1), ("历史回撤", curves / curves.cummax() - 1)):
        fig = charts.line_chart(data.rename(columns=labels), height=335)
        fig.update_layout(paper_bgcolor="#101923", plot_bgcolor="#101923")
        plot = pio.to_html(fig, full_html=False, include_plotlyjs=not plots,
                           config={"displaylogo": False, "responsive": True})
        plots.append(f"<section><h2>{name}</h2>{plot}</section>")
    references = "".join(
        f"<article><b>{escape(titles[k])}</b>　<code>{escape(k)}</code>"
        f"<p>{escape(descriptions[k])}</p></article>" for k in curves
    )
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>量化研究 · 共同区间表现</title>
<style>
body{{margin:0 auto;padding:4vw;max-width:1160px;background:#f4f7f8;color:#172b2d;
font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}}
header{{color:#087e73;font-weight:650;letter-spacing:.1em}}
h1{{margin:6px 0 0;font-size:28px}} h2{{font-size:17px;margin:0}}
section{{background:white;padding:20px;border:1px solid #dee8e7;border-radius:14px;margin:18px 0}}
table{{border-collapse:collapse;width:100%;white-space:nowrap}} th,td{{padding:13px;text-align:right}}
th{{background:#edf3f1;font-weight:550}}tr+tr td{{border-top:1px solid #e9eff0}}
td:first-child,th:first-child{{text-align:left}}p,li{{color:#526573}} code{{word-break:break-all}}
</style>
<header>QSTOCK　/　量化研究</header>
<h1>共同区间表现</h1>
<p>{curves.index[0]:%Y-%m-%d} 至 {curves.index[-1]:%Y-%m-%d}　·　{len(curves)} 个共同交易日</p>
<section style="overflow:auto">{rows}</section>
{''.join(plots)}
<section><h2>比较口径与实验编号</h2>
<p>按各实验共同交易日对齐，首日收盘净值归一为 1，回撤从该日起重新计算。
年化按 252 个交易日计算，夏普比率使用各实验自身的无风险利率。
样本外指该策略在对应窗口只使用更早的数据选参。价格采用前复权日线，历史模拟结果不保证未来表现。</p>
{references}</section></html>"""
