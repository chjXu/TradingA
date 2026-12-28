"""原五只 ETF 的离线配置研究。python -m quant.ui.allocation_study"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..analytics.metrics import all_metrics
from ..analytics.summary import sanity_checks
from ..backtest.allocation import GRID, walk_allocation
from ..backtest.engine import BacktestEngine
from ..backtest.order import Order
from ..backtest.validation import _fold_metrics, walk_forward
from ..data.premium import with_premium
from ..data.snapshot import DailySnapshot
from ..data.vix import align_vix, load_vix
from ..exceptions import ConfigError
from ..portfolio.cost import CostModel
from ..strategy.allocation import Policy, check_weights
from ..strategy.diversification import Diversification
from ..strategy.momentum import ScheduledManagedMomentum
from . import archive, premium_study, presets, runner

ROOT = archive.ROOT.parent / "multi_etf"
CODES = presets.ASSET_DEFAULT_CODES["ETF"]
DYNAMIC = "多 ETF 动态配置"
EXPANDED = GRID + tuple(Policy(d, n, 24) for d in (20, 40, 60, 80) for n in (2, 3, 5))


def local_weights(path: Path):
    if not path.is_file():
        raise ConfigError("请用 --holdings 指定本地持仓百分比文件，或在策略页填写五只 ETF 占比。")
    values = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(values, dict) or set(values) != set(CODES):
        raise ConfigError("持仓文件须包含五只 ETF 及各自占账户的百分比。")
    return check_weights(CODES, [float(values[c]) / 100 for c in CODES])


def verify_costs(result, cost):
    """按 ETF 逐笔验算。小额交易的最低佣金及高滑点实验会超出常用费率区间。"""
    fills = result.fills
    if fills.empty:
        if result.total_costs != 0:
            raise ConfigError("空成交记录出现交易成本。")
        return
    commission = np.maximum(cost.commission_min, fills.gross * cost.commission_rate)
    slippage = fills.shares * fills.ref_price * cost.slippage_rate()
    expected = commission + fills.gross * cost.transfer_fee_rate + slippage
    np.testing.assert_allclose(fills.commission, commission, atol=1e-8)
    np.testing.assert_allclose(fills.stamp_duty, 0.)
    np.testing.assert_allclose(fills.slippage, slippage, atol=1e-8)
    np.testing.assert_allclose(result.total_costs, expected.sum(), atol=1e-8)


def prepare(lag=3):
    spec, plan = premium_study.example()
    cache = runner.DEFAULT_CACHE_ROOT.parent
    plain = replace(spec, params={k: v for k, v in spec.params.items() if k != "premium_filter"})
    raw = runner.prepare(plain)
    sample = with_premium(raw, CODES, spec.benchmark, cache / "premium", lag=lag)
    panel = sample.source.get_panel(CODES)
    first = panel[CODES[0]]
    panel[CODES[0]] = first.join(align_vix(first.index, load_vix(cache / "VIX_History.csv")))
    return replace(sample, source=DailySnapshot(sample.source, panel)), spec, plan


class _SeededMomentum(ScheduledManagedMomentum):
    """原单标的规则，首日与新策略建立相同持仓，次日开始计算轮动。"""

    def __init__(self, weights, schedule):
        self.initial = weights
        super().__init__(CODES, schedule=schedule, research={}, cycle="monthly",
                         target_vol_pct=20, weak_cap_pct=40, premium_filter=True)
        self.params["initial"] = weights

    def on_start(self, ctx):
        super().on_start(ctx)
        self.first_review = True

    def on_bar(self, ctx):
        if ctx.prev_date is None:
            return [Order.target_weight(c, w, reason="还原期初组合")
                    for c, w in zip(self.codes, self.initial) if w]
        if self.first_review:
            ctx = replace(ctx, prev_date=None)
            self.first_review = False
        return super().on_bar(ctx)


def compare(weights, *, capital=1_000_000., lag=3, slippage=2., train=252, progress=None,
            candidates=GRID):
    weights = check_weights(CODES, weights)
    if not np.isfinite(slippage) or not 0 <= slippage < 10000:
        raise ConfigError("滑点须为非负且小于 10000 个基点。")
    sample, spec, plan = prepare(lag)
    if not 0 < train <= plan.train:
        raise ConfigError("训练期须在 1 至 252 日之间。")
    # 敏感性检查共用相同样本外起点。
    sub = replace(sample, sessions=sample.sessions[plan.train - train:])
    cost = CostModel(slippage_bps=slippage)
    run = walk_allocation(sub, CODES, weights, train=train, test=plan.test, capital=capital,
                          cost=cost, candidates=candidates, progress=progress)
    validation = run.validation
    result = validation.result
    folds = validation.folds.to_dict("records")
    dates = sample.sessions[plan.train:]
    if not result.nav.index.equals(dates) or dates[-1] != pd.Timestamp(spec.end):
        raise ConfigError("本地快照与研究区间不一致，请检查行情截止日期。")

    def evaluate(model):
        engine = BacktestEngine(sample.source, model, initial_cash=capital, cost=cost,
                                fill="next_open", warmup=110)
        return engine.run(dates[0], dates[-1])

    # 按原研究独立训练单标的策略，不借用新策略的训练赢家。
    original = walk_forward(sample, CODES, plan, cycle="monthly", hold_cash_when_negative=True,
                            initial_cash=capital, cost=cost, risk=spec.risk, rf=spec.rf,
                            benchmark=None, target_vol_pct=20, weak_cap_pct=40,
                            warmup=spec.warmup, premium_filter=True)
    schedule = {row.test_start.date().isoformat(): int(row.days)
                for row in original.folds.itertuples()}
    limited = tuple(min(w, {"159655": .30, "159509": .03}.get(c, 1.))
                    for c, w in zip(CODES, weights))
    portfolios = {
        DYNAMIC: result,
        "原持仓不调仓": evaluate(Diversification(CODES, weights, cycle=None)),
        "标普与科技限仓后持有": evaluate(Diversification(CODES, limited, cycle=None)),
        "单标的收益型加溢价": evaluate(_SeededMomentum(weights, schedule)),
    }
    curves, summary = {}, []
    for label, r in portfolios.items():
        if not r.nav.index.equals(dates):
            raise ConfigError("对照区间不一致。")
        verify_costs(r, cost)
        failed = [c.name for c in sanity_checks(r) if c.ok is False and c.name != "成本拖累量级"]
        if failed:
            raise ConfigError(f"{label} 自检未通过 {failed}")
        _fold_metrics(folds, r, capital, label)
        np.testing.assert_allclose(np.prod([1 + f[label + "_return"] for f in folds]), r.final_equity / capital)
        curves[label] = r.nav
        m = all_metrics(r.nav)
        summary.append(dict(方案=label, 累计收益=r.total_return, 最大回撤=m["max_drawdown"],
                            夏普=m["sharpe"], 年化波动=m["annual_volatility"],
                            平均仓位=(r.market_value / r.equity).mean(), 换手倍数=r.total_turnover,
                            成交=r.n_fills, 拒单=r.n_rejections, 成本=r.total_costs,
                            峰值日=m["max_drawdown_peak"], 谷底日=m["max_drawdown_trough"],
                            运行编号=r.manifest.run_id))
    positions = result.weights.reindex(columns=CODES, fill_value=0.).fillna(0.)
    positions["现金"] = result.cash / result.equity
    np.testing.assert_allclose(positions.sum(axis=1), 1, atol=1e-8)
    return dict(comparison=pd.DataFrame(summary), folds=pd.DataFrame(folds),
                nav=pd.DataFrame(curves).rename_axis("date").reset_index(),
                weights=positions.rename_axis("date").reset_index(), decisions=run.decisions,
                trials=validation.trials, fills=result.fills, rejections=result.rejections,
                controls=original.folds,
                settings=pd.DataFrame([dict(zip(CODES, weights), capital=capital, train=train,
                                            test=plan.test, lag=lag, slippage=slippage,
                                            candidates=len(candidates),
                                            fingerprint=result.manifest.data_sha256)]))


def save(tables, root: Path):
    root.mkdir(exist_ok=True, parents=True)
    for name, frame in tables.items():
        frame.to_csv(root / f"{name}.csv", index=False, encoding="utf-8-sig")


def default_output(args):
    variants = []
    if args.train != 252:
        variants.append(f"train{args.train}")
    if args.lag != 3:
        variants.append(f"lag{args.lag}")
    if args.slippage != 2:
        variants.append(f"slip{args.slippage:g}")
    if args.capital != 1_000_000:
        variants.append("cash100k" if args.capital == 100_000 else f"cash{args.capital:g}")
    if args.expanded:
        variants.insert(0, "expanded")
    return ROOT / ("_".join(variants) or "primary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdings", type=Path, default=ROOT / "holdings.json")
    parser.add_argument("--capital", type=float, default=1_000_000.)
    parser.add_argument("--train", type=int, default=252)
    parser.add_argument("--lag", type=int, default=3)
    parser.add_argument("--slippage", type=float, default=2.)
    parser.add_argument("--expanded", action="store_true", help="增加 24%% 波动目标的探索性对照")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    tables = compare(local_weights(args.holdings), capital=args.capital, lag=args.lag,
                     train=args.train, slippage=args.slippage, candidates=EXPANDED if args.expanded else GRID,
                     progress=lambda i, n: print(f"{i}/{n}", flush=True) if i % 24 == 0 else None)
    save(tables, args.output or default_output(args))
    print(tables["comparison"].to_string(index=False))
    print(tables["folds"].iloc[:, :13].to_string(index=False))
