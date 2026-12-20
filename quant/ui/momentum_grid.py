"""五只 ETF 的离线滚动验证网格。运行 python -m quant.ui.momentum_grid。"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from ..analytics.metrics import all_metrics
from ..analytics.research import daily_report
from ..analytics.summary import sanity_checks
from ..backtest.engine import BacktestEngine
from ..backtest.momentum_selection import SelectedMomentum, choose_parameters
from ..backtest.validation import _fold_metrics
from ..strategy.momentum import ScheduledManagedMomentum
from .presets import cost_model_for
from . import archive, runner
from .momentum_study import example

TARGETS = (12, 16, 20, 24)
WEAK_CAPS = (0, 10, 20, 30, 40, 50)
TRAIN_WINDOWS = (252, 126)
LIMIT = 0.10
ROOT = archive.ROOT.parent / "momentum_grid"


def comparison_table(root: Path, train: int) -> pd.DataFrame:
    """仅在同一组验证日期内按未取整的回撤与累计收益排名。"""
    keys = ["训练天数", "波动目标%", "弱市上限%", "开始", "截止"]
    table = pd.read_csv(root / "comparison.csv", float_precision="round_trip")
    if (root / "stress.csv").is_file():
        stress = pd.read_csv(root / "stress.csv", float_precision="round_trip")
        table = table.merge(stress[keys + ["累计收益", "最大回撤"]], on=keys, how="left",
                            validate="one_to_one", suffixes=("", "（成本加压）"))
    table = table[table["训练天数"] == train].copy()
    if table[["开始", "截止"]].drop_duplicates().shape[0] != 1:
        raise ValueError("缺少同区间的验证数据。")
    table["回撤达标"] = table["最大回撤"].between(-LIMIT, 0)
    return table.sort_values(["回撤达标", "累计收益"], ascending=False).reset_index(drop=True)


def _metrics(result, dates, rf):
    if not result.nav.index.equals(dates) or any(c.ok is False for c in sanity_checks(result)):
        raise ValueError("验证日期未对齐或回测核对失败。")
    m = all_metrics(result.nav, rf=rf)
    return {"开始": dates[0].date(), "截止": dates[-1].date(), "样本外天数": len(dates),
            "累计收益": result.total_return, "最大回撤": m["max_drawdown"],
            "回撤达标": m["max_drawdown"] >= -LIMIT, "年化波动": m["annual_volatility"],
            "夏普": m["sharpe"], "平均仓位": daily_report(result).exposure.mean(),
            "成交笔数": result.n_fills, "交易成本": result.total_costs,
            "运行编号": result.manifest.run_id}


def _run_one(sample, root, train, vol, cap):
    base, plan = example(train)
    spec = replace(base, params={**base.params, "target_vol_pct": vol, "weak_cap_pct": cap})
    outcome = runner.run(spec, plan=plan, sample=sample)
    if not outcome.ok:
        raise RuntimeError(outcome.failure)
    folds = outcome.validation.folds
    if not (folds.train_end < folds.test_start).all() or not np.isclose(
            (1 + folds.test_return).prod(), 1 + outcome.result.total_return):
        raise ValueError("训练期重叠或各窗累计收益与连续净值不符。")
    metrics = _metrics(outcome.result, sample.sessions[train:], spec.rf)
    file = archive.save(*archive.bundle(outcome), root=root / "archives")
    row = {"训练天数": train, "波动目标%": vol, "弱市上限%": cap, **metrics, "档案": file.name}
    return row, outcome.validation.trials, folds, outcome.result.nav


def run_grid(root: Path = ROOT, workers: int = 4):
    root.mkdir(parents=True, exist_ok=True)
    sample = runner.prepare(example()[0])
    jobs = list(product(TRAIN_WINDOWS, TARGETS, WEAK_CAPS))
    rows, trials, folds, navs = [], [], [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_one, sample, root, *job) for job in jobs]
        for (train, vol, cap), future in zip(jobs, futures, strict=True):
            row, trial, fold, nav = future.result()
            rows.append(row)
            config = dict(train=train, target_vol_pct=vol, weak_cap_pct=cap)
            trials.append(trial.assign(**config))
            folds.append(fold.assign(**config))
            navs.setdefault(train, {})[f"波动{vol}%_弱市{cap}%"] = nav
            print(f"{len(rows)}/{len(jobs)} 训练{train} 波动{vol}% 弱市{cap}% "
                  f"收益{row['累计收益']:+.2%} 回撤{row['最大回撤']:.2%}", flush=True)
    for train, series in navs.items():
        pd.DataFrame(series).to_csv(root / f"nav_{train}.csv", index_label="日期", encoding="utf-8-sig")
    for name, frame in (("comparison", pd.DataFrame(rows)), ("trials", pd.concat(trials)),
                        ("folds", pd.concat(folds))):
        frame.to_csv(root / f"{name}.csv", index=False, encoding="utf-8-sig")
    evaluate_selection(sample, pd.concat(trials), root)
    stress_costs(sample, pd.concat(folds), root)


def stress_costs(sample, folds, root):
    """冻结原训练选出的回看期，只提高交易成本，重新按整手撮合。"""
    rows = []
    for (train, vol, cap), group in folds.groupby(["train", "target_vol_pct", "weak_cap_pct"]):
        spec, plan = example(int(train))
        schedule = {pd.Timestamp(f.test_start).date().isoformat(): int(f.days)
                    for f in group.sort_values("fold").itertuples()}
        policy = ScheduledManagedMomentum(
            spec.codes, cycle="monthly", target_vol_pct=int(vol), weak_cap_pct=int(cap),
            schedule=schedule, research={"train": int(train), "test": plan.test, "cost_stress": 2})
        base = cost_model_for(spec.cost_preset)
        cost = replace(base, commission_rate=2 * base.commission_rate,
                       commission_min=2 * base.commission_min, slippage_bps=2 * base.slippage_bps)
        dates = sample.sessions[train:]
        engine = BacktestEngine(sample.source, policy, benchmark=spec.benchmark, fill=spec.fill,
                                initial_cash=spec.initial_cash, risk_free_rate=spec.rf, risk=spec.risk,
                                cost=cost, warmup=sample.sessions[train - max(plan.candidates)])
        result = engine.run(dates[0], dates[-1])
        rows.append({"训练天数": train, "波动目标%": vol, "弱市上限%": cap,
                     **_metrics(result, dates, spec.rf)})
    pd.DataFrame(rows).to_csv(root / "stress.csv", index=False, encoding="utf-8-sig")


def evaluate_selection(sample, trials, root):
    """从各次训练的候选分数切换风险参数，不能拼接已独立运行的验证净值。"""
    summaries, decisions = [], []
    for train in TRAIN_WINDOWS:
        spec, plan = example(train)
        frame = trials.loc[trials.train == train]
        indices = range(train, len(sample.sessions), plan.test)
        expected = set(product(range(1, len(indices) + 1), plan.candidates, TARGETS, WEAK_CAPS))
        keys = frame[["fold", "days", "target_vol_pct", "weak_cap_pct"]]
        if len(keys) != len(expected) or set(keys.itertuples(index=False, name=None)) != expected:
            raise ValueError("逐窗训练候选不完整或存在重复。")
        chosen = choose_parameters(frame, LIMIT)
        chosen["train"] = train
        chosen["train_start"] = [sample.sessions[i - train] for i in indices]
        chosen["train_end"] = [sample.sessions[i - 1] for i in indices]
        chosen["test_start"] = [sample.sessions[i] for i in indices]
        chosen["test_end"] = [sample.sessions[i:i + plan.test][-1] for i in indices]
        policy = SelectedMomentum(spec.codes, choices=chosen, research={
            "train": train, "test": plan.test, "limit": LIMIT, "objective": "total_return",
            "targets": TARGETS, "weak_caps": WEAK_CAPS, "candidates": plan.candidates,
        })
        engine = BacktestEngine(sample.source, policy, benchmark=spec.benchmark, fill=spec.fill,
                                initial_cash=spec.initial_cash, risk_free_rate=spec.rf, risk=spec.risk,
                                cost=cost_model_for(spec.cost_preset),
                                warmup=sample.sessions[train - max(plan.candidates)])
        dates = sample.sessions[train:]
        result = engine.run(dates[0], dates[-1])
        summaries.append({"训练天数": train, **_metrics(result, dates, spec.rf)})
        windows = chosen.to_dict("records")
        _fold_metrics(windows, result, spec.initial_cash, "test")
        decisions.extend(windows)
        daily_report(result).to_csv(root / f"selection_{train}.csv", encoding="utf-8-sig")
    pd.DataFrame(decisions).to_csv(root / "decisions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(root / "selection.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    run_grid()
