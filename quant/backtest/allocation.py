"""多 ETF 滚动训练。候选只按训练段的回撤和收益筛选，样本外独立连续运行。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
import pandas as pd

from ..analytics.metrics import all_metrics
from ..data.premium import validate_premium
from ..data.snapshot import Sample
from ..data.vix import validate_vix
from ..exceptions import ConfigError, DataError
from ..portfolio.cost import CostModel
from ..strategy.allocation import MultiAllocation, Policy, check_weights
from .engine import BacktestEngine
from .validation import Validation, _fold_metrics

GRID = tuple(Policy(*p) for p in product((20, 40, 60, 80), (2, 3, 5), (16, 20)))


@dataclass(frozen=True)
class AllocationRun:
    validation: Validation
    decisions: pd.DataFrame


def choose(trials: list[dict]) -> dict | None:
    eligible = [r for r in trials if r["eligible"]]
    # 收益相同则优先较浅回撤、较低换手和较低波动预算。
    return max(eligible, key=lambda r: (r["train_return"], r["train_drawdown"],
                                       -r["turnover"], -r["vol_pct"]), default=None)


def validate_features(sample, codes, start):
    validate_premium(sample, codes, start)
    for code in codes:
        frame = sample.source.get_bars(code, sample.sessions[0], sample.sessions[-1])
        if code == codes[0]:
            validate_vix(frame.reindex(sample.sessions))
        # 只有训练前段首次形成分位之前允许空值，后续断档须明确报错。
        ready = frame.premium_rank.first_valid_index()
        if ready is None or ready > start:
            raise DataError(f"{code} 的溢价分位预热不足。")
        validate_premium(sample, [code], ready)


def walk_allocation(sample: Sample, codes, weights, *, train=252, test=63,
                    candidates=GRID, capital=1_000_000., cost=None, progress=None) -> AllocationRun:
    weights = check_weights(codes, weights)
    dates = sample.sessions
    if (not candidates or train <= max(p.days for p in candidates) or test < 5
            or len(dates) < train + test or not np.isfinite(capital) or capital <= 0):
        raise ConfigError("请检查账户金额、候选参数和训练、验证区间。")
    validate_features(sample, codes, dates[train])
    cost = cost or CostModel()
    trials, folds, schedule = [], [], {}
    windows = range(train, len(dates), test)

    def backtest(start, end, params):
        model = MultiAllocation(codes, weights, params)
        engine = BacktestEngine(sample.source, model, initial_cash=capital, cost=cost,
                                fill="next_open", warmup=110)
        return engine.run(start, end), model

    for fold, i in enumerate(windows, start=1):
        fit = dates[i-train:i]
        out = dates[i:i+test]
        scores = []
        for p in candidates:
            result, _ = backtest(fit[0], fit[-1], {fit[0].date().isoformat(): p})
            m = all_metrics(result.nav)
            valid = (result.n_fills > 0 and np.isfinite(result.total_return)
                     and m["max_drawdown"] >= -.10 and result.total_return > 0)
            scores.append(dict(fold=fold, **asdict(p), train_return=result.total_return,
                               train_drawdown=m["max_drawdown"], turnover=result.total_turnover,
                               eligible=bool(valid), run_id=result.manifest.run_id))
            if progress:
                progress(len(trials) + len(scores), len(windows) * len(candidates))
        winner = choose(scores)
        for row in scores:
            row["chosen"] = row is winner
        trials.extend(scores)
        pick = Policy(**{k: winner[k] for k in ("days", "count", "vol_pct")}) if winner else None
        schedule[out[0].date().isoformat()] = pick
        folds.append(dict(fold=fold, train_start=fit[0], train_end=fit[-1],
                          test_start=out[0], test_end=out[-1], sessions=len(out),
                          days=pick.days if pick else 0, count=pick.count if pick else 0,
                          vol_pct=pick.vol_pct if pick else 0,
                          train_return=winner["train_return"] if winner else np.nan,
                          train_drawdown=winner["train_drawdown"] if winner else np.nan,
                          qualified=sum(r["eligible"] for r in scores)))
    # 训练窗口到此结束。只跑一次验证期，包含跨窗挂单、费用和峰值。
    result, model = backtest(dates[train], dates[-1], schedule)
    _fold_metrics(folds, result, capital, "test")
    return AllocationRun(Validation(result, pd.DataFrame(folds), pd.DataFrame(trials)),
                         pd.DataFrame(model.decisions))
