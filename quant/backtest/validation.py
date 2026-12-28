"""滚动样本外验证。每个训练窗独立，验证期使用一个连续的账户。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Callable

import numpy as np
import pandas as pd

from ..analytics.metrics import all_metrics
from ..data.calendar import TradingCalendar
from ..data.premium import validate_premium
from ..data.snapshot import Sample
from ..exceptions import ConfigError
from ..portfolio.cost import CostModel
from ..strategy.momentum import (ManagedMomentum, MomentumStrategy,
                                 ScheduledManagedMomentum, ScheduledMomentum)
from .engine import BacktestEngine
from .recorder import BacktestResult
from .risk import RiskLimits


@dataclass(frozen=True)
class WalkForward:
    candidates: tuple[int, ...] = (5, 10, 20, 40, 60)
    train: int = 252
    test: int = 63
    objective: str = "sharpe"

    def __post_init__(self) -> None:
        days = tuple(sorted(set(self.candidates)))
        if not 2 <= len(days) <= 12 or min(days) < 2 or max(days) > 250:
            raise ConfigError("请选择 2 到 12 个不同的回看期，范围为 2 至 250 日。")
        if self.train < 20 or self.test < 5 or max(days) >= self.train:
            raise ConfigError("训练期至少 20 日且需长于最大回看期，验证期至少 5 日。")
        if self.objective not in ("sharpe", "total_return", "calmar"):
            raise ConfigError("不支持的训练目标。")
        object.__setattr__(self, "candidates", days)


@dataclass(frozen=True)
class Validation:
    result: BacktestResult
    folds: pd.DataFrame
    trials: pd.DataFrame
    control: BacktestResult | None = None


def _fold_metrics(folds: list[dict], result: BacktestResult, initial_cash: float, prefix: str):
    """窗口用期初前一收盘净值作基数，包含交界日的盈亏，回撤峰值在窗内重置。"""
    prior = initial_cash
    for fold in folds:
        equity = result.equity.loc[fold["test_start"]:fold["test_end"]]
        path = np.r_[prior, equity.to_numpy()]
        fold[prefix + "_return"] = path[-1] / prior - 1
        fold[prefix + "_drawdown"] = (path / np.maximum.accumulate(path) - 1).min()
        prior = path[-1]


def walk_forward(sample: Sample, codes: tuple[str, ...], plan: WalkForward, *,
                 cycle: str, hold_cash_when_negative: bool, initial_cash: float,
                 cost: CostModel, risk: RiskLimits, rf: float, benchmark: str | None,
                 target_vol_pct: int | None = None, market_filter: bool = True,
                 weak_cap_pct: int = 0, warmup: int = 0, premium_filter: bool = False,
                 progress: Callable[[int, int], None] | None = None) -> Validation:
    sessions = sample.sessions
    if cycle not in ("daily", "weekly", "monthly"):
        raise ConfigError("滚动验证支持每日、每周和每月调仓。")
    if len(sessions) < plan.train + plan.test:
        raise ConfigError(f"可用 {len(sessions)} 个交易日，至少需要 {plan.train + plan.test} 日。")
    windows = range(plan.train, len(sessions), plan.test)
    trials, folds = [], []
    schedule = {}
    engine_args = dict(initial_cash=initial_cash, cost=cost, risk=risk,
                       risk_free_rate=rf, fill="next_open")
    managed = target_vol_pct is not None
    if premium_filter:
        if not managed:
            raise ConfigError("溢价分位过滤需配合动态仓位动量策略使用。")
        validate_premium(sample, codes, sessions[plan.train])
    original_args = dict(cycle=cycle, hold_cash_when_negative=hold_cash_when_negative)
    strategy_args = (dict(cycle=cycle, target_vol_pct=target_vol_pct, market_filter=market_filter,
                          weak_cap_pct=weak_cap_pct)
                     if managed else original_args)
    strategy_cls = ManagedMomentum if managed else MomentumStrategy
    policy_cls = ScheduledManagedMomentum if managed else ScheduledMomentum
    history = max(plan.candidates)
    if managed:
        history = max(history, ManagedMomentum.trend_days if market_filter else ManagedMomentum.vol_days + 1)
        if plan.train < history:
            raise ConfigError(f"动态仓位策略的训练期至少需要 {history} 个交易日。")
    earliest = TradingCalendar().prev_session(sessions[0], warmup) if warmup else sessions[0]
    total = len(windows) * len(plan.candidates) + 1 + int(managed)
    for step, i in enumerate(windows, start=1):
        train = sessions[i - plan.train:i]
        test = sessions[i:i + plan.test]
        # 所有候选共用同样多的历史，第一窗没有更早数据时从空仓开始。
        offset = i - plan.train - history
        history_start = sessions[offset] if offset >= 0 else earliest
        ranked = []
        for days in plan.candidates:
            strategy = strategy_cls(codes, days=days, **strategy_args)
            engine = BacktestEngine(sample.source, strategy, warmup=history_start, **engine_args)
            fitted = engine.run(train[0], train[-1])
            metrics = all_metrics(fitted.nav, rf=rf)
            score = metrics[plan.objective]
            eligible = isfinite(score) and fitted.n_fills > 0
            trials.append(dict(fold=step, days=days, score=score, eligible=eligible,
                               train_return=fitted.total_return, train_drawdown=metrics["max_drawdown"],
                               train_fills=fitted.n_fills, run_id=fitted.manifest.run_id))
            if eligible:
                ranked.append((score, days))
            if progress:
                progress(len(trials), total)
        if not ranked:
            raise ConfigError(f"第 {step} 个训练窗没有可评分的成交记录，请调整训练期或指标。")
        # 候选按天数升序，同分取较短者。只看训练窗，不读取验证期收益。
        best_score, best_days = max(ranked, key=lambda item: item[0])
        schedule[test[0].date().isoformat()] = best_days
        folds.append(dict(fold=step, train_start=train[0], train_end=train[-1],
                          test_start=test[0], test_end=test[-1], days=best_days,
                          score=best_score, sessions=len(test)))

    research = {**asdict(plan), "train_ids": [t["run_id"] for t in trials]}

    def evaluate(cls, args):
        policy = cls(codes, schedule=schedule, research=research, **args)
        engine = BacktestEngine(sample.source, policy, benchmark=benchmark,
                                warmup=sessions[plan.train - history], **engine_args)
        return engine.run(sessions[plan.train], sessions[-1])

    # 固定原动量训练结果，只在连续验证账户上加入溢价限制，隔离选参变化的影响。
    policy_args = {**strategy_args, "premium_filter": True} if premium_filter else strategy_args
    result = evaluate(policy_cls, policy_args)
    _fold_metrics(folds, result, initial_cash, "test")
    control = None
    if managed:
        # 保留相同的逐窗选参，只移除本次要评估的限制。
        if progress:
            progress(total - 1, total)
        if premium_filter:
            control = evaluate(ScheduledManagedMomentum, strategy_args)
        else:
            control = evaluate(ScheduledMomentum, dict(cycle=cycle, hold_cash_when_negative=True))
        _fold_metrics(folds, control, initial_cash, "control")
    if progress:
        progress(total, total)
    return Validation(result, pd.DataFrame(folds), pd.DataFrame(trials), control)
