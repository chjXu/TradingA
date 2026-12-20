"""只按训练收益和回撤选择风险参数，按时间顺序执行连续的样本外组合。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..exceptions import ConfigError
from ..strategy.momentum import ScheduledManagedMomentum
from .order import Order


def choose_parameters(trials: pd.DataFrame, limit: float) -> pd.DataFrame:
    """每轮独立选参。训练收益相同时优先回撤浅、目标波动低、弱市上限低的候选。"""
    if not 0 < limit < 1:
        raise ConfigError("回撤筛选阈值应在 0 和 1 之间。")
    columns = ["fold", "days", "target_vol_pct", "weak_cap_pct", "train_return",
               "train_drawdown", "train_fills"]
    choices = []
    for fold, group in trials[columns].groupby("fold", sort=True):
        valid = group[(group.train_fills > 0) & np.isfinite(group.train_return)
                      & group.train_drawdown.between(-limit, 0)]
        if valid.empty:
            choices.append(dict(fold=fold, days=0, target_vol_pct=0, weak_cap_pct=0,
                                train_return=np.nan, train_drawdown=np.nan, train_fills=0))
            continue
        ranked = valid.sort_values(
            ["train_return", "train_drawdown", "target_vol_pct", "weak_cap_pct", "days"],
            ascending=[False, False, True, True, True])
        choices.append(ranked.head(1).to_dict("records")[0])
    return pd.DataFrame(choices, columns=columns)


class SelectedMomentum(ScheduledManagedMomentum):
    """风险参数只在窗口首日更新，依原选股和复核时间表生效。"""

    def __init__(self, codes, *, choices: pd.DataFrame, research: dict):
        self.risk_schedule = {r.test_start.date().isoformat():
                              (int(r.target_vol_pct), int(r.weak_cap_pct))
                              for r in choices.itertuples()}
        # 无合格参数时清仓，空仓窗口不产生新信号。
        schedule = {r.test_start.date().isoformat(): max(2, int(r.days))
                    for r in choices.itertuples()}
        super().__init__(codes, schedule=schedule, research=research, cycle="monthly",
                         target_vol_pct=next(iter(self.risk_schedule.values()))[0] or 12,
                         market_filter=True)
        self.params["risk_schedule"] = self.risk_schedule

    def on_bar(self, ctx):
        pair = self.risk_schedule.get(ctx.date.date().isoformat())
        if pair is not None:
            self.target_vol, self.weak_cap = pair[0] / 100, pair[1] / 100
        if self.target_vol == 0:
            self.leader = None
            return [Order.clear(code, reason="训练期无回撤达标的候选") for code in ctx.held]
        return super().on_bar(ctx)
