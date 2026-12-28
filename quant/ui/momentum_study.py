"""原五只 ETF 的离线对照研究。运行 python -m quant.ui.momentum_study。"""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..analytics.metrics import all_metrics
from ..analytics.research import daily_report
from ..analytics.summary import sanity_checks
from ..backtest.validation import WalkForward
from . import archive, presets, runner


def example(train: int = 252) -> tuple[runner.RunSpec, WalkForward]:
    """保留历史研究的 12% 波动目标、弱市空仓对照。"""
    spec = runner.RunSpec(
        strategy="managed_momentum", codes=presets.ASSET_DEFAULT_CODES["ETF"],
        params=dict(cycle="monthly", target_vol_pct=12, market_filter=True),
        start="2024-09-02", end="2026-12-15", initial_cash=1_000_000.0,
        common_start=True, warmup=100, offline=True, fill="next_open", cost_preset="realistic",
    )
    return spec, WalkForward((21, 41, 61, 81), train, 63, "sharpe")


def profile_example(strategy: str = presets.DEFAULT_MOMENTUM_STRATEGY, train: int = 252):
    """两套命名策略共用原研究的五只标的、训练窗口、成本与本地快照设置。"""
    spec, plan = example(train)
    params = dict(cycle="monthly", **presets.MOMENTUM_PROFILES[strategy].risk_params())
    return replace(spec, strategy=strategy, params=params), plan


def compare(root: Path) -> pd.DataFrame:
    root.mkdir(parents=True, exist_ok=True)
    sample = runner.prepare(example()[0])
    rows = []
    for train in (252, 126):
        managed, plan = example(train)
        original = replace(managed, strategy="momentum",
                           params=dict(cycle="monthly", hold_cash_when_negative=True))
        dates = sample.sessions[train:]
        navs = pd.DataFrame(index=dates)

        def record(label, result):
            assert result.nav.index.equals(dates)
            assert not [c.name for c in sanity_checks(result) if c.ok is False]
            m = all_metrics(result.nav, rf=managed.rf)
            daily = daily_report(result)
            navs[label] = result.nav
            rows.append({"训练天数": train, "策略": label, "开始": dates[0].date(),
                         "截止": dates[-1].date(), "样本外天数": len(dates),
                         "累计收益": result.total_return, "最大回撤": m["max_drawdown"],
                         "年化波动": m["annual_volatility"], "夏普": m["sharpe"],
                         "平均仓位": daily.exposure.mean(), "成交笔数": result.n_fills,
                         "交易成本": result.total_costs, "运行编号": result.manifest.run_id})
            print(train, label, f"{result.total_return:+.2%}", f"{m['max_drawdown']:.2%}", flush=True)

        for spec, label in ((original, "原版滚动"), (managed, "动态仓位滚动")):
            outcome = runner.run(spec, plan=plan, sample=sample)
            if not outcome.ok:
                raise RuntimeError(outcome.failure)
            validation = outcome.validation
            folds = validation.folds
            assert (folds.train_end < folds.test_start).all()
            assert np.isclose((1 + folds.test_return).prod(), 1 + outcome.result.total_return)
            record(label, outcome.result)
            if validation.control is not None:
                record("原版沿用动态版回看期", validation.control)
            archive.save(*archive.bundle(outcome), root=root / "archives")
            folds.to_csv(root / f"{train}_{spec.strategy}.csv", index=False, encoding="utf-8-sig")

        # 固定周期只跑相同的样本外日期，训练期数据仅用于指标预热。
        for spec, label in ((original, "原版固定60日"),
                            (replace(managed, params={**managed.params, "market_filter": False}),
                             "固定60日仅控波动"),
                            (managed, "固定60日控波动和市场过滤")):
            fixed = replace(spec, start=str(dates[0].date()), params={**spec.params, "days": 61})
            outcome = runner.run(fixed, sample=replace(sample, sessions=dates))
            if not outcome.ok:
                raise RuntimeError(outcome.failure)
            record(label, outcome.result)
        navs.to_csv(root / f"{train}_nav.csv", encoding="utf-8-sig", index_label="日期")
    table = pd.DataFrame(rows)
    table.to_csv(root / "comparison.csv", index=False, encoding="utf-8-sig")
    return table


if __name__ == "__main__":
    compare(archive.ROOT.parent / "managed_momentum")
