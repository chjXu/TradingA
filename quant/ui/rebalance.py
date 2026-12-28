"""固定规则的五只 ETF 再平衡。仅回放本地快照，不运行参数搜索。"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ..analytics.metrics import all_metrics
from ..analytics.summary import sanity_checks
from ..backtest.allocation import validate_features
from ..backtest.engine import BacktestEngine
from ..data.snapshot import DailySnapshot, Sample
from ..data.vix import align_vix, load_vix
from ..exceptions import ConfigError
from ..portfolio.cost import CostModel
from ..strategy.dynamic_rebalance import DynamicRebalance
from . import allocation_study as study, presets, runner

CODES = study.CODES
BASE = tuple(presets.ASSET_DEFAULT_WEIGHTS[c] for c in CODES)
START = "2025-09-16"


def snapshot():
    spec = runner.RunSpec(strategy="managed_momentum", codes=CODES, params={"premium_filter": True},
                          benchmark=None, start=START, end=date.today().isoformat(), offline=True,
                          warmup=110, common_start=True)
    data = runner.prepare(spec)
    panel = data.source.get_panel(CODES)
    ref = panel[CODES[0]]
    vix = load_vix(runner.DEFAULT_CACHE_ROOT.parent / "VIX_History.csv")
    panel[CODES[0]] = ref.join(align_vix(ref.index, vix))
    end = min(f.index[-1] for f in panel.values())
    dates = data.sessions[data.sessions <= end]
    if len(dates) < 3 or dates[0] != pd.Timestamp(START):
        raise ConfigError("缺少固定起点的完整五只 ETF 行情，无法延续回撤记录。")
    return Sample(DailySnapshot(data.source, panel), dates, data.notes)


def run(weights, capital=1_000_000., *, sample=None):
    if not np.isfinite(capital) or capital <= 0:
        raise ConfigError("测算本金必须大于零。")
    sample = sample or snapshot()
    start, end = sample.sessions[[0, -1]]
    validate_features(sample, CODES, start)
    strategy = DynamicRebalance(CODES, weights, BASE)
    cost = CostModel()
    result = BacktestEngine(sample.source, strategy, initial_cash=capital, cost=cost,
                            warmup=110, fill="next_open").run(start, end)
    study.verify_costs(result, cost)
    failed = [c.name for c in sanity_checks(result) if c.ok is False and c.name != "成本拖累量级"]
    if failed:
        raise ConfigError(f"核对失败 {failed}")
    metrics = all_metrics(result.nav)
    pos = result.weights.reindex(columns=CODES, fill_value=0.).fillna(0.)
    pos["现金"] = result.cash / result.equity
    np.testing.assert_allclose(pos.sum(axis=1), 1.)
    summary = dict(起始=start.date(), 截止=end.date(), 累计收益=result.total_return,
                   最大回撤=metrics["max_drawdown"], 成交=result.n_fills, 已暂停=strategy.paused,
                   本金=capital, 运行编号=result.manifest.run_id)
    return dict(summary=pd.DataFrame([summary]), weights=pos.rename_axis("date").reset_index(),
                initial=pd.DataFrame([dict(zip(CODES, weights))]),
                nav=result.nav.rename("nav").rename_axis("date").reset_index(),
                decisions=pd.DataFrame(strategy.decisions), fills=result.fills,
                rejections=result.rejections)


if __name__ == "__main__":
    tables = run(study.local_weights(study.ROOT / "holdings.json"))
    study.save(tables, study.ROOT / "rebalance")
    print(tables["summary"].to_string(index=False))
