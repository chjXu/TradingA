"""用当前本地缓存复核标普 500 策略。运行 python -m quant.ui.vix_study。"""
from dataclasses import replace
from pathlib import Path

import pandas as pd

from ..strategy.vix_sp500 import CODE, KEY, THRESHOLD_KEY
from . import archive, presets, runner
from .schema import default_params

ROOT = archive.ROOT.parent / "vix_sp500"


def example(start: str = "2023-07-03") -> runner.RunSpec:
    return runner.RunSpec(
        strategy=KEY, codes=(CODE,), params=default_params(KEY, [CODE]),
        start=start, end="2026-12-15", benchmark=None, warmup=120,
        offline=True, common_start=True, cost_preset="realistic", fill="next_open",
    )


def threshold_example(start: str = "2023-07-03") -> runner.RunSpec:
    """沿用控仓版的行情、预热和成本，交易只取最近已知的 VIX 日收盘。"""
    return replace(example(start), strategy=THRESHOLD_KEY, params=default_params(THRESHOLD_KEY, [CODE]))


def profile_example(strategy: str = presets.DEFAULT_SINGLE_STRATEGY, start: str = "2023-07-03", *,
                    code: str = CODE, buy_threshold: int | None = None,
                    sell_threshold: int | None = None, keep_half: bool = False,
                    idle_bond: bool = False) -> runner.RunSpec:
    """使用与阈值扫描一致的标的、日期、预热期、成本与成交方式。"""
    params = presets.VIX_PROFILES[strategy].thresholds()
    if buy_threshold is not None:
        params["buy_threshold"] = buy_threshold
    if sell_threshold is not None:
        params["sell_threshold"] = sell_threshold
    if keep_half:
        params["keep_half"] = keep_half
    if idle_bond:
        params["idle_bond"] = idle_bond
    return replace(example(start), strategy=strategy, codes=(code,), params=params)


def compare(root: Path) -> pd.DataFrame:
    """每段都从相同初始资金重新开始。冻结规则，不按区间表现选参。"""
    rows = []
    for start in ("2023-07-03", "2025-09-16"):
        spec = example(start)
        sample = runner.prepare(spec)
        nav = {}
        for label, config in (
            ("买入持有", replace(spec, strategy="buy_and_hold", params={"weights": {CODE: 1.0}})),
            ("固定六成", replace(spec, strategy="diversification", params={"weights": [.6], "cycle": "monthly"})),
            ("仅均线", replace(spec, params={**spec.params, "vix_budget_pct": 0})),
            ("均线与 VIX 分档", replace(spec, params={**spec.params, "vix_budget_pct": 0, "peak_guard": True})),
            ("均线与 VIX 预算", spec),
            ("VIX 35 买入 / 15 卖出", threshold_example(start)),
        ):
            outcome = runner.run(config, sample=sample)
            if not outcome.ok:
                raise ValueError(outcome.failure)
            failed = [check.name for check in outcome.checks if check.ok is False]
            if failed:
                raise ValueError(f"回测检查未通过 {failed}")
            result = outcome.result
            nav[label] = result.nav
            rows.append(dict(start=result.start.date(), end=result.end.date(), sessions=len(result.nav),
                             strategy=label, total_return=result.total_return,
                             max_drawdown=outcome.metrics["max_drawdown"], sharpe=outcome.metrics["sharpe"],
                             average_weight=result.weights[CODE].mean(), fills=result.n_fills,
                             costs=result.total_costs))
            archive.save(*archive.bundle(outcome), root=root / "experiments")
        pd.DataFrame(nav).to_csv(root / f"nav-{start}.csv", index_label="date", encoding="utf-8-sig")
    result = pd.DataFrame(rows)
    result.to_csv(root / "comparison.csv", index=False, encoding="utf-8-sig")
    return result


if __name__ == "__main__":
    print(compare(ROOT).to_string(index=False))
