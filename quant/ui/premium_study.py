"""原五只 ETF 的溢价过滤配对实验。只读本地行情，输出到独立目录。"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..analytics.metrics import all_metrics
from ..analytics.research import daily_report
from ..analytics.summary import sanity_checks
from ..data.premium import LAG, with_premium
from . import archive, momentum_study, presets, runner

ROOT = archive.ROOT.parent / "premium_momentum"


def example(strategy=presets.DEFAULT_MOMENTUM_STRATEGY, train=252):
    spec, plan = momentum_study.profile_example(strategy, train)
    if train == 126:
        # 缩短训练期同时后移首轮起点，两个实验仍从同一天开始验证。
        spec = replace(spec, start="2025-03-17")
    return replace(spec, params={**spec.params, "premium_filter": True}), plan


def _run(spec, plan, sample):
    outcome = runner.run(spec, plan=plan, sample=sample)
    if not outcome.ok:
        raise RuntimeError(outcome.failure)
    for result in (outcome.result, outcome.validation.control):
        failed = [c.name for c in sanity_checks(result) if c.ok is False]
        if failed:
            raise RuntimeError(f"自检未通过 {failed}")
    folds = outcome.validation.folds
    assert (folds.train_end < folds.test_start).all()
    for key, result in (("test", outcome.result), ("control", outcome.validation.control)):
        np.testing.assert_allclose((1 + folds[key + "_return"]).prod(), 1 + result.total_return)
    return outcome


def compare(root: Path = ROOT, *, save_history: bool = False) -> pd.DataFrame:
    root.mkdir(parents=True, exist_ok=True)
    rows, folds, curves = [], [], {}
    for train in (252, 126):
        spec, plan = example(train=train)
        plain = replace(spec, params={k: v for k, v in spec.params.items() if k != "premium_filter"})
        sample = runner.prepare(plain)
        for lag in (LAG, 5):
            enhanced = with_premium(sample, spec.codes, spec.benchmark,
                                    runner.DEFAULT_CACHE_ROOT.parent / "premium", lag=lag)
            for key, profile in presets.MOMENTUM_PROFILES.items():
                spec, plan = example(key, train)
                result = _run(spec, plan, enhanced)
                before, after = result.validation.control, result.result
                prefix = f"{train}日训练_{profile.name}"
                assert before.nav.index.equals(after.nav.index)
                if curves:
                    assert after.nav.index.equals(next(iter(curves.values())).index)
                if lag == LAG:
                    # 在没有溢价特征的原始行情上独立重跑，逐日校验对照账户。
                    original, _ = momentum_study.profile_example(key, train)
                    baseline = _run(replace(original, start=spec.start), plan, sample)
                    pd.testing.assert_series_equal(baseline.result.nav, before.nav, check_exact=True)
                    assert baseline.validation.folds.days.equals(result.validation.folds.days)
                    curves[prefix + "_原策略"] = before.nav
                    name, content = archive.bundle(result)
                    archive.save(name, content, root=root / "archives")
                    if save_history and train == 252:
                        archive.save(name, content)
                else:
                    pd.testing.assert_series_equal(curves[prefix + "_原策略"], before.nav, check_exact=True)
                curves[f"{prefix}_延迟{lag}日"] = after.nav
                folds.append(result.validation.folds.assign(策略=profile.name, 训练天数=train, 延迟天数=lag))
                row = {"策略": profile.name, "训练天数": train, "延迟天数": lag,
                       "起始": after.start.date(), "截止": after.end.date(), "样本外天数": len(after.nav)}
                for label, portfolio in (("原", before), ("新", after)):
                    metrics = all_metrics(portfolio.nav, rf=spec.rf)
                    row.update({label + "收益": portfolio.total_return, label + "最大回撤": metrics["max_drawdown"],
                                label + "夏普": metrics["sharpe"], label + "成交笔数": portfolio.n_fills,
                                label + "平均仓位": daily_report(portfolio).exposure.mean(),
                                label + "成本": portfolio.total_costs})
                row["收益变化"] = row["新收益"] - row["原收益"]
                row["回撤改善"] = row["新最大回撤"] - row["原最大回撤"]
                rows.append(row)
                print(prefix, lag, f"{row['新收益']:+.2%}", f"{row['新最大回撤']:.2%}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(root / "comparison.csv", index=False, encoding="utf-8-sig")
    pd.concat(folds).to_csv(root / "folds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(curves).to_csv(root / "nav.csv", index_label="date", encoding="utf-8-sig")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="将两套主验证保存到工作台历史")
    compare(save_history=parser.parse_args().history)
