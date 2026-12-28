"""标普 500 ETF 的 VIX 收盘阈值扫描。运行 python -m quant.ui.vix_grid。"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.vix import validate_vix
from ..analytics.summary import sanity_checks
from ..backtest.engine import BacktestEngine
from ..strategy.registry import build
from ..strategy.vix_sp500 import CODE
from . import archive, runner
from .presets import cost_model_for
from .vix_study import ROOT as STUDY_ROOT, threshold_example

ROOT = STUDY_ROOT / "threshold_grid"
LIMIT = 0.10
SPLIT = "2025-09-16"
BASELINE = (35, 15)


def threshold_spec(buy: int, sell: int, *, start: str = "2023-07-03"):
    return replace(threshold_example(start), params=dict(buy_threshold=int(buy), sell_threshold=int(sell)))


def signal_groups(closes, maximum: int = 200):
    """按完整买卖条件序列分组。两条线每一天的真假都相同才复用，拒单也不影响等价性。"""
    values = np.asarray(closes, dtype=float)
    if not len(values) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("VIX 收盘序列缺失或异常。")
    high = {b: np.packbits(values >= b).tobytes() for b in range(2, maximum + 1)}
    low = {s: np.packbits(values <= s).tobytes() for s in range(1, maximum)}
    groups = {}
    for buy in high:
        for sell in range(1, buy):
            # 初始全现金，买入条件从未成立时，任何卖出线都不会产生交易。
            key = (high[buy], low[sell]) if any(high[buy]) else None
            groups.setdefault(key, []).append((buy, sell))
    return list(groups.values())


def rank(frame: pd.DataFrame, limit: float = LIMIT) -> pd.DataFrame:
    """仅对有成交且连续净值回撤未超限的组合排名，不对数字取整。"""
    allowed = ((frame["成交笔数"] > 0) & frame["最大回撤"].between(-limit, 0)
               & np.isfinite(frame["累计收益"]))
    return frame.loc[allowed].sort_values(
        ["累计收益", "最大回撤", "成交笔数", "买入", "卖出"],
        ascending=[False, False, True, True, True], ignore_index=True)


def winners(frame: pd.DataFrame) -> list[tuple[int, int]]:
    eligible = rank(frame)
    if eligible.empty:
        return []
    top = eligible.loc[eligible["累计收益"] == eligible.iloc[0]["累计收益"]]
    return list(top[["买入", "卖出"]].itertuples(index=False, name=None))


def combined(full: pd.DataFrame, recent: pd.DataFrame) -> pd.DataFrame:
    """按完整区间排序，后段空仓重跑的结果只用于横向对照。"""
    keys = ["买入", "卖出"]
    tail = recent[keys + ["累计收益", "最大回撤", "成交笔数", "完整买卖", "达标"]]
    return rank(full).merge(tail, on=keys, validate="one_to_one", suffixes=("", "（后段）"))


def _input(start: str):
    spec = threshold_example(start)
    records, _ = archive.history()
    for rec in records:
        if rec.info["spec"] == spec.to_payload() and archive.can_reuse(rec, spec):
            return archive.original_sample(rec, spec), rec
    return runner.prepare(spec), None


def _metrics(result, length: int) -> dict:
    nav = result.nav.iloc[:length]
    fills = result.fills
    if length != len(result.nav):
        fills = fills.loc[fills.date <= nav.index[-1]]
    values = np.r_[1., nav.to_numpy()]
    exposure = result.weights[CODE].iloc[:length] if CODE in result.weights else pd.Series([0.])
    return {"开始": str(nav.index[0].date()), "截止": str(nav.index[-1].date()),
            "天数": len(nav), "累计收益": values[-1] - 1,
            "最大回撤": float((values / np.maximum.accumulate(values) - 1).min()),
            "成交笔数": len(fills), "完整买卖": int((fills.side == "sell").sum()),
            "平均仓位": float(exposure.mean()), "期末持仓": bool(exposure.iloc[-1] > 0)}


def run_one(sample, buy, sell):
    start = str(sample.sessions[0].date())
    spec = threshold_spec(buy, sell, start=start)
    outcome = runner.run(spec, sample=sample)
    if not outcome.ok:
        raise ValueError(f"{buy}/{sell} 回测失败，{outcome.failure}")
    if (not sample.sessions.equals(outcome.result.nav.index)
            or any(c.ok is False for c in outcome.checks)):
        raise ValueError(f"{buy}/{sell} 交易日期或账户检查不通过。")
    return outcome


def _evaluate(sample, pairs, split):
    rows = []
    for buy, sell in pairs:
        outcome = run_one(sample, buy, sell)
        r = outcome.result
        metrics = _metrics(r, len(r.nav))
        if not np.isclose(metrics["最大回撤"], outcome.metrics["max_drawdown"], atol=1e-12, rtol=0):
            raise ValueError("连续净值与引擎回撤不一致。")
        rows.append(((buy, sell), metrics, _metrics(r, split) if split else None))
    return rows


def _save(root: Path, name: str, groups, computed, index: int) -> pd.DataFrame:
    rows = [{"买入": buy, "卖出": sell, **computed[group[0]][index]}
            for group in groups for buy, sell in group]
    table = pd.DataFrame(rows).sort_values(["买入", "卖出"], ignore_index=True)
    table["达标"] = table["最大回撤"].between(-LIMIT, 0) & (table["成交笔数"] > 0)
    table.to_csv(root / f"{name}.csv", encoding="utf-8-sig", index=False)
    eligible = rank(table)
    print(name, "有成交", (table["成交笔数"] > 0).sum(), "达标", len(eligible), flush=True)
    print(eligible.head(6).to_string(index=False), flush=True)
    return table


def scan(root: Path = ROOT, workers: int = 4):
    root.mkdir(parents=True, exist_ok=True)
    full, original = _input("2023-07-03")
    recent, previous = _input(SPLIT)
    split = full.sessions.searchsorted(pd.Timestamp(SPLIT))
    if not 0 < split < len(full.sessions) or not full.sessions[split:].equals(recent.sessions):
        raise ValueError("后段日期与完整区间不一致。")
    bars = full.source.get_bars(CODE).loc[full.sessions]
    common = ["open", "high", "low", "close", "volume", "vix_date", "vix_close"]
    pd.testing.assert_frame_equal(bars.loc[recent.sessions, common],
                                  recent.source.get_bars(CODE).loc[recent.sessions, common],
                                  check_exact=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, sample, record, cut in (("full", full, original, split), ("recent", recent, previous, 0)):
            data = sample.source.get_bars(CODE).loc[sample.sessions]
            validate_vix(data, close_only=True)
            baseline = run_one(sample, *BASELINE)
            if record:
                pd.testing.assert_series_equal(record.nav(), baseline.result.nav, check_names=False,
                                               check_freq=False, rtol=0, atol=1e-12)
            groups = signal_groups(data.vix_close)
            print(name, "原记录", record.path.name if record else "本地行情", "条件序列", len(groups), flush=True)
            pairs = [group[0] for group in groups]
            jobs = [pool.submit(_evaluate, sample, pairs[i:i+8], cut) for i in range(0, len(pairs), 8)]
            computed = {}
            for job in jobs:
                for pair, total, train in job.result():
                    computed[pair] = total, train
                if len(computed) % 80 == 0:
                    print(name, len(computed), "/", len(groups), flush=True)
            _save(root, name, groups, computed, 0)
            if cut:
                _save(root, "train", groups, computed, 1)
    review(root, full, recent)


def _stress(sample, spec):
    """保持阈值不变，佣金、最低佣金和滑点翻倍，重新按整手撮合。"""
    cost = cost_model_for(spec.cost_preset)
    cost = replace(cost, commission_rate=2 * cost.commission_rate,
                   commission_min=2 * cost.commission_min, slippage_bps=2 * cost.slippage_bps)
    engine = BacktestEngine(sample.source, build(spec.to_build_spec()), cost=cost,
                            initial_cash=spec.initial_cash, risk_free_rate=spec.rf,
                            fill=spec.fill, risk=spec.risk, warmup=spec.warmup)
    result = engine.run(sample.sessions[0], sample.sessions[-1])
    if not result.nav.index.equals(sample.sessions) or any(c.ok is False for c in sanity_checks(result)):
        raise ValueError("加压回测未通过检查。")
    return _metrics(result, len(result.nav))


def review(root, full, recent):
    """对所有并列首名独立复算，归档并核对前段排名及后段表现。"""
    tables = {period: pd.read_csv(root / f"{period}.csv", float_precision="round_trip")
              for period in ("full", "recent", "train")}
    ranked = combined(tables["full"], tables["recent"])
    selected = {period: winners(frame) for period, frame in tables.items()}
    if not selected["full"]:
        raise ValueError("未找到有成交且回撤达标的组合。")
    ranked.to_csv(root / "ranked.csv", index=False, encoding="utf-8-sig")
    train = rank(tables["train"])
    picks = train[train["累计收益"] == train["累计收益"].max()]
    combined(picks, tables["recent"]).to_csv(root / "split.csv", index=False, encoding="utf-8-sig")
    finalists = set([BASELINE, *selected["full"], *selected["recent"]])
    rows = []
    for period, sample in (("full", full), ("recent", recent)):
        table = tables[period].set_index(["买入", "卖出"])
        curves = {}
        for pair in sorted(finalists):
            outcome = run_one(sample, *pair)
            result = outcome.result
            actual = _metrics(result, len(result.nav))
            expected = table.loc[pair]
            for field in ("累计收益", "最大回撤", "成交笔数", "完整买卖"):
                if actual[field] != expected[field]:
                    raise ValueError(f"{period} {pair} 的{field}与独立回测不一致。")
            stress = _stress(sample, outcome.spec)
            path = archive.save(*archive.bundle(outcome), root=root / "archives")
            rows.append({"买入": pair[0], "卖出": pair[1], **actual,
                         "交易成本": result.total_costs, "期末权益": result.final_equity,
                         "加倍成本收益": stress["累计收益"], "加倍成本回撤": stress["最大回撤"],
                         "档案": path.name})
            curves[f"{pair[0]}/{pair[1]}"] = result.nav
        pd.DataFrame(curves).to_csv(root / f"nav_{period}.csv", index_label="日期", encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(root / "finalists.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    scan()
