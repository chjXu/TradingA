"""动态仓位、滚动样本外隔离和对照组一致性。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant.backtest.risk import RiskLimits
from quant.backtest.momentum_selection import SelectedMomentum, choose_parameters
from quant.backtest.validation import WalkForward, walk_forward
from quant.data.calendar import TradingCalendar
from quant.data.snapshot import DailySnapshot, Sample
from quant.strategy.momentum import ManagedMomentum
from quant.strategy import build
from quant.ui import presets, schema, sweep
from quant.ui.momentum_study import profile_example
from quant.ui.presets import cost_model_for
from quant.ui.momentum_grid import comparison_table
from quant.ui.runner import RunSpec


def prices(strong=5, noise=.002):
    dates = pd.bdate_range(end="2025-06-09", periods=90)
    return {code: pd.Series(10 * np.cumprod(1 + (.003 if i < strong else -.003)
                                              + noise * np.sin(np.arange(90) + i)), index=dates)
            for i, code in enumerate("ABCDE")}


def market(series, *, held=(), halted=()):
    dates = series["B"].index
    return SimpleNamespace(
        codes=tuple(series), held=held, date=dates[-1], prev_date=None,
        calendar=TradingCalendar.from_sessions(dates),
        close=lambda c, n: series[c].tail(n), bar=lambda c: {"volume": 0 if c in halted else 1})


@pytest.mark.parametrize("strong, cap", [(5, 1.), (4, 1.), (3, .75), (2, 0.), (0, 0.)])
def test_market_filter_and_no_leverage(strong, cap):
    ctx = market(prices(strong), held=("A",))
    strategy = ManagedMomentum(ctx.codes)
    assert strategy._exposure(ctx, "A")[0] == cap
    if not cap:
        order, = strategy.on_bar(ctx)
        assert order.code == "A" and order.target_weight == 0


def test_volatility_and_data_gaps():
    series = prices(1, noise=.025)
    ctx = market(series)
    strategy = ManagedMomentum(ctx.codes, market_filter=False)
    vol = series["A"].pct_change().tail(20).std() * 252 ** .5
    assert strategy._exposure(ctx, "A")[0] == pytest.approx(.12 / vol)
    assert strategy._exposure(market(series, halted=("A",)), "A")[0] == 0.
    series["A"] = series["A"].drop(series["A"].index[-5])
    assert strategy._exposure(ctx, "A")[0] == 0.
    series["A"] = series["B"] * 0 + 10
    assert strategy._exposure(ctx, "A")[0] == 0.


@pytest.mark.parametrize("vol", [16, 20, 24])
def test_weak_market_cap_is_a_ceiling_not_a_minimum(vol):
    ctx = market(prices(2))
    policy = ManagedMomentum(ctx.codes, target_vol_pct=vol, weak_cap_pct=30)
    order, = policy.on_bar(ctx)
    assert order.target_weight == .30
    assert policy._exposure(market(prices(3)), "A")[0] == .75
    assert policy._exposure(market(prices(4)), "A")[0] == 1.
    turbulent = prices(2, noise=.09)
    sigma = turbulent["A"].pct_change().tail(20).std() * np.sqrt(252)
    assert vol / 100 / sigma < .3
    assert policy._exposure(market(turbulent), "A")[0] == pytest.approx(vol / 100 / sigma)
    assert policy._exposure(market(prices(2), halted=("A",)), "A")[0] == 0
    assert policy.on_bar(market(prices(0))) == []
    assert ManagedMomentum(ctx.codes, market_filter=False, weak_cap_pct=10)._exposure(ctx, "A")[0] == 1


def test_legacy_weak_cap_default_and_invalid_values():
    params = dict(cycle="monthly", target_vol_pct=12, market_filter=True)
    spec = RunSpec(strategy="managed_momentum", codes=("159655",), params=params)
    assert spec.params["weak_cap_pct"] == 0 and "weak_cap_pct" not in params
    for cap in (-1, 76, 1.5, True):
        with pytest.raises(ValueError):
            ManagedMomentum(spec.codes, weak_cap_pct=cap)


@pytest.mark.parametrize("key, label, target", [
    ("momentum_growth", "收益型", 20), ("momentum_stable", "稳健型", 16),
])
def test_named_momentum_defaults_and_fixed_risk(key, label, target):
    spec, plan = profile_example(key)
    assert spec.codes == presets.ASSET_DEFAULT_CODES["ETF"]
    assert spec.offline and spec.warmup == 100 and spec.fill == "next_open"
    assert plan == WalkForward((21, 41, 61, 81), 252, 63, "sharpe")
    assert spec.params == dict(cycle="monthly", target_vol_pct=target, weak_cap_pct=40,
                               market_filter=True)
    assert RunSpec.from_payload(spec.to_payload()) == spec
    assert schema.default_params(key, spec.codes) == {**spec.params, "days": 61}
    policy = build(spec.to_build_spec())
    assert policy.name == label and policy.target_vol == target / 100 and policy.weak_cap == .4
    assert {a.key for a in sweep.axis_specs(key) if a.target == "param"} == {"days", "cycle"}
    for override in (dict(market_filter=False), dict(weak_cap_pct=0), dict(target_vol_pct=12)):
        with pytest.raises(ValueError, match="固定"):
            build({**spec.to_build_spec(), **override})


def test_risk_selection_uses_only_training_and_unrounded_drawdown():
    frame = pd.DataFrame(dict(
        fold=[1, 1, 1, 1, 2], days=[21, 41, 61, 81, 21],
        target_vol_pct=[16, 20, 24, 16, 24], weak_cap_pct=[0, 30, 40, 20, 10],
        train_fills=[12, 10, 14, 0, 4], train_drawdown=[-.09, -.10, -.100001, 0., -.13],
        train_return=[.14, .19, .35, .2, .3], test_return=[2., -.8, 1., 0., 4.]))
    chosen = choose_parameters(frame, .10)
    assert chosen.days.tolist() == [41, 0]
    frame.test_return *= -1
    frame.loc[frame.fold == 2, "train_drawdown"] = -.08
    pd.testing.assert_series_equal(chosen.iloc[0], choose_parameters(frame, .10).iloc[0])
    chosen["test_start"] = pd.to_datetime(["2025-05-06", "2025-06-09"])
    ctx = market(prices(2), held=("A",))
    policy = SelectedMomentum(ctx.codes, choices=chosen, research={})
    order, = policy.on_bar(ctx)
    assert order.target_weight == 0 and policy.leader is None


def test_grid_ranking_uses_unrounded_drawdowns_and_matching_window(tmp_path):
    data = pd.DataFrame({
        "训练天数": [252, 252, 252, 126], "波动目标%": [20, 24, 16, 24],
        "弱市上限%": [40, 50, 0, 10], "开始": ["2025-09-16"] * 3 + ["2025-03-17"],
        "截止": ["2026-12-15"] * 4, "累计收益": [.14, .15, .12, .57],
        "最大回撤": [-.0999996, -.1000002, -.08, -.09],
    })
    data.to_csv(tmp_path / "comparison.csv", index=False)
    data.iloc[::-1].to_csv(tmp_path / "stress.csv", index=False)
    table = comparison_table(tmp_path, 252)
    assert table["波动目标%"].tolist() == [20, 16, 24]
    assert table["累计收益（成本加压）"].tolist() == [.14, .12, .15]
    assert table["回撤达标"].tolist() == [True, True, False]


def test_older_suspension_does_not_erase_sixty_observed_closes():
    series = prices(3)
    series["C"] = series["C"].drop(series["C"].index[-35])
    ctx = market(series)
    assert ManagedMomentum(ctx.codes)._exposure(ctx, "A")[0] == .75
    assert ManagedMomentum(ctx.codes)._exposure(market(series, halted=("C",)), "A")[0] == 0.


def test_weekly_review_resizes_without_switching_the_monthly_winner():
    series = prices()
    ctx = market(series)
    policy = ManagedMomentum(ctx.codes)
    policy.leader = "A"
    series["B"].iloc[-1] *= 1.1
    ctx.prev_date = pd.Timestamp("2025-06-06")
    assert policy._pick(policy._score(ctx), ctx) == "B"
    order, = policy.on_bar(ctx)
    assert order.code == "A"
    ctx.date, ctx.prev_date = pd.Timestamp("2025-06-10"), ctx.date
    ctx.calendar = TradingCalendar.from_sessions(series["A"].index.union([ctx.date]))
    assert policy.on_bar(ctx) == []


@pytest.mark.parametrize("options", [{"target_vol_pct": 0}, {"target_vol_pct": 101},
                                     {"target_vol_pct": True}, {"market_filter": "false"}])
def test_invalid_controls(options):
    with pytest.raises(ValueError):
        ManagedMomentum(["A"], **options)


def validate(shock=False):
    dates = pd.bdate_range("2024-01-02", periods=198)
    frames = {}
    for i, code in enumerate(("159655", "159659")):
        returns = .002 + .009 * np.sin(np.arange(len(dates)) / 2 + i)
        if shock:
            returns[160:] = -.015
        close = 10 * np.cumprod(1 + returns)
        frames[code] = pd.DataFrame(dict(open=close, high=close, low=close, close=close,
                                         volume=1_000_000), index=dates)
    sample = Sample(DailySnapshot(None, frames), dates[65:], ())
    return walk_forward(sample, tuple(frames), WalkForward((11, 21), 75, 20),
                        cycle="monthly", hold_cash_when_negative=True, initial_cash=1e6,
                        cost=cost_model_for("realistic"), risk=RiskLimits(), rf=.02,
                        benchmark=None, target_vol_pct=12, warmup=65)


def test_oos_future_prices_cannot_change_prior_selection_or_orders():
    baseline, changed = validate(), validate(shock=True)
    folds = baseline.folds
    assert folds.sessions.to_list() == [20, 20, 18]
    assert (folds.train_end < folds.test_start).all()
    assert not baseline.result.nav.equals(changed.result.nav)
    pd.testing.assert_frame_equal(baseline.trials.query("fold < 3"), changed.trials.query("fold < 3"))
    for name, prefix in (("result", "test"), ("control", "control")):
        r = getattr(baseline, name)
        assert r.start == folds.iloc[0].test_start
        assert r.fills.iloc[0].date == r.nav.index[1]
        pd.testing.assert_series_equal(r.nav.iloc[:20], getattr(changed, name).nav.iloc[:20])
        assert (folds[prefix + "_return"] + 1).prod() == pytest.approx(r.nav.iloc[-1])
        for f in folds.itertuples():
            i = r.nav.index.get_loc(f.test_start)
            nav = r.nav.iloc[max(0, i - 1):i + f.sessions]
            assert getattr(f, prefix + "_drawdown") == pytest.approx((nav / nav.cummax() - 1).min())
