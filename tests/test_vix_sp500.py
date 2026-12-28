from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant.data.vix import align_vix, load_vix, validate_vix
from quant.exceptions import DataError
from quant.strategy.vix_sp500 import CODE, VixSP500, VixThreshold, vix_cap
from quant.strategy.registry import build
from quant.ui import presets, runner, schema, sweep
from quant.ui.vix_study import example, profile_example, threshold_example


@pytest.mark.parametrize("key, name, buy, sell", [
    ("vix_extreme", "极端恐慌型", 36, 14),
    ("vix_balanced", "均衡型", 30, 15),
])
def test_editable_thresholds_and_spec_roundtrip(key, name, buy, sell):
    fixed = dict(buy_threshold=buy, sell_threshold=sell)
    spec = profile_example(key)
    assert spec == replace(threshold_example(), strategy=key, params=fixed)
    assert schema.default_params(key, [CODE]) == fixed
    assert replace(spec, params={}).params == fixed
    assert runner.RunSpec.from_payload(spec.to_payload()) == spec
    assert presets.STRATEGY_LABELS[key] == build(spec.to_build_spec()).name == name
    axes = {a.key for a in sweep.axis_specs(key)}
    assert {"buy_threshold", "sell_threshold"} <= axes and "fill" not in axes
    other = profile_example(key, code="159659", buy_threshold=31, sell_threshold=17)
    assert runner.RunSpec.from_payload(other.to_payload()) == other
    assert other.params == {"buy_threshold": 31, "sell_threshold": 17}
    strategy = build(other.to_build_spec())
    assert bool(strategy.opening_orders) == (key == "vix_extreme")
    if strategy.opening_orders:
        assert strategy.opening_orders[0].code == "159659"
    bar = pd.Series(dict(volume=1, vix_date=20250102, vix_close=31.))
    ctx = SimpleNamespace(bar=lambda c: bar if c == "159659" else None, is_held=lambda c: False)
    assert strategy.on_bar(ctx)[0].code == "159659"
    bar.vix_close = 17.
    ctx.is_held = lambda c: c == "159659"
    assert strategy.on_bar(ctx)[0].code == "159659"
    for params in (dict(buy_threshold=sell), dict(sell_threshold=buy), dict(buy_threshold=float(buy))):
        with pytest.raises(ValueError, match="阈值"):
            build({**spec.to_build_spec(), **params})
    assert not runner.run(replace(spec, fill="legacy")).ok
    assert not runner.run(replace(spec, codes=(CODE, "159659"))).ok


def test_vix_and_momentum_defaults_are_independent():
    from quant.ui.momentum_study import profile_example as momentum_profile

    assert presets.DEFAULT_SINGLE_STRATEGY == profile_example().strategy == "vix_extreme"
    assert momentum_profile()[0].strategy == presets.DEFAULT_MOMENTUM_STRATEGY == "momentum_growth"
    assert threshold_example().params == dict(buy_threshold=35, sell_threshold=15)


def test_extreme_first_open_then_only_vix_signals():
    from quant.backtest.risk import RiskLimits
    from quant.data.snapshot import DailySnapshot, Sample

    days = pd.bdate_range("2025-03-03", periods=7)
    prices = pd.DataFrame(dict(open=10., high=10.5, low=9.5, close=10., volume=1000000.,
                               vix_date=(days - pd.offsets.BDay()).strftime("%Y%m%d").astype(int),
                               vix_close=[20., 14., 20., 36., 20., 14., 20.]), index=days)
    spec = replace(profile_example(), start="2025-03-01", end="2025-03-11",
                   risk=RiskLimits(max_weight=.4), warmup=0)

    def execute(frame, config=spec):
        sample = Sample(DailySnapshot(None, {CODE: frame}), days, ())
        out = runner.run(config, sample=sample)
        assert out.ok, out.failure
        return out.result

    r = execute(prices)
    assert r.fills.side.tolist() == ["buy", "sell", "buy", "sell"]
    assert r.fills.date.tolist() == list(days[[0, 2, 4, 6]])
    assert r.orders.submitted.tolist() == list(days[[0, 1, 3, 5]])
    assert r.fills.iloc[0].ref_price == 10.
    assert r.fills.iloc[0].shares == 40000
    assert r.metrics["total_return"] == pytest.approx(r.total_return)
    assert r.metrics["max_drawdown"] == pytest.approx(r.nav.min() - 1.)
    changed = prices.copy()
    changed.loc[days[0], ["close", "vix_close"]] = [10.45, 12.]
    other = execute(changed)
    pd.testing.assert_series_equal(r.fills.iloc[0], other.fills.iloc[0])
    assert other.fills.iloc[1].date == days[1]
    suspended = prices.copy()
    suspended.loc[days[0], "volume"] = 0
    assert execute(suspended).fills.date.tolist() == list(days[[1, 2, 4, 6]])
    # 自定义 36/14、均衡型和旧档案都不应继承起始日买入。
    old = spec.to_payload()
    old.pop("entry_on_start")
    for cfg in (runner.RunSpec.from_payload(old), replace(spec, strategy="vix_threshold"),
                replace(spec, strategy="vix_balanced", params={})):
        assert execute(prices, cfg).fills.date.tolist() == list(days[[4, 6]])


def test_extreme_half_position_only_on_state_changes():
    from quant.data.snapshot import DailySnapshot, Sample

    days = pd.bdate_range("2025-03-03", periods=8)
    prices = pd.DataFrame(dict(open=10., high=10.5, low=9.5, close=10., volume=1000000.,
                               vix_date=(days - pd.offsets.BDay()).strftime("%Y%m%d").astype(int),
                               vix_close=[14., 14., 14., 20., 36., 36., 14., 14.]), index=days)
    code = "159659"
    spec = replace(profile_example(code=code, keep_half=True), start="2025-03-03",
                   end="2025-03-12", warmup=0)
    out = runner.run(spec, sample=Sample(DailySnapshot(None, {code: prices}), days, ()))
    assert out.ok, out.failure
    r = out.result
    assert r.fills.date.tolist() == list(days[[0, 1, 5, 7]])
    assert r.fills.side.tolist() == ["buy", "sell", "buy", "sell"]
    assert r.weights[code].iloc[[1, 7]].tolist() == pytest.approx([.5, .5], abs=.002)
    assert r.weights[code].iloc[5] > .99
    assert runner.RunSpec.from_payload(spec.to_payload()) == spec


def test_us_close_is_strictly_earlier_even_across_holidays():
    dates = pd.bdate_range(end="2025-07-03", periods=21).append(pd.DatetimeIndex(["2025-07-07"]))
    prices = pd.Series(np.arange(len(dates), dtype=float) + 10, index=dates)
    days = pd.DatetimeIndex(["2025-07-03", "2025-07-04", "2025-07-07", "2025-07-08"])
    features = align_vix(days, prices)
    validate_vix(features)
    assert features.vix_date.tolist() == [20250702, 20250703, 20250703, 20250707]
    assert features.vix_peak3.tolist() == [29, 30, 30, 31]
    assert features.vix_mean20.tolist() == [19.5, 20.5, 20.5, 21.5]
    prices.iloc[-1] = 100
    pd.testing.assert_frame_equal(align_vix(days, prices).iloc[:-1], features.iloc[:-1])


def test_chinese_holiday_counts_all_unseen_us_sessions():
    dates = pd.bdate_range(end="2025-10-09", periods=35)
    prices = pd.Series(15., index=dates)
    prices.loc["2025-10-07"] = 35
    prices.loc["2025-10-09"] = 99
    features = align_vix(pd.DatetimeIndex(["2025-09-30", "2025-10-09"]), prices)
    assert features.vix_peak3.tolist() == [15, 35]
    assert features.vix_mean20.tolist() == [15., 16.]


def test_rejects_stale_future_and_incomplete_vix():
    dates = pd.bdate_range(end="2025-09-30", periods=30)
    prices = pd.Series(16., index=dates)
    for day in [dates[1], dates[12], dates[0] - pd.Timedelta(days=1), pd.Timestamp("2025-10-06")]:
        with pytest.raises(DataError):
            validate_vix(align_vix(pd.DatetimeIndex([day]), prices))
    features = align_vix(pd.DatetimeIndex(["2025-10-01"]), prices)
    features["vix_date"] = 20251001
    with pytest.raises(DataError):
        validate_vix(features)


def test_csv_quality(tmp_path):
    path = tmp_path / "VIX_History.csv"
    with pytest.raises(DataError):
        load_vix(path)
    good = pd.DataFrame(dict(DATE=pd.bdate_range("2024-01-01", periods=25).strftime("%m/%d/%Y"),
                             CLOSE=18.))
    for frame in (good.iloc[:0], good.iloc[:10], good.assign(CLOSE=0),
                  good.assign(CLOSE=np.nan), pd.concat([good, good]), good.rename(columns={"DATE": "bad"})):
        frame.to_csv(path, index=False)
        with pytest.raises(DataError):
            load_vix(path)


@pytest.mark.parametrize("vix, cap", [(19.99, 1.), (20, .7), (25, .4), (30, .2)])
def test_peak_thresholds(vix, cap):
    assert vix_cap(vix) == cap


def test_risk_limits_weak_market_and_turnover():
    prices = pd.Series(np.linspace(9, 10, 120))
    bar = pd.Series(dict(volume=1, close=10., vix_close=18., vix_peak3=31.,
                         vix_date=20250102, vix_mean20=20.))
    ctx = SimpleNamespace(bar=lambda code: bar, close=lambda code, n: prices,
                          weight=lambda code: 0., is_held=lambda code: False)
    strategy = VixSP500([CODE])
    assert strategy.on_bar(ctx)[0].target_weight == .5
    assert VixSP500([CODE], peak_guard=True).on_bar(ctx)[0].target_weight == .2
    assert VixSP500([CODE], vix_budget_pct=0).on_bar(ctx)[0].target_weight == 1.
    bar.close = prices.iloc[-1] = 8.
    assert strategy.on_bar(ctx)[0].target_weight == .4
    ctx.is_held = lambda code: True
    ctx.weight = lambda code: .43
    assert not strategy.on_bar(ctx)
    ctx.close = lambda code, n: prices.tail(119)
    assert not strategy.on_bar(ctx)


def test_only_next_open_and_single_instrument():
    spec = example()
    for invalid in (replace(spec, codes=("159659",)), replace(spec, fill="same_close"),
                    replace(spec, fill="legacy")):
        assert not runner.run(invalid).ok
    for values in ({"trend_days": 0}, {"weak_cap_pct": 101}, {"vix_budget_pct": -1},
                   {"peak_guard": 1}):
        with pytest.raises(ValueError):
            VixSP500([CODE], **values)


def test_vix_threshold_uses_single_close_and_inclusive_edges():
    strategy = VixThreshold([CODE])
    # 不传 ETF 均线、VIX 均值或盘中值。未成交时仍可按实际持仓判断。
    def signal(close, held, volume=1):
        bar = pd.Series(dict(vix_close=close, vix_date=20240906, volume=volume))
        return strategy.on_bar(SimpleNamespace(bar=lambda _: bar, is_held=lambda _: held))

    assert not signal(34.99, False) and not signal(15, False)
    assert signal(35, False)[0].target_weight == 1.
    assert signal(45, False)[0].target_weight == 1.
    assert not signal(35, True) and not signal(15.01, True)
    assert signal(15, True)[0].target_weight == 0.
    assert signal(14, True)[0].target_weight == 0.
    assert not signal(35, False, 0) and not signal(14, True, 0)
    with pytest.raises(DataError):
        signal(float("nan"), False)


def test_threshold_rejects_invalid_bounds_and_future_quotes():
    spec = threshold_example()
    assert spec.params == {"buy_threshold": 35, "sell_threshold": 15}
    assert not runner.run(replace(spec, fill="same_close")).ok
    for buy, sell in [(15, 15), (15, 35), (35, 0), (True, 15)]:
        with pytest.raises(ValueError):
            VixThreshold([CODE], buy_threshold=buy, sell_threshold=sell)
    assert schema.validate_params(spec.strategy, dict(buy_threshold=15, sell_threshold=15), [CODE])
    frame = pd.DataFrame({"vix_date": [20241007], "vix_close": [35.]},
                         index=pd.to_datetime(["2024-10-08"]))
    validate_vix(frame, close_only=True)
    for invalid in (20241008, 20241009, 20241001):
        with pytest.raises(DataError):
            validate_vix(frame.assign(vix_date=invalid), close_only=True)
