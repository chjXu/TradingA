"""动态溢价条件、数据时点、训练与样本外对照。无需联网。"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant.backtest.validation import WalkForward
from quant.data.premium import premium_features, validate_premium, with_premium
from quant.data.premium_cache import parse_nav
from quant.data.snapshot import DailySnapshot, Sample
from quant.exceptions import DataError
from quant.strategy.momentum import ManagedMomentum
from quant.ui import archive, runner, schema
from quant.ui.premium_study import example


def history(size=300):
    return pd.DataFrame({"raw_close": np.linspace(1., 1.2, size), "nav": 1.},
                        index=pd.bdate_range("2023-01-02", periods=size))


def test_nav_timestamp_and_identity():
    text = 'var fS_code = "159545";var Data_netWorthTrend = [{"x":1711468800000,"y":1.1234}];'
    nav = parse_nav(text, "159545")
    assert nav.at[pd.Timestamp("2024-03-27")] == 1.1234
    with pytest.raises(ValueError):
        parse_nav(text, "159687")


def test_rank_uses_previous_252_pairs_and_at_least_three_days_delay():
    h = history()
    f = premium_features(h)
    assert f.premium_rank.iloc[:255].isna().all()
    assert f.premium_rank.iloc[255] == 1
    assert f.premium.iloc[255] == pytest.approx(h.raw_close.iloc[252] - 1)
    assert f.premium_date.iloc[255] == int(h.index[252].strftime("%Y%m%d"))
    h.loc[h.index[270]:, "nav"] = 2.
    changed = premium_features(h)
    pd.testing.assert_frame_equal(f.iloc[:273], changed.iloc[:273])
    assert changed.premium_rank.iloc[273] == 0
    assert premium_features(h, lag=5).premium_rank.iloc[274] == 1.
    assert premium_features(h.assign(raw_close=1., nav=1.)).premium_rank.iloc[-1] == .5
    with pytest.raises(ValueError):
        premium_features(h, lag=1)


@pytest.mark.parametrize("bad", [0, -1., np.nan, np.inf])
def test_reject_bad_pairs_and_duplicate_or_unsorted_dates(bad):
    h = history()
    with pytest.raises(DataError):
        premium_features(h.assign(nav=bad))
    with pytest.raises(DataError):
        premium_features(pd.concat([h, h.tail(1)]))
    with pytest.raises(DataError):
        premium_features(h.iloc[::-1])


@pytest.mark.parametrize("premium,rank,held,expected", [
    (.03, .799, 0., .6), (.03, .80, 0., 0.), (.03, .80, .45, .45),
    (.03, .93, .7, .6), (.03, .95, .7, .3), (.03, .95, .3, .3),
    (.03, .95, .1, .1), (.03, 1., 0., 0.), (-.03, 1., 0., .6), (0., .99, 0., .6),
])
def test_premium_limits_do_not_increase_risk_or_repeatedly_halve(premium, rank, held, expected):
    ctx = SimpleNamespace(bar=lambda _: dict(premium=premium, premium_rank=rank),
                          is_held=lambda _: held > 0, weight=lambda _: held)
    assert ManagedMomentum._premium_limit(ctx, "159655", .6)[0] == expected


def test_missing_history_dates_and_unadjusted_price(tmp_path):
    h = history()
    panel = {"159655": h.assign(close=5.)[["close"]]}
    sample = Sample(DailySnapshot(None, panel), h.index, ())
    with pytest.raises(DataError, match="缺少"):
        with_premium(sample, tuple(panel), None, tmp_path)
    h.to_csv(tmp_path / "159655.csv", index_label="date")
    sample = with_premium(sample, tuple(panel), None, tmp_path)
    bars = sample.source.get_bars("159655")
    assert bars.premium_price.iloc[-1] == pytest.approx(h.raw_close.iloc[-4])
    assert bars.close.iloc[-1] == 5.
    with pytest.raises(DataError, match="252"):
        validate_premium(sample, tuple(panel), h.index[254])
    validate_premium(sample, tuple(panel), h.index[255])
    for invalid in (bars.assign(premium_rank=2.), bars.assign(premium_date=20290101),
                    bars.assign(premium_nav=0.), bars.assign(premium_price=4.)):
        with pytest.raises(DataError):
            validate_premium(replace(sample, source=DailySnapshot(None, {"159655": invalid})),
                             tuple(panel), h.index[255])


def paired_sample():
    h = history(480)
    close = np.cumprod(1 + .002 + np.sin(np.arange(len(h)) / 2) * .008)
    bars = pd.DataFrame(dict(open=close, high=close, low=close, close=close, volume=1e6),
                        index=h.index).join(premium_features(h))
    dates = h.index[-150:]
    sample = Sample(DailySnapshot(None, {"159655": bars}), dates, ())
    spec, _ = example()
    spec = replace(spec, codes=("159655",), benchmark=None, start=str(dates[0].date()),
                   end=str(dates[-1].date()), warmup=60)
    return sample, spec, WalkForward((21, 41), 90, 30)


def test_same_training_and_paired_control_when_high_premium_prevents_entry(tmp_path):
    sample, spec, plan = paired_sample()
    plain = replace(spec, params={k: v for k, v in spec.params.items() if k != "premium_filter"})
    enhanced = runner.run(spec, plan=plan, sample=sample)
    base = runner.run(plain, plan=plan, sample=sample)
    assert base.ok and enhanced.ok
    assert base.result.n_fills > 0 and enhanced.result.n_fills == 0
    assert (enhanced.result.nav == 1.).all()
    pd.testing.assert_frame_equal(base.validation.trials, enhanced.validation.trials)
    pd.testing.assert_series_equal(base.result.nav, enhanced.validation.control.nav)
    assert (enhanced.validation.folds.train_end < enhanced.validation.folds.test_start).all()
    archive.save(*archive.bundle(enhanced), root=tmp_path)
    record, = archive.history(tmp_path)[0]
    assert not archive.can_reuse(record, plain)
    assert archive.can_reuse(record, spec)
    replay = archive.replay(record)
    assert replay.ok
    pd.testing.assert_series_equal(enhanced.result.nav, replay.result.nav)
    pd.testing.assert_series_equal(base.result.nav, replay.validation.control.nav)


def test_opt_in_only_and_no_same_close_execution():
    _, spec, _ = paired_sample()
    assert "premium_filter" not in schema.default_params(spec.strategy, spec.codes)
    assert schema.params_from_ui(spec.strategy, {"premium_filter": True}, spec.codes)["premium_filter"]
    assert not runner.run(replace(spec, fill="legacy")).ok
    with pytest.raises(ValueError):
        ManagedMomentum(spec.codes, premium_filter=1)
