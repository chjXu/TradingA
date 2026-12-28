"""小样本验证不依赖本地个人持仓、基金缓存或网络。"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant.backtest.allocation import choose, walk_allocation
from quant.data.snapshot import DailySnapshot, Sample
from quant.data.vix import align_vix
from quant.exceptions import ConfigError, DataError
from quant.portfolio.cost import CostModel
from quant.strategy.allocation import (MultiAllocation, Policy, allocate, check_weights, guard,
                                       premium_limit, risk_parity)
from quant.ui import allocation_study as study

CODES = study.CODES
W = (.25, .1, .1, .1, .2)
OPTIONS = (Policy(20, 2, 16), Policy(40, 3, 20))


def sample():
    dates = pd.bdate_range("2023-02-01", periods=220)
    vix = align_vix(dates, pd.Series(18., index=dates))
    panel = {}
    for i, c in enumerate(CODES):
        t = np.arange(len(dates))
        close = (2 + i) * np.exp(.001 * t + .014 * np.sin(t / (4+i) + i))
        f = pd.DataFrame(dict(open=close, high=close+.03, low=close-.03, close=close, volume=200000,
                              premium_rank=.4, premium=.01, premium_nav=1., premium_price=1.01,
                              premium_date=dates.strftime("%Y%m%d").astype(int)), index=dates)
        f.premium_date = f.premium_date.shift(3)
        panel[c] = f.join(vix) if not i else f
    return Sample(DailySnapshot(None, panel), dates[110:], ())


def run(s):
    return walk_allocation(s, CODES, W, train=70, test=15, candidates=OPTIONS)


def test_risk_parity_uses_correlations():
    cov = np.array([[.04, .012, 0.], [.012, .03, -.001], [0., -.001, .02]])
    w = risk_parity(cov)
    rc = w * (cov @ w)
    np.testing.assert_allclose(rc / rc.sum(), np.full(3, 1/3), atol=1e-7)
    assert np.all(w > 0) and w.sum() == pytest.approx(1.)


def test_limits_and_upside():
    assert premium_limit(.3, 0., .01, .8) == 0
    assert premium_limit(.3, .2, .01, .95) == .15
    assert premium_limit(.3, .10, .01, .98) == .10
    assert premium_limit(.3, .20, .30, .1) == .15
    assert premium_limit(.3, .20, .20, .1) == .20
    assert premium_limit(.3, 0., -.01, 1.) == .3
    assert premium_limit(.3, 0., .01, .79) == .3
    assert [guard(d, 15) for d in (0, .05, .07, .085, .095)] == [1., .65, .35, .15, 0.]
    assert guard(0., 35) == .30 and guard(.07, 25) == .35
    with pytest.raises(DataError):
        premium_limit(.3, 0., np.nan, .2)


def test_allocation_ceiling_and_cash():
    t = np.arange(70)
    panel = {c: pd.Series(np.exp(.005*t + .001*np.sin(t+i))) for i, c in enumerate(CODES)}
    bars = {c: SimpleNamespace(volume=100, premium=.01, premium_rank=.3) for c in CODES}
    ctx = SimpleNamespace(codes=CODES, bar=bars.get, close=lambda c,n: panel[c].tail(n))
    cash = dict.fromkeys(CODES, 0.)
    for cap in (.3, 1.):
        targets, strong = allocate(ctx, Policy(20, 5, 20), cap, cash)
        assert strong == 5 and 0 < sum(targets.values()) <= cap + 1e-9
        assert 0 < max(targets.values()) <= .40
        assert sum(targets[c] for c in CODES[:3]) <= .65 + 1e-9
    bars[CODES[0]].premium = .31
    limited, _ = allocate(ctx, Policy(20, 5, 20), 1., cash)
    assert limited[CODES[0]] == 0
    assert all(limited[c] == targets[c] for c in CODES[1:])
    for c in CODES:
        panel[c] = 1 / panel[c]
    assert allocate(ctx, Policy(20, 3, 20), 1., cash) == (cash, 0)


def test_train_only_selection_continuous_validation_and_real_costs():
    s = sample()
    a = run(s)
    v = a.validation
    assert list(v.folds.sessions) == [15, 15, 10]
    assert (v.folds.train_end < v.folds.test_start).all()
    assert len(v.trials) == 6
    assert (v.folds.qualified > 0).all()
    assert (1 + v.folds.test_return).prod() == pytest.approx(1 + v.result.total_return)
    assert v.result.nav.index.equals(s.sessions[70:])
    seed = v.result.fills.query("reason == '还原期初组合'")
    assert set(seed.date) == {s.sessions[71]} and len(seed) == 5
    assert v.result.weights.iloc[1].sum() == pytest.approx(sum(W), abs=.01)
    assert v.result.cash.min() >= 0
    study.verify_costs(v.result, CostModel())
    assert v.result.total_costs > 0
    # 改动首窗验证期末的行情，不得改变该窗选参或该日之前的任何净值。
    panel = s.source.get_panel(CODES)
    for c in CODES:
        panel[c].loc[s.sessions[84]:, ["open", "high", "low", "close"]] *= .8
    other = run(replace(s, source=DailySnapshot(s.source, panel))).validation
    pd.testing.assert_frame_equal(v.trials.iloc[:2], other.trials.iloc[:2])
    pd.testing.assert_series_equal(v.result.nav.iloc[:14], other.result.nav.iloc[:14])
    assert other.result.nav.iloc[14] < v.result.nav.iloc[14]
    assert other.result.weights.iloc[15:].sum(axis=1).max() == pytest.approx(0.)


def test_refuse_stale_data_and_unfunded_portfolio():
    s = sample()
    for field in ("vix_date", "premium_date", "premium_rank"):
        panel = s.source.get_panel(CODES)
        panel[CODES[0]].loc[s.sessions[80], field] = np.nan
        with pytest.raises(DataError):
            run(replace(s, source=DailySnapshot(s.source, panel)))
    for weights in ((1.,)*5, (.2,)*4, (.1, .2, .3, -.1, .1), (np.nan,)*5):
        with pytest.raises(ConfigError):
            check_weights(CODES, weights)
    with pytest.raises(ConfigError):
        run(replace(s, sessions=s.sessions[:70]))


def test_no_qualified_parameters_and_tie_break():
    a = dict(eligible=False, train_return=.3, train_drawdown=-.11, turnover=1., vol_pct=16)
    b = dict(a, eligible=True, train_return=.1, train_drawdown=-.04)
    assert choose([a]) is None
    assert choose([a, b, dict(b, train_drawdown=-.06)]) is b
    model = MultiAllocation(CODES, W, {"2025-01-01": None})
    model.on_start(None)
    day = pd.Timestamp("2025-01-01")
    ctx = SimpleNamespace(date=day, prev_date=None, portfolio=SimpleNamespace(equity=100),
                          bar=lambda c: SimpleNamespace(vix_close=18), weight=dict(zip(CODES, W)).get)
    assert len(model.on_bar(ctx)) == 5
    ctx.prev_date, ctx.date = ctx.date, day + pd.Timedelta(days=1)
    orders = model.on_bar(ctx)
    assert len(orders) == 5 and all(o.target_weight == 0 for o in orders)


def test_snapshot_input_order_and_cash(tmp_path):
    import json
    p = tmp_path / "holdings.json"
    p.write_text(json.dumps(dict(zip(reversed(CODES), [20., 10., 10., 10., 25.]))))
    assert study.local_weights(p) == W
    p.write_text('{"other": 1}')
    with pytest.raises(ConfigError):
        study.local_weights(p)


def test_fixed_rebalance_never_ranks_or_retrains(monkeypatch):
    from quant.ui import rebalance
    monkeypatch.setattr(study, "walk_allocation", lambda *a, **kw: pytest.fail("不得滚动选参"))
    tables = rebalance.run(W, sample=sample())
    first = tables["decisions"].iloc[0]
    np.testing.assert_allclose(first[list(CODES)].to_numpy(float), rebalance.BASE)
    assert (tables["weights"].iloc[2:][list(CODES)] > 0).all().all()
    assert tables["decisions"].shape[0] < 20
    assert not tables["summary"].iloc[0]["已暂停"]
