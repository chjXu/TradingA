"""再平衡中心只用合成行情和临时账本。核对优化、成本、整手、风险与隔离。"""
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from quant import assets, forward, paper, rebalance
from quant.analytics import allocation as alloc
from quant.analytics.environment import observe
from quant.data import closing as quotes
from quant.exceptions import ConfigError, DataError
from quant.portfolio.cost import CostModel
from quant.report import rebalance as report
from quant.ui import assets_data, close_day, forward_day, rebalance_data as data, runner
from tests.test_environment import CODES, DAY, WEIGHTS, snapshot
from tests.test_forward import FIRST, fast, market, seal

US = np.array([True, True, True, False, False])
FREE = alloc.Limits(cash=0., single=1., us=1., band=0., market=False, volatility=1.)


def account(snapshot, shares=None, cash=50_000.):
    book = assets.Book(opening=dict(date=str(snapshot.day.date()),
                                    shares=shares if shares is not None else {CODES[0]: 30_025},
                                    cash=cash))
    statement, prices = data.portfolio(snapshot, book, runner.DEFAULT_CACHE_ROOT)
    return statement, prices, observe(snapshot)


def run(args, **kwargs):
    return rebalance.compare(*args, base=WEIGHTS, **kwargs)


def test_budget_matches_contributions_and_scale():
    rng = np.random.default_rng(87)
    for _ in range(15):
        x = rng.standard_normal((5, 5))
        cov = x @ x.T + np.eye(5)
        b = rng.uniform(.01, 50, 5)
        w = alloc.budget_weights(cov, b)
        assert w.sum() == pytest.approx(1.) and w.min() > 0
        np.testing.assert_allclose(alloc.contributions(w, cov), b/b.sum(), atol=1e-8)
        np.testing.assert_allclose(alloc.budget_weights(cov*4, b*2), w)
    with pytest.raises(ConfigError):
        alloc.budget_weights(np.eye(5), [0, 1, 1, 1, 1])


def test_minimum_variance_matches_known_solutions():
    cov = np.diag([.02, .03, .04, .05, .06])
    raw = 1/np.diag(cov)
    w = alloc.minimum_variance(cov, .90, 1., US, 1.)
    np.testing.assert_allclose(w, .9*raw/raw.sum())
    capped = alloc.minimum_variance(np.eye(5), .85, .35, US, .25)
    np.testing.assert_allclose(capped, [.25/3]*3 + [.30, .30])
    binding = alloc.minimum_variance(cov, .8, .30, US, .20)
    assert binding[US].sum() == pytest.approx(.2)
    np.testing.assert_allclose(binding[~US], [.30, .30])
    assert not alloc.minimum_variance(cov, 0., .30, US, 0.).any()


def test_minimum_variance_against_random_feasible_portfolios():
    rng = np.random.default_rng(3)
    for _ in range(5):
        x = rng.normal(size=(5, 5))
        cov = x @ x.T + np.eye(5)*.1
        w = alloc.minimum_variance(cov, .85, .35, US, .42)
        mix = rng.dirichlet(np.ones(5), size=4000)*.85
        mix = mix[(mix.max(axis=1) <= .35) & (mix[:, US].sum(axis=1) <= .42)]
        assert len(mix) and w.sum() == pytest.approx(.85)
        assert w @ cov @ w <= np.min(((mix @ cov)*mix).sum(axis=1)) + 1e-10


@pytest.mark.parametrize("lim", [
    alloc.Limits(), replace(FREE, cash=.95, band=.50), replace(FREE, us=0, single=.25),
    replace(FREE, volatility=.001), FREE])
def test_trade_paths_and_account_reconciliation(snapshot, lim):
    args = account(snapshot)
    before = args[0].holdings.copy()
    result = run(args, limits=lim, custom=dict.fromkeys(CODES, .18))
    pd.testing.assert_frame_equal(before, args[0].holdings)
    assert len(result["plans"]) == 6 and not result["plans"][0]["orders"]
    assert not result["plans"][0]["cost"]
    for p in result["plans"][1:]:
        assert not p["issues"]
        assert p["exposure"] <= result["ceiling"] + 1e-9
        assert p["largest"] <= lim.single+1e-9 and p["us"] <= lim.us+1e-9
        assert p["volatility"] <= lim.volatility+1e-9
        assert p["cash"] >= p["equity"]*lim.cash - 1e-6
        balance = result["cash"]
        buying = False
        charges = 0.
        holdings = {i["code"]: i["initial"] for i in p["positions"]}
        for o in p["orders"]:
            buy = o["side"] == "buy"
            assert buy or not buying
            buying |= buy
            assert o["shares"] % 100 == 0 or (not buy and o["shares"] == holdings[o["code"]])
            assert o["commission"] >= 5 and o["stamp"] == 0
            assert o["fill"] == pytest.approx(o["close"]*(1.0002 if buy else .9998))
            charges += o["commission"]+o["transfer"]+o["slippage"]
            balance += (-1 if buy else 1)*o["gross"] - o["fees"]
            assert balance >= -1e-8 and balance == pytest.approx(o["balance"])
            holdings[o["code"]] += o["shares"] if buy else -o["shares"]
        assert holdings == {i["code"]: i["final"] for i in p["positions"]}
        assert balance == pytest.approx(p["cash"]) and charges == pytest.approx(p["cost"])
        assert p["equity"] == pytest.approx(result["equity"] - charges)
        assert sum(i["value"] for i in p["positions"]) + balance == pytest.approx(p["equity"])
        if p["exposure"] > 0:
            assert sum(i["contribution"] for i in p["positions"]) == pytest.approx(1.)
            assert p["invested_vol"] * p["exposure"] == pytest.approx(p["volatility"])
        else:
            assert p["invested_vol"] is None


def test_odd_lots_all_cash_and_no_double_counting(snapshot):
    args = account(snapshot)
    zero = dict.fromkeys(CODES, 0.)
    result = run(args, limits=FREE, custom=zero)
    plan = result["plans"][-1]
    assert plan["orders"][0]["shares"] == 30_025 and plan["cash"] == pytest.approx(plan["equity"])
    assert all(p["contribution"] is None for p in plan["positions"])
    s = rebalance.stress(plan, dict.fromkeys(CODES, -.25))
    assert s["impact"] == 0 and s["net"] == -plan["cost"]
    assert s["equity"] == pytest.approx(result["equity"]-plan["cost"])
    with pytest.raises(ConfigError):
        rebalance.stress(plan, {})


def test_costs_reduce_buy_quantity_and_protect_cash(snapshot):
    price = snapshot.panel[CODES[0]].close.iloc[-1]
    args = account(snapshot, {}, cash=float(price*1000))
    desired = dict.fromkeys(CODES, 0.)
    desired[CODES[0]] = 1.
    p = run(args, limits=FREE, custom=desired)["plans"][-1]
    assert p["orders"][0]["shares"] == 900 and p["cash"] >= 0
    p = run(args, limits=FREE, custom=desired, cost=CostModel(
        commission_rate=0, transfer_fee_rate=0, slippage_bps=0))["plans"][-1]
    assert p["orders"][0]["shares"] == 1000 and p["cost"] == 0
    assert not run(account(snapshot, {}, 10.))["plans"][1]["orders"]


def test_premium_and_drawdown_cannot_become_new_buys(snapshot):
    args = account(snapshot, {}, 100_000.)
    a, _, env = args
    env.funds.loc[(DAY, CODES[0]), ["premium", "premium_rank", "tier"]] = [.3, .98, 2]
    result = run(args)
    for p in result["plans"][1:]:
        assert p["positions"][0]["target"] == 0
        assert all(t["code"] != CODES[0] for t in p["orders"])
    assert run(args, limits=FREE)["plans"][1]["positions"][0]["final"] > 0
    a.daily.loc[DAY, "drawdown"] = -.12
    result = run(args)
    assert result["ceiling"] == 0 and not any(p["orders"] for p in result["plans"])


def test_bad_quotes_limits_and_custom_weights(snapshot):
    a, prices, env = account(snapshot)
    with pytest.raises(DataError, match="不连续"):
        run((a, prices.drop(prices.index[-4]), env))
    with pytest.raises(DataError, match="日期"):
        run((a, prices.iloc[:-1], env))
    with pytest.raises(ConfigError):
        run((a, prices, env), custom=dict.fromkeys(CODES, .5))
    with pytest.raises(ConfigError):
        alloc.Limits(single=-.5)
    prices[CODES[1]] = prices[CODES[1]].iloc[-1]
    with pytest.raises(DataError, match="零波动"):
        run((a, prices, env))


def test_zero_volume_is_not_a_zero_return(snapshot):
    source = data.sources()[data.LOCAL]
    statement, prices = data.portfolio(snapshot, None, runner.DEFAULT_CACHE_ROOT)
    env = observe(snapshot)
    bars = snapshot.panel[CODES[0]]
    bars.loc[bars.index[-105], "volume"] = 0
    with pytest.raises(DataError, match="有效成交"):
        data.calculate(source, snapshot, env, None, statement, prices, limits=alloc.Limits(window=120))
    doc = data.calculate(source, snapshot, env, None, statement, prices)
    assert doc["limits"]["window"] == 60
    assert doc["ceiling"] == min(doc["caps"].values())


def test_band_respects_cash_and_explicit_liquidation(snapshot):
    args = account(snapshot, {CODES[0]: 125}, 100000.)
    target = dict.fromkeys(CODES, 0.)
    wide = replace(FREE, band=.5)
    assert run(args, limits=wide, custom=target)["plans"][-1]["orders"][0]["shares"] == 125
    target[CODES[0]] = .10
    assert not run(args, limits=wide, custom=target)["plans"][-1]["orders"]
    plan = run(args, limits=replace(wide, cash=1.), custom=target)["plans"][-1]
    assert plan["exposure"] == 0


def test_isolated_forward_prices_validate_ledger(market, fast, monkeypatch):
    monkeypatch.setattr(quotes, "closing_session", lambda: FIRST)
    sealed = seal(market(), FIRST)
    selected = data.sources()[data.SEALED]
    snapshot, env = data.load_market(selected)
    statement, prices = data.portfolio(snapshot, None, runner.DEFAULT_CACHE_ROOT)
    doc = data.calculate(selected, snapshot, env, None, statement, prices)
    assert doc["snapshot"] == sealed["snapshot"] and doc["source"] == assets_data.DEMO
    assert not assets_data.database().exists() and not close_day.ledger().exists()
    assert len(forward.history(forward_day.ledger())) == 1


def test_export_csv_json_and_ledger_revision(snapshot):
    selected = data.sources()[data.LOCAL]
    a, prices, env = account(snapshot)
    db = assets_data.database()
    event = dict(kind="opening", date=str(DAY.date()), cash=50000., shares={CODES[0]:30025})
    assets.append(db, 0, event, prices)
    original = assets.load(db)
    result = data.calculate(selected, snapshot, env, original, a, prices)
    result["funds"][0]["name"] = "<script>123</script>"
    page, content = report.export(result, alloc.BUDGET, dict.fromkeys(CODES, -.1))
    assert b"<script>" not in page and b"&lt;script&gt;" in page
    with ZipFile(BytesIO(content)) as z:
        assert z.testzip() is None and z.read("再平衡试算.html") == page
        assert json.loads(z.read("计算明细.json"))["plans"] == result["plans"]
        assert len(pd.read_csv(BytesIO(z.read("持仓.csv")))) == 25
        assert "收益相关性.csv" in z.namelist() and "模拟调仓.csv" in z.namelist()
    assert assets.load(db) == original
    assets.append(db, original.revision, dict(kind="undo"), prices)
    with pytest.raises(DataError, match="已更新"):
        data.calculate(selected, snapshot, env, original, a, prices)


def test_rebalance_page_and_inputs(snapshot, monkeypatch, tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from quant.ui import keys, workspace_data
    monkeypatch.setattr(workspace_data, "DEFAULT_CACHE_ROOT", runner.DEFAULT_CACHE_ROOT)
    monkeypatch.setattr(paper, "DEFAULT_ACCOUNT_PATH", tmp_path/"paper.json")
    monkeypatch.setattr(quotes, "closing_session", lambda: DAY)
    monkeypatch.setattr(quotes, "refresh", lambda *a: pytest.fail("不得联网"))
    app = AppTest.from_file(str(Path(__file__).parents[1]/"quant/ui/app.py"), default_timeout=60).run()
    app.button(key=keys.nav_key("再平衡")).click().run()
    assert not app.exception and not app.warning and len(app.get("download_button")) == 2
    assert app.segmented_control(key="balance_source").value == assets_data.DEMO
    app.segmented_control(key="balance_view").set_value("调仓清单").run()
    app.checkbox(key="balance_custom").check().run()
    app.selectbox(key="balance_plan").select(alloc.CUSTOM).run()
    app.number_input(key="balance_target_"+CODES[0]).set_value(50.).run()
    assert app.warning and not app.get("download_button")
    app.number_input(key="balance_target_"+CODES[0]).set_value(30.).run()
    app.segmented_control(key="balance_view").set_value("风险与压力").run()
    app.slider(key="balance_shock_三只美股 ETF").set_value(-25).run()
    assert not app.exception and not app.warning and app.get("plotly_chart")
    app.segmented_control(key="balance_source").set_value(assets_data.PERSONAL).run()
    assert app.button(key="balance_register") and not assets_data.database().exists()
    assert not forward_day.ledger().exists() and not paper.DEFAULT_ACCOUNT_PATH.exists()
