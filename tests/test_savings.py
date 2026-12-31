"""定投核算和财富目标测试。使用合成行情、临时目录与可独立复算的现金流。"""
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from quant import paper, savings
from quant.analytics import wealth
from quant.data import closing as quotes
from quant.exceptions import ConfigError, DataError
from quant.ui import assets_data, forward_day, presets, runner, savings_day, valuation_day
from tests.test_environment import CAL, CODES, DAY, snapshot


@pytest.fixture
def market(snapshot):
    return valuation_day.latest()


def test_zero_returns_and_month_end_cashflows():
    plan = wealth.Plan(initial=24000., monthly=1000., goal=60000., years=3, annual=0., inflation=0.)
    base = wealth.project(plan)["scenarios"][0]
    assert base["total"] == base["real"] == base["deposits"] == 60000.
    assert base["first"] == 36 and base["payment"] == 1000. and base["achieved"]
    growing = replace(plan, step=.1, inflation=.02, annual=.05)
    report_data = wealth.project(growing)
    path = report_data["paths"]["基准假设"]
    assert path[0]["total"] == pytest.approx(24000*1.05**(1/12)+1000)
    assert path[12]["payment"] == pytest.approx(1100.)
    assert path[24]["payment"] == pytest.approx(1210.)
    assert path[-1]["deposits"] == pytest.approx(24000+12000*(1+1.1+1.21))
    assert path[-1]["real"] == pytest.approx(path[-1]["total"]/1.02**3)


@pytest.mark.parametrize("rate", [-.1, 0., .05])
def test_reverse_payment_reaches_real_goal_in_each_scenario(rate):
    plan = wealth.Plan(annual=rate, years=8, initial=30000., step=.06, inflation=.025)
    for i, r in enumerate(wealth.project(plan)["scenarios"]):
        new = wealth.project(replace(plan, monthly=r["payment"]))["scenarios"][i]
        assert new["real"] == pytest.approx(plan.goal, abs=1e-6)
        assert new["deposits"] >= plan.initial
        assert new["total"] == pytest.approx(new["deposits"]+new["gain"])
    early, late = wealth.project(plan)["scenarios"][4:6]
    assert early["total"] > late["total"]


def test_zero_monthly_single_year_pause_and_invalid_plans():
    plan = wealth.Plan(initial=1e6, monthly=0., years=1, annual=0., inflation=0.)
    result = wealth.project(plan)
    assert result["scenarios"][0]["first"] == 0
    assert result["scenarios"][0]["payment"] == 0.
    assert result["scenarios"][-1]["payment"] == 0.
    assert wealth.project(replace(plan, initial=0.))["scenarios"][-1]["payment"] is None
    assert wealth.project(replace(plan, annual=-.1))["scenarios"][0]["achieved"] is False
    for field, value in (("years", 0), ("years", 1.5), ("monthly", -1), ("annual", np.nan),
                         ("initial", np.inf), ("inflation", -1.), ("goal", 0.), ("shock", 1.)):
        with pytest.raises(ConfigError):
            replace(plan, **{field: value})


def test_money_rate_actual_dates_and_short_windows():
    end = pd.Timestamp("2026-12-30")
    flows = [(end-pd.Timedelta(days=d), cash) for d, cash in [(500, 2000.), (61, 1200.), (0, 1000.)]]
    for r in (-.4, 0., .15):
        final = sum(v*(1+r)**((end-day).days/365) for day, v in flows)
        assert wealth.money_rate(flows, end, final) == pytest.approx(r)
    assert wealth.money_rate(flows[1:], end, 2400.) is None
    assert wealth.money_rate(flows, end, 500.) is None


def test_monthly_calendar_signals_and_equal_contributions(market):
    sample = savings.compare(market, presets.ASSET_DEFAULT_WEIGHTS, day=10)
    assert len(sample.records) == sample.settings["periods"]*len(CODES)*3
    assert any(row["scheduled"] != row["date"] for row in sample.records)
    for row in sample.records:
        scheduled = pd.Timestamp(row["scheduled"])
        day = pd.Timestamp(row["date"])
        signal = pd.Timestamp(row["signal"])
        assert day == CAL.next_session(scheduled-pd.Timedelta(days=1))
        assert signal == CAL.prev_session(day)
        assert pd.Timestamp(row["observed"]) == CAL.prev_session(signal, 3)
        assert row["quantity"] % 100 == 0
        assert row["loose"] >= 0 and row["pending"] >= 0
        if row["quantity"]:
            assert row["paid"] == pytest.approx(row["quantity"]*row["fill"]+row["fees"])
    for totals in sample.summary:
        name = totals["method"]
        records = pd.DataFrame([r for r in sample.records if r["method"] == name])
        daily = sample.daily[name]
        flow = daily.deposits.diff().fillna(daily.deposits)
        assert (flow[flow > 0] == 3000.).all()
        assert totals["deposits"] == 3000.*sample.settings["periods"]
        assert totals["final"] == pytest.approx(totals["cash"]+daily.invested.iloc[-1])
        assert records.paid.sum()+totals["cash"] == pytest.approx(totals["deposits"])
        assert records.fees.sum()+records.slip.sum() == pytest.approx(totals["cost"])
        assert (daily.cash >= 0).all()


def test_reserves_released_only_from_prior_signals(market):
    code = CODES[0]
    weights = {code: 1.}
    f = market.funds[code].frame
    f["tier"], f["premium_rank"], f["premium"] = 0., .45, .01
    original = savings.compare(market, weights)
    dates = [r for r in original.records if r["method"] == savings.FIXED]
    assert len(dates) >= 4
    for record, (tier, rank, premium) in zip(dates, [(2., .98, .3), (1., .9, .12),
                                                      (0., .15, -.04), (np.nan, np.nan, np.nan)]):
        f.loc[record["signal"], ["tier", "premium_rank", "premium"]] = [tier, rank, premium]
    changed = savings.compare(market, weights)
    fixed, wait, value = [[r for r in changed.records if r["method"] == name] for name in savings.METHODS]
    assert [r["quantity"] for r in fixed] == [r["quantity"] for r in dates]
    assert [r["release"] for r in wait[:4]] == [0., 0., 9000., 0.]
    assert [r["release"] for r in value[:4]] == [0., 1500., 4500., 0.]
    assert [r["pending"] for r in value[:4]] == [3000., 4500., 3000., 6000.]
    assert value[3]["quantity"] == 0 and value[3]["tier"] is None
    f.at[dates[0]["date"], "tier"] = 0.
    assert savings.compare(market, weights).records == changed.records


def test_lots_and_no_false_profit_from_inflows(market):
    code = CODES[0]
    f = market.funds[code].frame
    f["close"], f["open"] = 10., 10.
    study = savings.compare(market, {code: 1.}, monthly=400., slip=0.)
    fixed = [r for r in study.records if r["method"] == savings.FIXED]
    assert fixed[0]["quantity"] == 0 and fixed[0]["loose"] == 400.
    assert fixed[1]["quantity"] == 0 and fixed[1]["loose"] == 800.
    assert fixed[2]["quantity"] == 100 and fixed[2]["fees"] == pytest.approx(5.01)
    for r in study.summary:
        assert r["profit"] == pytest.approx(-r["cost"])
        assert r["twr"] <= 0 and r["drawdown"] <= 0
    tiny = savings.compare(market, {code: 1.}, monthly=1., months=6)
    assert all(r["twr"] == r["profit"] == r["drawdown"] == 0 and r["fills"] == 0 for r in tiny.summary)


def test_suspension_carries_funds_and_invalid_dates_stop(market):
    code = CODES[0]
    f = market.funds[code].frame
    first = savings.compare(market, {code: 1.}).records[0]["date"]
    f.at[first, "volume"] = 0.
    rows = savings.compare(market, {code: 1.}).records
    assert rows[0]["loose"] == 3000. and rows[1]["paid"] > 3000.
    f.at[first, "close"] = np.nan
    with pytest.raises(DataError, match="收盘价"):
        savings.compare(market, {code: 1.})
    f.drop(index=pd.Timestamp(first), inplace=True)
    with pytest.raises(DataError, match="交易日"):
        savings.compare(market, {code: 1.})
    for weights in ({code: .9}, {}, {"unknown": 1.}):
        with pytest.raises(ConfigError):
            savings.compare(market, weights)


def test_offline_artifacts_and_account_isolation(snapshot, monkeypatch):
    before = assets_data.database()
    monkeypatch.setattr(quotes, "refresh", lambda *a: pytest.fail("只读回放不得联网"))
    plan = wealth.Plan()
    for page, title in [(savings_day.history(), "ETF定投对照"), (savings_day.goal(plan), "长期财富规划")]:
        with ZipFile(page.with_suffix(".zip")) as z:
            assert not z.testzip() and z.read(title+".html") == page.read_bytes()
            data = json.loads(z.read("计算摘要.json"))
            if "settings" in data:
                records = pd.read_csv(BytesIO(z.read("逐笔分配与成交.csv")))
                assert len(records) == data["settings"]["periods"]*len(CODES)*3
                for r in data["summary"]:
                    group = records.loc[records.method == r["method"]]
                    assert group.payment.sum()-group.paid.sum() == pytest.approx(r["cash"])
            else:
                months = pd.read_csv(BytesIO(z.read("逐月推演.csv")))
                assert len(months) == plan.years*12*7
                assert "<svg" in page.read_text(encoding="utf8")
    assert not before.exists() and not forward_day.ledger().exists()


def test_savings_ui_budget_link_and_plan_with_no_quotes(snapshot, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from quant.ui import dashboard, keys, workspace_data

    clock = quotes.closing_session
    monkeypatch.setattr(quotes, "closing_session", lambda now=None: DAY if now is None else clock(now))
    monkeypatch.setattr(paper, "DEFAULT_ACCOUNT_PATH", tmp_path/"paper.json")
    for module in (dashboard, workspace_data):
        monkeypatch.setattr(module, "DEFAULT_CACHE_ROOT", runner.DEFAULT_CACHE_ROOT)
    app = AppTest.from_file(str(Path(__file__).parents[1]/"quant/ui/app.py"), default_timeout=90).run()
    app.button(key=keys.nav_key("定投")).click().run()
    assert not app.exception and not app.warning and len(app.get("plotly_chart")) == 2
    app.segmented_control(key="savings_view").set_value("逐月明细").run()
    assert len(app.dataframe[0].value) == 5
    app.selectbox(key="savings_fund").select(CODES[0]).run()
    assert len(app.dataframe[0].value) == 1
    app.segmented_control(key="savings_view").set_value("财富目标").run()
    app.button(key="savings_apply").click().run()
    assert app.segmented_control(key="savings_view").value == "定投对照"
    assert app.number_input(key="savings_monthly").value == 5082.12
    assert app.selectbox(key="savings_fund").value == CODES[0]
    app.segmented_control(key="savings_view").set_value("压力情景").run()
    assert len(app.dataframe[0].value) == 7 and not app.warning
    monkeypatch.setattr(runner, "DEFAULT_CACHE_ROOT", tmp_path/"empty"/"bars")
    app.segmented_control(key="savings_view").set_value("财富目标").run()
    assert not app.exception and not app.warning and len(app.get("download_button")) == 2
    app.checkbox(key="savings_personal").check().run()
    assert not app.get("download_button") and not app.exception
    assert not assets_data.database().exists() and not paper.DEFAULT_ACCOUNT_PATH.exists()
