"""用临时行情、合成持仓和独立逐笔加总核对压力回放。"""
from copy import deepcopy
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from quant import assets, paper, rebalance
from quant.analytics import allocation as alloc, macro, stress
from quant.analytics.environment import observe
from quant.data import closing as quotes, macro as feeds
from quant.exceptions import ConfigError, DataError
from quant.report import stress as report
from quant.ui import assets_data, forward_day, rebalance_data as data, runner, stress_day
from tests.test_environment import CODES, DAY, CAL, snapshot
from tests.test_macro import sample, save


@pytest.fixture
def basket(snapshot):
    selected = data.sources()[data.LOCAL]
    statement, prices = data.portfolio(snapshot, None, runner.DEFAULT_CACHE_ROOT)
    doc = data.calculate(selected, snapshot, observe(snapshot), None, statement, prices)
    return doc, snapshot


@pytest.mark.parametrize("n", stress.HORIZONS)
def test_same_path_by_fund_with_single_execution_cost(basket, n):
    doc, snapshot = basket
    run = stress.scan(doc, snapshot, horizon=n)
    assert len(run.windows) == len(run.prices)-n and run.skipped == 0
    assert run.windows.end.iloc[-1] == DAY and list(run.filters) == [stress.ALL]
    result, paths = stress.detail(run, alloc.BUDGET)
    assert len(paths) == n+1
    assert paths.index[0] == run.profits[alloc.HOLD].idxmin()
    assert result["held"] == pytest.approx(run.profits[alloc.HOLD].min())
    for plan in doc["plans"]:
        name = plan["name"]
        assert paths[name].iloc[0] == pytest.approx(-plan["cost"])
        for day, value in paths[name].items():
            shock = {c: f.at[day, "close"]/f.at[paths.index[0], "close"]-1
                     for c, f in snapshot.panel.items()}
            expected = rebalance.stress(plan, shock)
            assert expected["net"] == pytest.approx(value)
            assert expected["equity"] == pytest.approx(doc["equity"]+value)
    assert sum(r["active"] for r in result["funds"])-result["cost"] == pytest.approx(result["active"])
    assert result["delta"] == pytest.approx(result["size"]+result["mix"]-result["cost"])
    assert result["delta"] == pytest.approx(result["active"]-result["held"])
    assert paths.index[-1] == pd.Timestamp(result["end"])


def test_attribution_when_starting_or_ending_in_cash(snapshot):
    selected = data.sources()[data.LOCAL]
    for shares in ({}, {CODES[0]: 30123}):
        book = assets.Book(opening=dict(date=str(DAY.date()), shares=shares, cash=50000.))
        statement, prices = data.portfolio(snapshot, book, runner.DEFAULT_CACHE_ROOT)
        doc = data.calculate(selected, snapshot, observe(snapshot), None, statement, prices,
                             custom=dict.fromkeys(CODES, 0.))
        run = stress.scan(doc, snapshot)
        result, _ = stress.detail(run, alloc.CUSTOM if shares else alloc.BUDGET)
        assert result["mix"] == pytest.approx(0., abs=1e-7)
        if shares:
            assert result["active"] == pytest.approx(-result["cost"])
            assert result["size"] == pytest.approx(-result["held"])
        else:
            assert result["held"] == 0. and result["size"] == pytest.approx(result["active"]+result["cost"])


@pytest.mark.parametrize("defect", ["zero", "absent", "nan", "infinite"])
def test_halt_or_gap_invalidates_entire_path(basket, defect):
    doc, snapshot = basket
    frame = snapshot.panel[CODES[0]]
    missing = frame.index[50]
    if defect == "absent":
        snapshot.panel[CODES[0]] = frame.drop(missing)
    elif defect == "zero":
        frame.at[missing, "volume"] = 0
    else:
        frame.at[missing, "close"] = np.nan if defect == "nan" else np.inf
    run = stress.scan(doc, snapshot, horizon=5)
    assert run.skipped == 6
    assert not ((run.windows.index <= missing) & (run.windows.end >= missing)).any()
    assert np.isfinite(run.profits.to_numpy()).all()


def test_start_signal_is_not_selected_using_mid_window_or_final_day(basket):
    doc, snapshot = basket
    context = sample()
    days = snapshot.panel[CODES[0]].index
    day = days[-14]
    context.series["vix"].loc[day:] = 33.
    run = stress.scan(doc, snapshot, context)
    assert not run.filters.at[day, "波动升高"]
    assert run.filters.at[days[-13], "波动升高"]
    assert not run.windows.at[day, "triggers"]
    assert run.timeline.at[days[-13], "triggers"] == "波动升高"
    result, paths = stress.detail(run, alloc.EQUAL, condition="波动升高")
    assert result["samples"] == 8 and result["tail"] == 0
    groups = {g["label"]: g for g in result["groups"]}
    assert groups["波动升高"]["samples"] == 8
    assert groups["高压"]["base_worst"] is None
    assert groups[stress.ALL]["samples"] == len(run.windows)
    assert sum(groups[k]["samples"] for k in stress.STATES) + groups[macro.UNAVAILABLE]["samples"] == len(run.windows)
    assert paths.index[0] > day and paths.index[-1] <= DAY
    assert all(p["tail"] is None for p in result["plans"])
    with pytest.raises(DataError, match="样本"):
        stress.detail(run, alloc.BASE, condition="波动升高", start=day)
    with pytest.raises(DataError, match="完整样本"):
        stress.detail(run, alloc.BASE, condition="高压")
    del context.series["oil"]
    partial = stress.scan(doc, snapshot, context)
    assert partial.windows.state.eq(macro.UNAVAILABLE).all()
    assert not partial.filters["常态"].any() and partial.filters["波动升高"].sum() == 8
    d, _ = stress.detail(partial, alloc.BASE, limit=.001)
    counts = {r["label"]: r["active_count"] for r in d["groups"]}
    assert counts[stress.ALL] == counts[macro.UNAVAILABLE] == d["plans"][1]["breaches"]


def test_budget_boundary_tail_and_nonoverlapping_examples(basket):
    doc, snapshot = basket
    for f in snapshot.panel.values():
        f.loc[f.index[12], "close"] *= .75
    run = stress.scan(doc, snapshot, horizon=5)
    loss = -run.profits[alloc.HOLD].min()
    d, _ = stress.detail(run, alloc.BUDGET, limit=loss/doc["equity"])
    assert d["tail"] == int(np.ceil(.05*d["samples"]))
    current = next(p for p in d["plans"] if p["name"] == alloc.HOLD)
    assert current["breaches"] == 1
    expected = sorted(run.profits[alloc.HOLD])[:d["tail"]]
    assert current["tail"] == pytest.approx(sum(expected)/len(expected))
    picked = stress.distinct(run, stress.ordered(run))
    assert len(picked) == 5 and picked[0] == pd.Timestamp(d["start"])
    assert all(run.windows.at[a, "end"] <= b for a, b in zip(sorted(picked), sorted(picked)[1:]))


def test_mismatched_inputs_and_suppressed_plan(basket):
    doc, snapshot = basket
    for horizon in (3, True, 5.0):
        with pytest.raises(ConfigError):
            stress.scan(doc, snapshot, horizon=horizon)
    with pytest.raises(DataError, match="版本"):
        stress.scan(dict(doc, snapshot="other"), snapshot)
    with pytest.raises(DataError, match="交易日|估值日"):
        stress.scan(doc, snapshot, sample(CAL.prev_session(DAY)))
    broken = deepcopy(doc)
    broken["plans"][0]["positions"][0]["value"] += 1.
    with pytest.raises(DataError, match="对平"):
        stress.scan(broken, snapshot)
    doc["plans"][-1]["retry"] = -1
    omitted = doc["plans"][-1]["name"]
    run = stress.scan(doc, snapshot)
    assert omitted not in run.profits
    with pytest.raises(ConfigError):
        stress.detail(run, omitted)
    with pytest.raises(ConfigError):
        stress.detail(run, alloc.BUDGET, limit=0)
    short = replace(snapshot, panel={c: f.tail(5) for c, f in snapshot.panel.items()})
    with pytest.raises(DataError, match="过短"):
        stress.scan(doc, short)


def test_malformed_companion_only_disables_macro_filters(basket):
    doc, snapshot = basket
    assert stress_day.companion(doc["date"]) is None
    run = stress_day.study(doc, snapshot, None, 5)
    assert list(run.filters) == [stress.ALL] and run.note
    path = save(sample())
    path.write_bytes(b"invalid")
    partial = stress_day.study(doc, snapshot, stress_day.companion(doc["date"]), 5)
    assert "不可用" in partial.note
    pd.testing.assert_frame_equal(partial.profits, run.profits)
    with pytest.raises(ConfigError):
        stress.detail(partial, alloc.BASE, condition="高压")


def test_portable_artifacts_and_no_personal_writes(snapshot, monkeypatch):
    save(sample())
    monkeypatch.setattr(feeds, "_get", lambda *a: pytest.fail("不得联网"))
    db = assets_data.database()
    with pytest.raises(DataError, match="持仓"):
        stress_day.publish(personal=True)
    assert not db.exists()
    prices = assets.prices_for(snapshot, runner.DEFAULT_CACHE_ROOT)
    entry = dict(kind="opening", date=str(DAY.date()), cash=80000., shares={CODES[0]: 12533})
    assets.append(db, 0, entry, prices)
    before = db.read_bytes()
    demo, example = stress_day.publish(horizon=10)
    page, d = stress_day.publish(horizon=10, personal=True, condition="常态")
    assert page != demo and example["source"] == assets_data.DEMO
    assert d["source"] == assets_data.PERSONAL and d["revision"] == 1
    assert db.read_bytes() == before and not forward_day.ledger().exists()
    with ZipFile(page.with_suffix(".zip")) as package:
        assert package.testzip() is None
        assert package.read("历史压力测试.html") == page.read_bytes()
        assert json.loads(package.read("试算摘要.json")) == d
        windows = pd.read_csv(BytesIO(package.read("全部入选区间净损益.csv")))
        assert len(windows) == d["samples"]
        assert all(windows["起点状态"] == "常态")
        assert windows[alloc.HOLD].min() == pytest.approx(d["held"])
        paths = pd.read_csv(BytesIO(package.read("逐日净损益.csv")))
        assert len(paths) == 11 and paths.iloc[-1][alloc.BUDGET] == pytest.approx(d["active"])


def test_report_escapes_names_and_ignores_infeasible_plans(basket):
    doc, snapshot = basket
    doc["funds"][0]["name"] = "<script>test</script>"
    doc["plans"][-1]["retry"] = -1
    run = stress.scan(doc, snapshot)
    result, paths = stress.detail(run, alloc.BUDGET)
    page, _ = report.export(run, result, paths)
    assert b"<script>" not in page and b"&lt;script&gt;" in page
    assert result["omitted"] == [doc["plans"][-1]["name"]]
    assert "未纳入对照" in page.decode()


def test_workspace_navigation_filter_date_and_empty_state(snapshot, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from quant.ui import dashboard, keys, workspace_data

    clock = quotes.closing_session
    monkeypatch.setattr(quotes, "closing_session", lambda now=None: DAY if now is None else clock(now))
    monkeypatch.setattr(paper, "DEFAULT_ACCOUNT_PATH", tmp_path/"paper.json")
    monkeypatch.setattr(feeds, "_get", lambda *a: pytest.fail("不得联网"))
    for module in (workspace_data, dashboard):
        monkeypatch.setattr(module, "DEFAULT_CACHE_ROOT", runner.DEFAULT_CACHE_ROOT)
    save(sample())
    app = AppTest.from_file(str(Path(__file__).parents[1]/"quant/ui/app.py"), default_timeout=90).run()
    app.button(key=keys.nav_key("宏观")).click().run()
    app.button(key="macro_stress").click().run()
    assert app.segmented_control(key="balance_view").value == "历史压力"
    assert not app.exception and not app.warning and len(app.get("plotly_chart")) == 2
    app.selectbox(key="stress_condition").select("高压").run()
    assert not app.exception and not app.get("download_button")
    assert any("完整样本" in item.value for item in app.info)
    app.selectbox(key="stress_condition").select("常态").run()
    app.segmented_control(key="stress_mode").set_value("按日期查看").run()
    app.segmented_control(key="stress_horizon").set_value(20).run()
    assert app.selectbox(key="stress_start").value == str(CAL.prev_session(DAY, 20).date())
    app.number_input(key="stress_limit").set_value(2.).run()
    app.selectbox(key="balance_plan").select(alloc.HOLD).run()
    assert not app.exception and not app.warning and len(app.get("download_button")) == 2
    app.segmented_control(key="balance_view").set_value("配置对比").run()
    assert not app.exception and not app.warning
    assert not assets_data.database().exists() and not paper.DEFAULT_ACCOUNT_PATH.exists()
