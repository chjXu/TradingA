"""估值和建仓研究只读临时行情。用可手算的折溢价、时点与成交验证。"""
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from quant import entry, paper
from quant.analytics import valuation
from quant.data import closing as quotes, macro
from quant.exceptions import ConfigError, DataError
from quant.ui import assets_data, forward_day, runner, valuation_day as jobs
from tests.test_environment import CAL, CODES, DAY, snapshot
from tests.test_macro import sample, save


def bars(n=330):
    dates = CAL.sessions("2024-01-02", DAY)[-n:]
    return pd.DataFrame(dict(close=10., nav=10., open=10., volume=1e6), index=dates)


def fund(frame):
    return valuation.evaluate(CODES[0], frame, DAY)


def test_dates_rank_and_latest_pair_do_not_mix():
    f = bars()
    assert fund(f).overview["rank"] == .5
    f.loc[f.index[-4], "close"] = 13.5
    f.loc[f.index[-1], "nav"] = np.nan
    f.loc[f.index[-2], "close"] = 15.
    d = fund(f).overview
    assert d["day"] == str(DAY.date()) and d["observed"] == str(f.index[-4].date())
    assert d["latest"] == str(f.index[-2].date())
    assert d["latest_premium"] == .5 and d["premium"] == pytest.approx(.35)
    assert d["tier"] == 2 and d["rank"] == 1. and d["median"] == 0.
    assert d["parity"] == pytest.approx(10/13.5-1)
    f.loc[f.index[-4], "nav"] = np.nan
    with pytest.raises(DataError, match="净值"):
        fund(f)


def test_same_day_nav_premium_and_fx_identity():
    f = bars()
    start, end = f.index[-24], f.index[-4]
    f.loc[start, "close"] = 11.
    f.loc[end, ["close", "nav"]] = [12., 11.]
    fx = pd.Series([7., 7.35], index=[start, end])
    result = valuation.evaluate(CODES[0], f, DAY, fx=fx)
    a, b, c = result.changes
    assert a["fx"] is None and c["fx"] is None
    assert b["price"] == pytest.approx(12/11-1)
    assert b["nav"] == pytest.approx(.10) and b["fx"] == pytest.approx(.05)
    assert (1+b["fx"])*(1+b["residual"]) == pytest.approx(1+b["nav"])
    assert b["price"] == pytest.approx(b["nav"]+b["impact"])
    cases = valuation.scenarios(result, move=.1, fx=-.05, target=.04)
    assert cases[-1]["price"] == pytest.approx(11*1.1*.95*1.04)
    assert cases[0]["change"] == pytest.approx(1.1*.95-1)
    other = valuation.evaluate(CODES[-1], f, DAY, fx=fx)
    assert other.changes[1]["fx"] is None
    with pytest.raises(ConfigError):
        valuation.scenarios(other, fx=.1)


def test_validated_warmup_and_conflicting_cache():
    full = bars(605)
    recent = full.tail(330)
    cache = full.iloc[:-5][["close", "nav"]].rename(columns={"close": "raw_close"})
    extended = valuation.evaluate(CODES[0], recent, DAY, history=cache)
    assert extended.overview["warmup"] == 252 and extended.overview["signals"] == 327
    assert extended.frame.tier.iloc[:3].isna().all()
    cache.iloc[-1, 0] += .1
    rejected = valuation.evaluate(CODES[0], recent, DAY, history=cache)
    assert rejected.overview["warmup"] == 0 and "差异" in rejected.overview["note"]
    pd.testing.assert_frame_equal(rejected.frame, fund(recent).frame)
    with pytest.raises(DataError, match="不一致"):
        valuation.evaluate(CODES[0], recent.assign(premium_rank=1.), DAY)


def test_no_lookahead_and_release_only_at_following_open():
    f = bars(276)
    f.iloc[252:255, f.columns.get_loc("close")] = 14.
    f.iloc[259, f.columns.get_loc("open")] = 8.
    first = fund(f)
    study = entry.compare(first, cash=30000.)
    assert len(study.cases) == 1
    case = study.cases[0]
    assert case["start"] == str(f.index[255].date()) and case["tier"] == 2
    now, split, wait = [case["runs"][method] for method in entry.METHODS]
    assert now["orders"][0]["offset"] == 1
    assert [o["offset"] for o in split["orders"]] == [1, 6, 11, 16]
    assert wait["orders"][0]["offset"] == 4 and wait["orders"][0]["price"] == 8.
    assert wait["orders"][0]["signal"] == str(f.index[258].date())
    curves = entry.path(first, study, case)
    assert curves[entry.WAIT].iloc[:4].eq(0).all()
    assert curves[entry.WAIT].iloc[4] > .2
    f.iloc[-3:, f.columns.get_loc("nav")] = .01
    assert entry.compare(fund(f), cash=30000.).cases == study.cases


def test_wait_deadline_all_cash_is_included_and_final_day_not_used():
    f = bars(276)
    f.iloc[252:262, f.columns.get_loc("close")] = 14.
    run = entry.compare(fund(f))
    assert run.cases[0]["runs"][entry.WAIT]["shares"] == 0
    assert run.summary[-1]["idle"] == 1 and run.summary[-1]["mean"] == 0.
    f.iloc[261, f.columns.get_loc("close")] = 10.
    assert entry.compare(fund(f)).cases[0]["runs"][entry.WAIT]["orders"][0]["offset"] == 10


def test_costs_budget_and_staged_cash_are_reconciled():
    f = fund(bars(276))
    study = entry.compare(f, cash=10000., slip=0.)
    case = study.cases[0]
    assert case["runs"][entry.NOW]["shares"] == 900
    assert case["runs"][entry.NOW]["cost"] == pytest.approx(5.+9000*.00001)
    for run in case["runs"].values():
        left = 10000.
        for order in run["orders"]:
            assert order["shares"] % 100 == 0 and order["slip"] == 0.
            left -= order["paid"]
            assert 0 <= left == pytest.approx(order["balance"])
            if run["method"] == entry.SPLIT:
                assert 10000.-left <= 2500*(1+(order["offset"]-1)//5)
        assert run["final"] == pytest.approx(10000.-run["cost"])
    tiny = entry.compare(f, cash=100.)
    assert all(row["idle"] == 1 and row["cost"] == 0 for row in tiny.summary)


def test_gaps_nonoverlap_filters_and_validation():
    f = bars()
    standard = entry.compare(fund(f))
    assert len(standard.cases) == 55
    f.loc[f.index[280], "volume"] = 0
    runs = entry.compare(fund(f))
    assert not any(c["start"] <= str(f.index[280].date()) <= c["end"] for c in runs.cases)
    assert runs.settings["gaps"] == 21
    nonoverlap = entry.compare(fund(f), overlap=False)
    assert all(left["end"] <= right["start"] for left, right in zip(nonoverlap.cases, nonoverlap.cases[1:]))
    assert entry.independent(runs) == (len(nonoverlap.cases), nonoverlap.summary)
    assert not entry.compare(fund(f), condition="起点受限").cases
    for options in (dict(cash=-1), dict(horizon=20.), dict(condition="x"), dict(slip=np.nan)):
        with pytest.raises(ConfigError):
            entry.compare(fund(f), **options)


def test_offline_reports_and_missing_fx(snapshot, monkeypatch):
    monkeypatch.setattr(macro, "_get", lambda *a: pytest.fail("不得联网"))
    market = jobs.latest()
    assert market.meta["fx_fetched"] is None
    save(sample())
    market = jobs.latest()
    assert market.meta["fx_fetched"]
    code = CODES[0]
    market.funds[code].overview["name"] = "<script>unsafe</script>"
    for condition in ("全部起点", "起点受限"):
        page = jobs.publish(market, code, condition=condition)
        content = page.read_bytes()
        assert b"<script>" not in content and b"&lt;script&gt;" in content
        with ZipFile(page.with_suffix(".zip")) as z:
            assert z.testzip() is None and z.read("估值与建仓.html") == content
            result = json.loads(z.read("研究摘要.json"))
            if condition == "全部起点":
                table = pd.read_csv(BytesIO(z.read("逐期对照.csv")))
                assert len(table) == 3*result["settings"]["samples"]
                assert len(pd.read_csv(BytesIO(z.read("所选区间收益路径.csv")))) == 21
            else:
                assert result["settings"]["samples"] == 0 and "逐期对照.csv" not in z.namelist()
    assert not assets_data.database().exists() and not forward_day.ledger().exists()


def test_consolidated_report_includes_all_local_references(snapshot):
    market = jobs.latest()
    for condition in ("全部起点", "起点受限"):
        path = jobs.publish_all(market, condition=condition, horizon=40)
        with ZipFile(path.with_suffix(".zip")) as bundle:
            assert bundle.testzip() is None and len(bundle.namelist()) == 11
            assert bundle.read("五只ETF研究总览.html") == path.read_bytes()
            for code in CODES:
                name = next(k for k in bundle.namelist() if k.startswith(code) and k.endswith(".html"))
                assert f'href="{name}"' in path.read_text(encoding="utf8")
                with ZipFile(BytesIO(bundle.read(name.replace(".html", ".zip")))) as detail:
                    assert detail.read("估值与建仓.html") == bundle.read(name)


def test_workspace_offline_and_filter_changes(snapshot, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from quant.ui import dashboard, keys, workspace_data

    clock = quotes.closing_session
    monkeypatch.setattr(quotes, "closing_session", lambda now=None: DAY if now is None else clock(now))
    monkeypatch.setattr(quotes, "refresh", lambda *a, **kw: pytest.fail("不得下载"))
    monkeypatch.setattr(paper, "DEFAULT_ACCOUNT_PATH", tmp_path/"paper.json")
    for module in (dashboard, workspace_data):
        monkeypatch.setattr(module, "DEFAULT_CACHE_ROOT", runner.DEFAULT_CACHE_ROOT)
    app = AppTest.from_file(str(Path(__file__).parents[1]/"quant/ui/app.py"), default_timeout=90).run()
    app.button(key=keys.nav_key("估值")).click().run()
    assert not app.exception and not app.warning and len(app.dataframe[0].value) == 5
    app.segmented_control(key="valuation_view").set_value("净值与汇率").run()
    app.number_input(key="valuation_fx").set_value(-2.).run()
    app.selectbox(key="valuation_code").select(CODES[-1]).run()
    assert app.number_input(key="valuation_fx").disabled
    app.segmented_control(key="valuation_view").set_value("建仓时机").run()
    assert not app.exception and not app.warning and len(app.dataframe) == 2
    app.checkbox(key="valuation_cross").check().run()
    assert len(app.dataframe) == 4 and len(app.dataframe[-1].value) == 5
    app.selectbox(key="valuation_filter").select("起点受限").run()
    assert any("没有匹配" in m.value for m in app.info)
    app.selectbox(key="valuation_filter").select("全部起点").run()
    app.toggle(key="valuation_independent").set_value(True).run()
    app.segmented_control(key="valuation_view").set_value("逐期复盘").run()
    app.segmented_control(key="valuation_horizon").set_value(40).run()
    assert len(app.get("plotly_chart")) == 1 and len(app.get("download_button")) == 2
    assert not app.exception and not app.warning and not paper.DEFAULT_ACCOUNT_PATH.exists()
    assert not assets_data.database().exists() and not forward_day.ledger().exists()
