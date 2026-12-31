"""五只 ETF 研究中心。合成离线数据验证可见日期、成交时点与账户隔离。"""
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from quant import closing, research as lab
from quant.analytics.environment import observe
from quant.data import closing as quotes, treasury
from quant.data.calendar import TradingCalendar
from quant.exceptions import ConfigError, DataError
from quant.report.environment import bundle
from quant.strategy.allocation import breadth_limit, premium_tier, vix_limit
from quant.ui import archive, close_day, presets, runner, study_day

CODES = close_day.CODES
WEIGHTS = presets.ASSET_DEFAULT_WEIGHTS
DAY = pd.Timestamp("2026-12-29")
CAL = TradingCalendar()


def _bars(days, price):
    return pd.DataFrame(dict(open=price, close=price, high=price+.005, low=price-.005,
                             volume=1e6), index=days)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    days = CAL.sessions("2025-07-01", DAY)
    t = np.arange(len(days))
    root = tmp_path / "bars"
    monkeypatch.setattr(runner, "DEFAULT_CACHE_ROOT", root)
    monkeypatch.setattr(archive, "ROOT", tmp_path / "outputs" / "research")

    def download(code, day):
        i = CODES.index(code)
        price = 1.5 + (.002 + i*.0002)*t + .01*np.sin(t/5 + i)
        return _bars(days, price).assign(nav=price*1.02), "合成行情"

    vix = pd.DataFrame({"DATE": pd.bdate_range("2025-07-01", DAY).strftime("%m/%d/%Y"),
                        "CLOSE": 18.})
    vix.iloc[-1, 1] = 80.
    monkeypatch.setattr(quotes, "_download", download)
    monkeypatch.setattr(quotes, "_fetch", lambda *a: vix.to_csv(index=False))
    return quotes.refresh(root, CODES, now=DAY + pd.Timedelta(hours=18))


def _bonds():
    days = CAL.sessions("2026-11-01", DAY)
    return _bars(days, np.where(days < pd.Timestamp("2026-12-22"), 137., 137.-2.0381))


def _block(snapshot):
    for f in snapshot.panel.values():
        f["premium_rank"] = .99
        f["premium"] = .01
        f["premium_nav"] = f.premium_price / 1.01


def test_limits_match_live_strategy():
    assert [breadth_limit(n, 5) for n in range(6)] == [.4, .4, .4, .75, 1., 1.]
    assert [vix_limit(v) for v in [24.99, 25., 34.99, 35.]] == [1., .6, .6, .3]
    assert [premium_tier(*x) for x in [(0., 1.), (.01, .79), (.01, .80), (.20, .1),
                                       (.01, .95), (.30, .1)]] == [0, 0, 1, 1, 2, 2]


def test_observations_preserve_history_and_decision_dates(snapshot):
    env = observe(snapshot)
    assert len(env.daily) > 81
    last = env.daily.iloc[-1]
    assert last.vix == 18 and last.vix_date == DAY - pd.Timedelta(days=1)
    assert last.premium_date == CAL.prev_session(DAY, 3)
    assert (last.state, last.candidates, last.blocked) == ("偏强 · 常态", 3, 0)
    assert len(env.window(env.daily.index[-5], 20).funds) == 100
    for length in (0, -1, 1000, 2.5):
        with pytest.raises(DataError):
            env.window(length=length)
    with pytest.raises(DataError):
        env.window("2026-12-27")


@pytest.mark.parametrize("column,value", [
    ("premium_date", 20261228), ("premium_rank", 1.2), ("premium_nav", 0.),
    ("vix_date", 20261229), ("vix_date", 20261221), ("vix_close", np.nan),
    ("volume", 0.),
])
def test_invalid_current_observation_is_never_backfilled(snapshot, column, value):
    snapshot.panel[CODES[0]].loc[DAY, column] = value
    with pytest.raises(DataError, match="2026-12-29"):
        observe(snapshot)


def test_observation_gap_shrinks_window_without_skipping_a_day(snapshot):
    f = snapshot.panel[CODES[2]]
    f.loc[f.index[-6], "premium_rank"] = np.nan
    env = observe(snapshot)
    assert len(env.daily) == 5 and CODES[2] in env.note
    assert len(lab.study(snapshot, WEIGHTS).outcomes()) == 4


def test_base_matches_frozen_plan_day_by_day(snapshot):
    result = lab.study(snapshot, WEIGHTS, length=14)
    base = result.strategy.runs[lab.BASE]
    assert base.fills.date.min() == base.equity.index[1]
    previous = None
    for day, value in base.equity.items():
        point = replace(snapshot, day=day, panel={c: f.loc[:day] for c, f in snapshot.panel.items()})
        previous = closing.plan(point, cash=100_000., previous=previous)
        assert previous["equity"] == pytest.approx(value)
        if day in result.strategy.signals.index:
            for row in previous["rows"]:
                assert result.strategy.signals.at[day, row["code"]] == pytest.approx(row["target"])
    assert result.defence is None and result.defence_note
    assert base.manifest.price_basis.startswith("不复权")


def test_current_signal_and_grouping_do_not_read_future_returns(snapshot):
    before = lab.study(snapshot, WEIGHTS, length=20)
    days = before.environment.daily.index
    returns = before.outcomes()
    assert returns.index.equals(days[:-1])
    assert returns.next_date.tolist() == list(days[1:])
    assert returns.state.tolist() == before.environment.daily.state.iloc[:-1].tolist()
    assert returns[lab.BASE].tolist() == pytest.approx(before.strategy.runs[lab.BASE].returns.tolist())
    for field in lab.GROUPS:
        assert before.grouped(field).samples.sum() == 19
    ties = before.grouped(control=lab.NO_VIX)
    assert ties.ties.sum() == 19 and (ties.beat == 0).all()
    for f in snapshot.panel.values():
        f.loc[days[-2]:, ["open", "close", "low", "high"]] *= .94
        f.loc[days[-2]:, "vix_close"] = 42.
    after = lab.study(snapshot, WEIGHTS, length=20)
    pd.testing.assert_frame_equal(before.strategy.nav.iloc[:-2], after.strategy.nav.iloc[:-2])
    short = lab.study(snapshot, WEIGHTS, end=days[-3], length=18)
    pd.testing.assert_frame_equal(before.strategy.nav.iloc[:-2], short.strategy.nav)
    assert not after.strategy.nav.equals(before.strategy.nav)
    snapshot.panel[CODES[0]].at[DAY, "premium_rank"] = np.nan
    past = lab.study(snapshot, WEIGHTS, end=days[-3], length=18)
    pd.testing.assert_frame_equal(short.strategy.nav, past.strategy.nav)


def test_premium_and_treasury_including_unpaid_dividend(snapshot):
    _block(snapshot)
    result = lab.study(snapshot, WEIGHTS, length=20, bond=_bonds())
    assert result.environment.daily.blocked.eq(3).all()
    assert result.strategy.runs[lab.BASE].n_fills == 0
    assert result.strategy.runs[lab.NO_PREMIUM].n_fills > 0
    assert result.grouped().exposed.sum() == 0
    defence = result.defence
    assert defence.nav.index[-1] == pd.Timestamp(treasury.DIVIDENDS_THROUGH)
    assert defence.nav.index[0] == result.strategy.nav.index[0]
    assert defence.nav[lab.CASH].eq(1).all()
    for name in [lab.SPARE, lab.EMPTY]:
        run = defence.runs[name]
        assert run.fills.date.iat[0] == run.equity.index[1]
        assert run.receivable.iloc[-1] == pytest.approx(2.0381 * run.dividends.shares.sum())
        assert run.receivable.iloc[-1] > 0
        assert run.final_equity == pytest.approx(run.initial_cash - run.total_costs)
    assert not close_day.ledger().exists()


def test_vix_ablation_and_bad_bond_do_not_disable_strategy(snapshot):
    for f in snapshot.panel.values():
        f["vix_close"] = 36.
    raw = _bonds().drop(pd.Timestamp("2026-12-22"))
    result = lab.study(snapshot, WEIGHTS, length=14, bond=raw)
    assert result.defence is None and "报价" in result.defence_note
    assert result.environment.daily.ceiling.eq(.3).all()
    base, other = (result.strategy.runs[name] for name in [lab.BASE, lab.NO_VIX])
    assert base.market_value.iloc[1] < other.market_value.iloc[1]
    assert base.nav.equals(result.strategy.runs[lab.NO_PREMIUM].nav)


def test_export_uses_actual_dates_and_separate_portfolios(snapshot):
    result = lab.study(snapshot, WEIGHTS, length=22, bond=_bonds())
    with ZipFile(BytesIO(bundle(result))) as z:
        assert json.loads(z.read("说明.json"))["snapshot"] == snapshot.key
        assert "共同区间" in z.read("研究简报.md").decode()
        for folder, group in (("策略", result.strategy), ("防御", result.defence)):
            nav = pd.read_csv(z.open(f"{folder}/净值.csv"), index_col=0, parse_dates=[0])
            assert nav.index.equals(group.nav.index)
            assert list(nav) == list(group.runs)
        assert len(pd.read_csv(z.open("观察与次日收益.csv"))) == 21
    with pytest.raises(ConfigError):
        lab.study(snapshot, WEIGHTS, cash=float("nan"))
    with pytest.raises(DataError):
        lab.study(snapshot, WEIGHTS, length=1)


def test_command_only_writes_reports_on_request(snapshot, capsys):
    end = CAL.prev_session(snapshot.day)
    study_day.run(end=end, length=5, cash=110_000.)
    assert not archive.ROOT.parent.exists()
    text = capsys.readouterr().out
    assert "110,000.00" in text and "国债行情不可用" in text
    folder = study_day.run(end=end, length=5, cash=110_000., save=True)
    with ZipFile(folder / "研究包.zip") as z:
        assert z.testzip() is None
        assert z.read("研究简报.md").decode() == (folder / "研究简报.md").read_text(encoding="utf-8")
        assert not any(name.startswith("防御/") for name in z.namelist())
    assert not close_day.ledger().exists()


def test_bond_missing_both_edges_restarts_cash_control(snapshot):
    raw = _bonds().tail(15)
    study = lab.study(snapshot, WEIGHTS, bond=raw, length=30)
    dates = study.defence.nav.index
    assert dates[0] == raw.index[0] and dates[-1] == pd.Timestamp(treasury.DIVIDENDS_THROUGH)
    short = lab.study(snapshot, WEIGHTS, length=len(dates), end=dates[-1])
    pd.testing.assert_series_equal(study.defence.runs[lab.CASH].nav, short.strategy.runs[lab.BASE].nav)
    assert study.defence.nav.iloc[0].eq(1.).all()


def test_app_research_is_offline_and_recomputes_on_input_change(snapshot, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from quant import paper
    from quant.ui import keys, workspace_data

    monkeypatch.setattr(paper, "DEFAULT_ACCOUNT_PATH", tmp_path / "account.json")
    monkeypatch.setattr(workspace_data, "DEFAULT_CACHE_ROOT", runner.DEFAULT_CACHE_ROOT)
    monkeypatch.setattr(quotes, "_fetch", lambda *a: pytest.fail("研究页不应联网"))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "quant/ui/app.py"), default_timeout=60).run()
    app.button(key=keys.nav_key("研究")).click().run()
    assert not app.exception and not app.warning
    assert app.metric[0].value == "5 / 5"
    app.segmented_control(key="study_trend").set_value("溢价分位").run()
    assert len(app.get("plotly_chart")) == 1
    app.selectbox(key="study_period").set_value("近 20 日").run()
    app.segmented_control(key="study_view").set_value("策略有效性").run()
    assert not app.exception and app.get("download_button")
    app.segmented_control(key="study_control").set_value(lab.NO_VIX).run()
    assert "一致" in app.info[0].value
    app.segmented_control(key="study_view").set_value("现金与国债").run()
    assert not app.exception and any("国债" in i.value for i in app.info)
    path = runner.DEFAULT_CACHE_ROOT / "d_fqt0" / f"{treasury.CODE}.csv"
    _bonds().to_csv(path, index_label="date")
    app.run()
    assert not app.exception and not app.warning
    assert len(app.get("plotly_chart")) == 2
    assert not paper.DEFAULT_ACCOUNT_PATH.exists() and not close_day.ledger().exists()
