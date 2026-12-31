"""三组前向模拟的时点、隔离、撮合与原始凭证复算。"""
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from quant import closing, forward, optimization as opt, paper
from quant.data import closing as quotes, forward as feeds, treasury
from quant.data.calendar import TradingCalendar
from quant.data.premium import premium_features
from quant.data.vix import align_vix
from quant.exceptions import ConfigError, DataError
from quant.report import forward as report
from quant.ui import archive, close_day, forward_day, runner

CODES = close_day.CODES
CAL = TradingCalendar()
FIRST = pd.Timestamp("2026-12-17")
END = pd.Timestamp("2026-12-29")


@pytest.fixture
def market(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "ROOT", tmp_path / "outputs" / "research")
    monkeypatch.setattr(runner, "DEFAULT_CACHE_ROOT", tmp_path / "cache" / "bars")
    monkeypatch.setattr(paper, "DEFAULT_ACCOUNT_PATH", tmp_path / "paper.json")
    days = CAL.sessions("2025-03-01", END)
    t = np.arange(len(days))
    us = pd.Series(18., index=pd.bdate_range("2025-01-01", END))
    panel = {}
    for i, code in enumerate(CODES):
        # 只让两只基金有正动量，确保余款足够买入整手国债并覆盖除息日。
        price = 2 + (.002 if i < 2 else -.001)*t + .01*np.sin(t/5 + i)
        f = pd.DataFrame(dict(open=price, close=price+.001, high=price+.02, low=price-.02,
                              volume=1e6, nav=price*1.02), index=days)
        pairs = f[["close", "nav"]].rename(columns={"close": "raw_close"})
        panel[code] = f.join(premium_features(pairs)).join(align_vix(days, us))
    px = np.full(len(days), 134.) + t*.03
    for d, _, amount in treasury.DISTRIBUTIONS:
        px[days >= pd.Timestamp(d)] -= amount
    bond = treasury.attach_distributions(pd.DataFrame(
        dict(open=px, close=px, high=px+.01, low=px-.01, volume=1e6), index=days))

    def make(day=FIRST, *, remove=None, corrupt=False):
        day = pd.Timestamp(day)
        subset = {c: f.loc[:day] for c, f in panel.items()}
        if remove:
            subset[CODES[0]] = subset[CODES[0]].drop(pd.Timestamp(remove))
        snap = quotes.ClosingSnapshot(day, f"{day:%Y-%m-%d}_test", subset, {},
                                     f"{day:%Y-%m-%d}T17:00:00+08:00")
        events = [d for d, _, _ in treasury.DISTRIBUTIONS if pd.Timestamp(d) <= day]
        raw = bond.loc[:day].copy()
        if corrupt:
            raw.loc[raw.cash_dividend > 0, "cash_dividend"] *= 2
        return feeds.pack(snap, raw, events)
    return make


@pytest.fixture
def fast(monkeypatch):
    def fit(sample, dates, cash):
        p = opt.Candidate(0, 100)
        return p, {p: dict(total=.01, drawdown=-.01, score=0., reason="合格")}
    monkeypatch.setattr(opt, "fit_window", fit)


def seal(content, day, parent=None):
    return forward.seal(forward_day.ledger(), content, CODES, parent=parent,
                        now=pd.Timestamp(day)+pd.Timedelta(hours=18))


def test_frozen_replay_uses_same_orders_and_nav_as_engine(market):
    sample = feeds.read(market(END), CODES)
    days = CAL.sessions(FIRST, END)
    records = []
    for day in days:
        previous = records[-1] if records else None
        records.append(forward.plan(feeds.read(market(day), CODES), previous))
    assert len(records[0]["trials"]) == 9
    assert not any(r["trials"] for r in records[1:])
    assert records[0]["accounts"][opt.BASE]["executions"] == []
    for name in forward.GROUPS:
        a = records[0]["accounts"][name]
        candidate = opt.Candidate(**a["parameter"])
        reference, _ = opt._run(sample, days, {FIRST: candidate}, 100_000.)
        path = [r["accounts"][name]["daily"][0] for r in records]
        np.testing.assert_allclose([x["equity"] for x in path], reference.equity)
        np.testing.assert_allclose([x["receivable"] for x in path], reference.receivable)
        assert sum(x["cost"] for x in path) == pytest.approx(reference.total_costs)
        assert records[1]["accounts"][name]["executions"][0]["date"] == "2026-12-18"
    assert records[3]["accounts"][forward.DEFENCE]["portfolio"]["receivable"] > 0
    assert records[-1]["accounts"][forward.DEFENCE]["portfolio"]["receivable"] == 0


def test_atomic_chain_gap_replay_and_tampering(market, fast):
    db = forward_day.ledger()
    first = seal(market(), FIRST)
    assert not close_day.ledger().exists() and not paper.DEFAULT_ACCOUNT_PATH.exists()
    with pytest.raises(ConfigError):
        seal(market(), FIRST)
    with pytest.raises(ConfigError):
        seal(market(), FIRST, first["date"])
    with pytest.raises(DataError):
        seal(market(END, remove="2026-12-23"), END, first["date"])
    assert len(forward.history(db)) == 1
    final = seal(market(END), END, first["date"])
    assert final["missed"] == len(CAL.sessions(FIRST, END))-2
    daily = final["accounts"][forward.DEFENCE]["daily"]
    assert sum(x["dividend"] for x in daily) == pytest.approx(sum(x["paid"] for x in daily))
    assert sum(x["paid"] for x in daily) > 0
    assert all(o["date"] == "2026-12-18" for o in final["accounts"][forward.DEFENCE]["executions"])
    assert forward.verify(db, CODES) == 2
    rows = forward.history(db)
    assert len(report.paths(rows)) == 3*len(CAL.sessions(FIRST, END))
    assert report.summary(rows).cost.gt(0).all()
    with ZipFile(BytesIO(report.bundle(rows))) as z:
        assert json.loads(z.read("封存记录.json")) == rows
        assert "模拟成交.csv" in z.namelist()
    final["accounts"][opt.BASE]["peak"] += 1
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE rounds SET payload=? WHERE day=?", (json.dumps(final), final["date"]))
    with pytest.raises(DataError, match="复算"):
        forward.verify(db, CODES)


def test_training_due_after_thirty_sessions(market, fast):
    day = CAL.prev_session(END, 30)
    prior = forward.plan(feeds.read(market(day), CODES))
    early = forward.plan(feeds.read(market(CAL.prev_session(END)), CODES), prior)
    assert early["trained"] == prior["date"] and not early["trials"]
    on_time = forward.plan(feeds.read(market(END), CODES), early)
    assert on_time["trained"] == str(END.date()) and on_time["trials"]


def test_refuse_late_or_inconsistent_snapshot(market, fast):
    with pytest.raises(ConfigError, match="开盘"):
        forward.seal(forward_day.ledger(), market(), CODES, parent=None, now="2026-12-18 09:30")
    with pytest.raises(DataError, match="派息"):
        feeds.read(market(corrupt=True), CODES)
    assert not forward_day.ledger().exists()


def test_unverified_distributions_stop_the_whole_batch():
    html = ("511260 权益登记日 除息日 每10份分红<tbody><tr><td>2026年</td><td>2026-12-22</td>"
            "<td>2026-12-22</td><td>每10份派现金20.3810元</td><td>2026-12-23</td></tr></tbody>")
    assert feeds.check_events(html, FIRST, END) == ["2026-12-22"]
    for bad in (html.replace("20.3810", "20.38"), html.replace("12-22", "12-23"), "", html.replace("511260", "")):
        with pytest.raises(DataError):
            feeds.check_events(bad, FIRST, END)


def test_daily_never_starts_silently_or_repeats(market, fast, monkeypatch):
    monkeypatch.setattr(forward_day, "update", lambda: pytest.fail("不应联网"))
    now = FIRST + pd.Timedelta(hours=18)
    path = runner.DEFAULT_CACHE_ROOT.parent / "forward" / "2026-12-17_test.zip"
    path.parent.mkdir(parents=True)
    path.write_bytes(market())
    with pytest.raises(ConfigError, match="尚未"):
        forward_day.step(now=now)
    assert forward_day.step(now=now, start=True)
    assert not forward_day.step(now=now)
    assert len(forward.history(forward_day.ledger())) == 1


def test_ui_isolated_preview_start_and_followup(market, fast, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from quant.ui import keys, workspace_data
    monkeypatch.setattr(workspace_data, "DEFAULT_CACHE_ROOT", runner.DEFAULT_CACHE_ROOT)
    monkeypatch.setattr(forward_day, "update", lambda: pytest.fail("预览不应联网"))
    monkeypatch.setattr(closing, "can_freeze", lambda *a: True)
    monkeypatch.setattr(closing, "closing_session", lambda now=None: FIRST if now is None else quotes.closing_session(now))
    path = runner.DEFAULT_CACHE_ROOT.parent / "forward" / "2026-12-17_test.zip"
    path.parent.mkdir(parents=True)
    path.write_bytes(market())
    app = AppTest.from_file(str(Path(__file__).parents[1] / "quant/ui/app.py"), default_timeout=70).run()
    app.button(key=keys.nav_key("研究")).click().run()
    app.segmented_control(key="study_view").set_value("前向验证").run()
    assert not app.exception and not app.warning and not forward_day.ledger().exists()
    app.button(key="forward_seal").click().run()
    assert not app.exception and len(forward.history(forward_day.ledger())) == 1
    assert not app.get("plotly_chart")
    monkeypatch.setattr(closing, "closing_session", lambda now=None: END if now is None else quotes.closing_session(now))
    path.with_name("2026-12-29_test.zip").write_bytes(market(END))
    app.run()
    app.button(key="forward_seal").click().run()
    assert not app.exception and len(app.get("plotly_chart")) == 1
    app.button(key="forward_verify").click().run()
    assert not app.exception and app.success, [m.value for m in app.warning]
    assert not close_day.ledger().exists() and not paper.DEFAULT_ACCOUNT_PATH.exists()
