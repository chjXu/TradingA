"""每日快照、独立跟踪和工作台。所有写入均位于临时目录。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant import closing
from quant.data import closing as quotes
from quant.data.calendar import TradingCalendar
from quant.exceptions import ConfigError, DataError
from quant.ui import archive, close_day, runner


CODES = close_day.CODES
DAY = pd.Timestamp("2026-12-29")
CAL = TradingCalendar()


def _frame(code, day):
    index = CAL.sessions("2025-06-01", day)
    t = np.arange(len(index))
    i = CODES.index(code)
    px = 1.5 + .002 * t + .008 * np.sin(t + i)
    df = pd.DataFrame(dict(open=px - .01, high=px + .03, low=px - .03, close=px,
                           volume=300000, nav=px * 1.02), index=index)
    # 允许最近三日尚未披露，同时保留足够历史供分位预热。
    df.loc[index[-3:], "nav"] = np.nan
    return df, "测试源"


@pytest.fixture
def root(tmp_path, monkeypatch):
    path = tmp_path / "bars"
    index = pd.bdate_range("2026-09-01", "2027-01-10")
    vix = pd.DataFrame({"DATE": index.strftime("%m/%d/%Y"), "CLOSE": 17.})
    vix.loc[index == DAY, "CLOSE"] = 40.
    monkeypatch.setattr(quotes, "_fetch", lambda url: vix.to_csv(index=False))
    monkeypatch.setattr(quotes, "_download", _frame)
    monkeypatch.setattr(runner, "DEFAULT_CACHE_ROOT", path)
    monkeypatch.setattr(archive, "ROOT", tmp_path / "research")
    return path


def snap(root, day=DAY):
    return quotes.refresh(root, CODES, now=day + pd.Timedelta(hours=18))


def test_after_close_and_holidays():
    assert quotes.closing_session("2026-12-29 16:29:59") == DAY - pd.Timedelta(days=1)
    assert quotes.closing_session("2026-12-29 08:30:00+00:00") == DAY
    assert quotes.closing_session("2027-01-01 19:00") == pd.Timestamp("2026-12-31")
    assert CAL.next_session("2027-02-04") == pd.Timestamp("2027-02-15")
    assert closing.can_freeze("2026-12-31", "2027-01-04 09:29")
    assert not closing.can_freeze("2026-12-31", "2027-01-04 09:30")
    assert not closing.can_freeze(DAY, "2026-12-29 15:59")


def test_complete_offline_snapshot_and_no_future_features(root, monkeypatch):
    result = snap(root)
    monkeypatch.setattr(quotes, "_download", lambda *args: pytest.fail("意外联网"))
    saved = close_day.latest()
    assert saved.key == result.key
    for code, frame in saved.panel.items():
        assert frame.vix_close.iloc[-1] == 17.
        assert frame.vix_date.iloc[-1] == 20261228
        assert frame.premium_date.iloc[-1] == 20261224
        assert frame.premium_rank.iloc[-1] >= 0
        raw = pd.read_csv(root / "d_fqt0" / f"{code}.csv")
        assert raw.date.iloc[-1] == "2026-12-29"
        assert "nav" not in raw
    assert not (root / "d_fqt1").exists()
    assert not close_day.ledger().exists()


@pytest.mark.parametrize("error", ["nav", "bar", "gap", "stale", "volume", "vix", "network"])
def test_failed_refresh_preserves_data(root, monkeypatch, error):
    old = snap(root)
    path = root / "d_fqt0" / f"{CODES[0]}.csv"
    content = path.read_bytes()

    def broken(c, day):
        f, source = _frame(c, day)
        if c == CODES[-1]:
            if error == "network":
                raise OSError("断网")
            if error == "nav":
                f.loc[f.index[-4], "nav"] = np.nan
            if error == "bar":
                f.loc[f.index[-2], "low"] = 10.
            if error == "gap":
                f = f.drop(f.index[-6])
            if error == "stale":
                f = f.iloc[:-1]
            if error == "volume":
                f.loc[f.index[-1], "volume"] = 0.
        return f, source

    monkeypatch.setattr(quotes, "_download", broken)
    if error == "vix":
        monkeypatch.setattr(quotes, "_fetch", lambda _: "DATE,CLOSE\n12/01/2026,17.0")
    with pytest.raises(DataError):
        snap(root, CAL.next_session(DAY))
    assert close_day.latest().key == old.key
    assert path.read_bytes() == content
    assert len(quotes.available(root)) == 1


def test_sealed_plan_open_fill_costs_and_midweek_risk(root):
    first = closing.plan(snap(root), cash=100_000.)
    assert first["orders"] and all(o["shares"] % 100 == 0 for o in first["orders"])
    db = close_day.ledger()
    assert not db.exists()
    with pytest.raises(ConfigError):
        closing.freeze(db, first, now="2026-12-30 10:00")
    closing.freeze(db, first, now="2026-12-29 18:00")
    with pytest.raises(ConfigError):
        closing.freeze(db, first, now="2026-12-29 18:01")
    saved, = closing.history(db)
    assert saved == {**first, "sealed_at": "2026-12-29T18:00:00+08:00"}
    with pytest.raises(ConfigError):
        closing.plan(close_day.latest(), previous=saved)
    tomorrow = snap(root, CAL.next_session(DAY))
    second = closing.plan(tomorrow, previous=saved)
    assert second["cap"] == .3 and second["reason"] == "风险降仓"
    assert len(second["executions"]) == len(saved["orders"])
    assert second["missed"] == 0
    for fill in second["executions"]:
        assert fill["date"] == "2026-12-30" and fill["fees"] > 0
        bar = tomorrow.panel[fill["code"]].iloc[-1]
        assert fill["price"] == pytest.approx(bar.open * 1.0002)
    assert second["orders"] and all(o["side"] == "sell" for o in second["orders"])
    closing.freeze(db, second, now="2026-12-30 18:00")
    assert closing.history(db) == [{**second, "sealed_at": "2026-12-30T18:00:00+08:00"}, saved]
    third = closing.plan(snap(root, pd.Timestamp("2026-12-31")), previous=second)
    assert third["reason"] == "维持持仓" and not third["orders"]
    assert all(x["filled"] > 0 for x in third["executions"])
    assert third["next_date"] == "2027-01-04"
    assert close_day.verify() == 2


def test_replay_never_uses_replacement_data(root, monkeypatch):
    first = closing.plan(snap(root), shares={CODES[0]: 500}, cash=100000.)
    closing.freeze(close_day.ledger(), first, now="2026-12-29 18:00")
    saved = quotes.available(root)[0]
    snap(root, CAL.next_session(DAY))
    monkeypatch.setattr(quotes, "_download", lambda *a: pytest.fail("离线复核不取数"))
    assert close_day.verify() == 1
    saved.rename(saved.with_suffix(".missing"))
    with pytest.raises(DataError, match="原快照缺失"):
        close_day.verify()


def test_gap_only_fills_frozen_orders_once(root):
    first = closing.plan(snap(root), cash=100_000.)
    after_gap = closing.plan(snap(root, pd.Timestamp("2027-01-04")), previous=first)
    assert after_gap["missed"] == 2
    assert {o["date"] for o in after_gap["executions"]} == {"2026-12-30"}
    assert after_gap["reason"] == "周度配置"
    assert first["account"]["positions"] == {}


def test_account_constraints_guard_and_premium_explanation(root):
    snapshot = snap(root)
    for options in (dict(cash=-1), dict(shares={"other": 10}), dict(shares={CODES[0]: 1.2}),
                    dict(cash=10, peak=9), dict(cash=float("nan"))):
        with pytest.raises(ConfigError):
            closing.plan(snapshot, **options)
    risk = closing.plan(snapshot, cash=0, shares={CODES[1]: 800}, peak=5000)
    assert risk["reason"] == "回撤熔断"
    assert risk["orders"] == [dict(code=CODES[1], shares=800, side="sell")]
    for f in snapshot.panel.values():
        f.loc[DAY, ["premium", "premium_rank"]] = [.12, .96]
    blocked = closing.plan(snapshot, cash=100000)
    assert not blocked["orders"]
    assert sum(r["status"] == "溢价限制" for r in blocked["rows"]) == 3
    assert sum((r["before"] or 0) for r in blocked["rows"]) > 0
    assert json.dumps(blocked, allow_nan=False)


def test_cli_no_implicit_seed_and_daily_idempotence(root, monkeypatch):
    today = snap(root)
    monkeypatch.setattr(quotes, "closing_session", lambda: DAY)
    monkeypatch.setattr(closing, "can_freeze", lambda *a: True)
    monkeypatch.setattr(close_day, "update", lambda: pytest.fail("已有快照不重取"))
    close_day.run(daily=True)
    assert not close_day.ledger().exists()
    closing.freeze(close_day.ledger(), closing.plan(today, cash=100000), now="2026-12-29 18:00")
    current = CAL.next_session(DAY)
    monkeypatch.setattr(quotes, "closing_session", lambda now=None: current)
    calls = []
    def update():
        calls.append(current)
        return snap(root, current)
    monkeypatch.setattr(close_day, "update", update)
    close_day.run(daily=True)
    close_day.run(daily=True)
    assert len(closing.history(close_day.ledger())) == 2
    assert calls == [current]


def test_app_preview_seal_and_history(root, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from quant import paper
    from quant.ui import workspace_data

    monkeypatch.setattr(paper, "DEFAULT_ACCOUNT_PATH", root.parent / "manual.json")
    monkeypatch.setattr(workspace_data, "DEFAULT_CACHE_ROOT", root)
    today = snap(root)
    monkeypatch.setattr(closing, "can_freeze", lambda *a: True)
    monkeypatch.setattr(close_day, "update", lambda: pytest.fail("页面不应自动联网"))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "quant/ui/app.py"), default_timeout=40).run()
    assert not app.exception and [tab.label for tab in app.tabs[:3]] == ["决策驾驶舱", "收盘决策", "回测总览"]
    app.number_input(key="close_cash").set_value(200000.).run()
    assert not close_day.ledger().exists()
    app.button(key=f"close_freeze_{today.key}").click().run()
    assert not app.exception
    assert closing.history(close_day.ledger())[0]["account"]["cash"] == 200000.
    next_day = snap(root, CAL.next_session(DAY))
    app.run()
    app.button(key=f"close_freeze_{next_day.key}").click().run()
    app.selectbox(key="close_history").select(str(DAY.date())).run()
    app.button(key="close_verify").click().run()
    assert not app.exception
    assert any("2 份计划" in msg.value for msg in app.success)
    assert len(closing.history(close_day.ledger())) == 2
    assert not paper.DEFAULT_ACCOUNT_PATH.exists()


def test_opt_in_auto_update_without_account(root, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(quotes, "closing_session", lambda now=None: DAY)
    monkeypatch.setattr(closing, "can_freeze", lambda *args: True)
    calls = []

    def update():
        calls.append(1)
        return snap(root)

    monkeypatch.setattr(close_day, "update", update)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "quant/ui/app.py"), default_timeout=40).run()
    assert not app.exception and not calls
    app.toggle(key="close_auto").set_value(True).run()
    assert not app.exception and calls == [1]
    app.run()
    assert not app.exception and calls == [1] and not close_day.ledger().exists()
