"""策略复核的时间边界、漏封、隔离和并发行为。不使用工作区的账户或联网。"""
from copy import deepcopy
import json
from pathlib import Path

import pandas as pd
import pytest

from quant import closing, forward, lifecycle, paper
from quant.analytics import lifecycle as rules
from quant.exceptions import ConfigError, DataError
from quant.report import daily
from quant.report import lifecycle as report
from quant.ui import daily_run, forward_day, runner
from tests.test_forward import CAL, FIRST, END, fast, market, seal

BASE, FIXED, ROLLING = forward.GROUPS


def sequence(count=26):
    rows = []
    for i, stamp in enumerate(CAL.sessions("2026-01-05", "2026-06-30")[:count]):
        day = str(stamp.date())
        accounts = {}
        for name in forward.GROUPS:
            equity = 98. if name == ROLLING and 20 <= i <= 24 else 100.
            accounts[name] = dict(guard=1., parameter={"bond": 100}, daily=[
                dict(date=day, equity=equity, drawdown=equity/100-1, decision=True, cost=0.)])
        rows.append(dict(date=day, parent=rows[-1]["date"] if rows else None,
                         missed=0, accounts=accounts))
    return rows


def test_phases_and_independent_streaks():
    rows = sequence()
    def phase(n):
        return rules.assess(rows[:n])["groups"][ROLLING]
    assert phase(20)["phase"] == rules.BUILD
    assert phase(21)["phase"] == rules.WATCH
    assert phase(24)["lags"][0]["streak"] == 4
    assert phase(25)["phase"] == rules.REVISIT
    assert phase(26)["phase"] == rules.NORMAL
    life = rules.assess(rows)
    assert [e["phase"] for e in life["changes"] if e["name"] == ROLLING] == [
        rules.BUILD, rules.WATCH, rules.REVISIT, rules.NORMAL]
    assert rules.assess(rows[:25])["changes"] == [e for e in life["changes"] if e["date"] <= rows[24]["date"]]
    # 对照组交替落后，不能拼成连续五期。
    for n in range(20, 25):
        rows[n]["accounts"][BASE if n % 2 else FIXED]["daily"][0]["equity"] = 98.
    assert phase(25)["phase"] == rules.WATCH
    assert max(x["streak"] for x in phase(25)["lags"]) == 1


def test_missed_and_missing_days():
    rows = sequence(46)
    broken = rows.pop(22)
    with pytest.raises(DataError):
        rules.assess(rows)
    following = rows[22]
    following.update(missed=1, parent=rows[21]["date"])
    for name in forward.GROUPS:
        d = broken["accounts"][name]["daily"][0]
        d["decision"] = False
        following["accounts"][name]["daily"].insert(0, d)
    at_gap = rules.assess(rows[:23])
    assert at_gap["clean"] == 0 and at_gap["missed"] == 1
    assert at_gap["groups"][BASE]["phase"] == rules.WATCH
    assert rules.assess(rows[:42])["groups"][ROLLING]["recent"] is None
    assert rules.assess(rows[:43])["groups"][ROLLING]["recent"] is not None
    following["accounts"][BASE]["daily"][0]["decision"] = True
    with pytest.raises(DataError):
        rules.assess(rows)


@pytest.mark.parametrize("drawdown,guard,status", [
    (-.05, 1., rules.WATCH), (-.10, .5, rules.REVISIT), (-.04, 0., rules.REVISIT)])
def test_risk_precedes_sample_gate(drawdown, guard, status):
    rows = sequence(2)
    a = rows[-1]["accounts"][BASE]
    a["guard"] = guard
    a["daily"][0]["drawdown"] = drawdown
    assert rules.assess(rows)["groups"][BASE]["phase"] == status


@pytest.fixture
def first(market, fast, monkeypatch):
    raw_clock = closing.closing_session
    monkeypatch.setattr(closing, "closing_session", lambda now=None: FIRST if now is None else raw_clock(now))
    monkeypatch.setattr(forward_day, "update", lambda: pytest.fail("不应联网"))
    row = seal(market(), FIRST)
    result = daily_run.run()
    assert result["status"] == daily_run.DONE, result
    return daily.load(daily_run.root() / row["date"])


def test_review_concurrency_due_and_archive(tmp_path, first, market):
    db, ledger = tmp_path / "reviews.sqlite3", forward_day.ledger()
    origin = first["lifecycle"]["origin"]
    def save(revision, state, **kw):
        return lifecycle.record(db, ledger, first, ROLLING, revision=revision, state=state, **kw)
    def events():
        return lifecycle.history(db, origin)
    assert not events() and not db.exists()
    with pytest.raises(ConfigError):
        save(0, lifecycle.WATCH, note="   ")
    save(0, lifecycle.RESEARCH, note="  检查参数重合  ")
    assert events()[0]["note"] == "检查参数重合"
    assert events()[0]["due"] == str(CAL.next_session(FIRST, 5).date())
    assert lifecycle.history(db, "another-account") == []
    with pytest.raises(ConfigError, match="已更新"):
        save(0, lifecycle.ACTIVE, note="来自旧窗口")
    later = deepcopy(first)
    later["date"] = events()[0]["due"]
    assert lifecycle.statuses(later, events())[ROLLING]["task"] == "复核到期"
    save(1, lifecycle.ARCHIVED, note="保留档案")
    assert not events()[0]["due"] and not lifecycle.statuses(later, events())[ROLLING]["task"]
    with pytest.raises(ConfigError):
        save(2, lifecycle.ACTIVE, note="跳过观察")
    save(2, lifecycle.WATCH, note="恢复观察")
    assert len(events()) == 3 and events()[0]["before"] == lifecycle.ARCHIVED
    assert len(forward.history(ledger)) == 1
    assert daily.load(daily_run.root() / first["date"]) == first
    with pytest.raises(ConfigError, match="最近应到"):
        save(3, lifecycle.WATCH, note="过期", now=END+pd.Timedelta(hours=18))
    seal(market(END), END, first["date"])
    with pytest.raises(DataError, match="不一致"):
        save(3, lifecycle.WATCH, note="封存已变化")
    assert len(events()) == 3


def test_invalid_signal_is_never_saved(tmp_path, first):
    db = tmp_path / "reviews.sqlite3"
    first["lifecycle"]["groups"][ROLLING]["phase"] = "异常"
    with pytest.raises(DataError, match="复算"):
        lifecycle.record(db, forward_day.ledger(), first, ROLLING,
                         revision=0, state=lifecycle.ACTIVE, note="测试")
    assert not lifecycle.history(db, first["lifecycle"]["origin"])


def test_calendar_first_review_and_gap_reset():
    rows = sequence()
    doc = dict(date=rows[0]["date"], lifecycle=rules.assess(rows[:1]))
    states = lifecycle.statuses(doc, [])
    assert states[BASE]["projected"] == rows[20]["date"] and not states[BASE]["task"]
    assert rows[20]["date"] in report.timetable(doc)
    doc.update(date=rows[20]["date"], lifecycle=rules.assess(rows[:21]))
    states = lifecycle.statuses(doc, [])
    assert states[BASE]["task"] == "首轮复核"
    assert states[ROLLING]["task"] == "新提示 · 重点观察"
    assert lifecycle.next_date("2026-12-30", 20) == "2027-01-28"
    assert lifecycle.next_date("2027-12-31", 5) is None


def test_export_escapes_notes_and_preserves_snapshot(tmp_path, first):
    db = tmp_path / "reviews.sqlite3"
    ledger = forward_day.ledger()
    lifecycle.record(db, ledger, first, BASE, revision=0, state=lifecycle.ACTIVE,
                     period=10, note="<script>复核 & 观察</script>")
    events = lifecycle.history(db, first["lifecycle"]["origin"])
    assert events[0]["due"] == str(CAL.next_session(FIRST, 10).date())
    page, raw = report.files(first, [dict(events[0], date="2027-01-01", note="后续意见"), *events])
    assert "<script>" not in page.decode() and "&lt;script&gt;" in page.decode()
    assert "后续意见" not in page.decode() and json.loads(raw)["reviews"] == events
    assert "人工复核记录" in page.decode() and "个人账本" not in page.decode()
    assert events[0]["note"] not in daily.markdown(first)


def test_history_bound_to_earlier_seal_and_prior_state(first, market, tmp_path):
    db = tmp_path / "reviews.sqlite3"
    ledger = forward_day.ledger()
    lifecycle.record(db, ledger, first, BASE, revision=0, state=lifecycle.WATCH, note="换期校验")
    events = lifecycle.history(db, first["lifecycle"]["origin"])
    seal(market(END), END, first["date"])
    rows = forward.history(ledger)
    anchors = dict(rules.checkpoints(rows))
    lifecycle.validate_reviews(events, anchors)
    with pytest.raises(DataError):
        lifecycle.validate_reviews([dict(events[0], before=lifecycle.ARCHIVED)], anchors)
    rows[0]["cash"] += 1
    with pytest.raises(DataError):
        lifecycle.validate_reviews(events, dict(rules.checkpoints(rows)))


def test_stale_and_damaged_evidence(first, monkeypatch):
    pytest.importorskip("streamlit")
    from quant.ui import decision_data as data
    path = daily_run.root() / first["date"]
    assert data.read().current and not data.database().exists()
    assert "策略生命周期" in (path / "投资研究日报.html").read_text(encoding="utf-8")
    monkeypatch.setattr(closing, "closing_session", lambda now=None: END)
    assert not data.read().current and data.read().notices and not data.read().pending
    (path / "日报.json").write_bytes(b"bad")
    board = data.read()
    assert not board.doc and "清单" in board.notices[-1]
    assert not data.database().exists()


def test_personal_alignment_and_order_direction(first):
    pytest.importorskip("streamlit")
    from quant.ui import decision_data as data
    fund = first["funds"][0]
    fund["limit"] = "禁止加仓"
    code = fund["code"]
    p = dict(day=first["date"], weights={code: .3}, closes={code: fund["close"]}, drawdown=-.06)
    assert len(data.personal_alerts(p, first)) == 2
    p["closes"][code] += .3
    assert "暂停对照" in data.personal_alerts(p, first)[0]
    p["day"] = "2026-12-16"
    assert not data.personal_alerts(p, first)
    rows = data.matrix(first)
    assert any(r["方向"] == "一致" for r in rows)
    assert any(r["方向"] == "有差异" for r in rows)


def test_reprice_keeps_book_unchanged_and_requires_valid_closes():
    pytest.importorskip("streamlit")
    from quant.ui import decision_data as data
    p = dict(day="2026-12-29", cash=123., shares={"a": 100, "b": 200}, closes={"a": 2., "b": 3.})
    book = deepcopy(p)
    doc = dict(date="2026-12-30", funds=[dict(code="a", close=2.1), dict(code="b", close=2.8)])
    assert data.reprice(p, doc)["total"] == pytest.approx(893.)
    assert p == book
    assert data.reprice(p, dict(doc, date=p["day"])) is None
    doc["funds"][1]["close"] = float("nan")
    assert data.reprice(p, doc) is None
    doc["funds"].pop()
    assert data.reprice(p, doc) is None


def test_home_review_and_resume(first, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from quant.ui import decision_data as data, keys, workspace_data
    monkeypatch.setattr(workspace_data, "DEFAULT_CACHE_ROOT", runner.DEFAULT_CACHE_ROOT)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "quant/ui/app.py"), default_timeout=60).run()
    assert not app.exception and app.tabs[0].label == "决策驾驶舱" and not data.database().exists()
    app.button(key="decision_manage").click().run()
    assert not app.exception and app.session_state[keys.NAV] == "生命周期"
    assert len(app.get("download_button")) == 2
    app.segmented_control(key="life_name").set_value(ROLLING).run()
    def submit(state, note):
        next(w for w in app.selectbox if w.label == "人工状态").select(state)
        app.text_area[0].set_value(note)
        next(b for b in app.button if b.label == "保存复核").click().run()
        assert not app.exception, app.exception
    submit(lifecycle.WATCH, "")
    assert app.warning and not data.database().exists()
    submit(lifecycle.ARCHIVED, "参数与固定组相同")
    assert app.success and data.read().statuses[ROLLING]["state"] == lifecycle.ARCHIVED
    submit(lifecycle.WATCH, "跟踪下次滚动训练")
    assert app.success and len(data.read().events) == 2
    app.button(key="life_forward").click().run()
    assert not app.exception and app.segmented_control(key="study_view").value == "前向验证"
    assert not paper.DEFAULT_ACCOUNT_PATH.exists()
    assert len(forward.history(forward_day.ledger())) == 1


def test_open_form_cannot_apply_to_a_new_seal(first, market, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from quant.ui import decision_data as data, keys, workspace_data
    monkeypatch.setattr(workspace_data, "DEFAULT_CACHE_ROOT", runner.DEFAULT_CACHE_ROOT)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "quant/ui/app.py"), default_timeout=70).run()
    app.button(key=keys.nav_key("生命周期")).click().run()
    app.text_area[0].set_value("只针对起点")
    submit = next(b for b in app.button if b.label == "保存复核")
    seal(market(END), END, first["date"])
    clock = closing.closing_session
    monkeypatch.setattr(closing, "closing_session", lambda now=None: END if now is None else clock(now))
    result = daily_run.run()
    assert result["status"] == daily_run.DONE, result
    submit.click().run()
    assert not app.exception and any("复核未保存" in e.value for e in app.warning)
    board = data.read()
    assert not board.events and len(board.pending) == 3
    assert app.get("plotly_chart")
    app.segmented_control(key="life_name").set_value(ROLLING).run()
    assert not app.exception and app.get("plotly_chart")
