"""研究日报的原始凭证、运行边界、警报、故障恢复和页面。全程不访问外网。"""
from contextlib import closing as managed
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile

import pandas as pd
import pytest

from quant import closing, forward, paper
from quant.analytics import daily
from quant.data import forward as feeds
from quant.report import daily as report
from quant.ui import close_day, daily_run as jobs, forward_day, runner
from tests.test_forward import CAL, CODES, END, FIRST, fast, market, seal


def evening(day):
    return day + pd.Timedelta(hours=18)


def put_cache(day, content):
    path = runner.DEFAULT_CACHE_ROOT.parent / "forward" / f"{day:%Y-%m-%d}_test.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def read(day=FIRST):
    return report.load(jobs.root() / str(day.date()))


@pytest.fixture
def no_download(monkeypatch):
    monkeypatch.setattr(forward_day, "update", lambda: pytest.fail("本次不应下载行情"))


def test_no_implicit_start_or_late_trading(market, fast, no_download):
    assert jobs.run(now=evening(FIRST))["status"] == jobs.MISSING
    assert not forward_day.ledger().exists()
    seal(market(), FIRST)
    assert jobs.run(now="2026-12-21 09:30")["status"] == jobs.IDLE
    assert len(forward.history(forward_day.ledger())) == 1 and not jobs.dates()
    assert jobs.run(report_day="2026-12-18")["status"] == jobs.FAILED
    assert jobs.run(report_day="../x")["status"] == jobs.FAILED


def test_first_report_uses_ledger_blob_and_repairs_missing_artifact(market, fast, no_download):
    sealed = seal(market(), FIRST)
    put_cache(FIRST, b"unrelated corrupt archive")
    assert jobs.run(now=evening(FIRST))["status"] == jobs.DONE
    doc = read()
    assert doc["sessions"] == 0 and doc["snapshot"] == sealed["snapshot"]
    assert all(a["daily"] is None and a["recent"] is None for a in doc["accounts"])
    assert len(doc["funds"]) == 6 and len(doc["accounts"]) == 3
    folder = jobs.root() / sealed["date"]
    stamp = (folder / "日报.zip").stat().st_mtime_ns
    assert jobs.run(now="2026-12-18 08:15", trigger="计划任务")["status"] == jobs.EXISTS
    assert (folder / "日报.zip").stat().st_mtime_ns == stamp
    assert jobs.history()[0]["trigger"] == "计划任务"
    (folder / "日报.zip").write_bytes(b"incomplete")
    with pytest.raises(ValueError):
        read()
    assert jobs.run(now=evening(FIRST))["status"] == jobs.DONE
    with ZipFile(folder / "日报.zip") as z:
        assert z.testzip() is None and json.loads(z.read("日报.json")) == doc
        assert "尚无前向收益" in z.read("投资研究日报.html").decode()
    assert len(forward.history(forward_day.ledger())) == 1
    assert not paper.DEFAULT_ACCOUNT_PATH.exists() and not close_day.ledger().exists()


def test_offline_cutoff_and_skip_notice(market, fast, no_download):
    first = seal(market(), FIRST)
    assert jobs.run(report_day=first["date"])["status"] == jobs.DONE
    original = read()
    seal(market(END), END, first["date"])
    assert jobs.run(now=evening(END))["status"] == jobs.DONE
    doc = read(END)
    assert doc["missed"] > 0 and doc["sessions"] == len(CAL.sessions(FIRST, END))-1
    assert doc["alerts"][0]["subject"] == "决策缺口"
    assert doc["executions"] and all(o["date"] == "2026-12-18" for o in doc["executions"])
    assert jobs.run(report_day=first["date"])["status"] == jobs.DONE
    assert read() == original and jobs.dates() == ["2026-12-29", "2026-12-17"]


def test_after_seal_failure_recovers_without_advancing_twice(market, fast, monkeypatch, no_download):
    seal(market(), FIRST)
    day = CAL.next_session(FIRST)
    path = put_cache(day, market(day))
    with monkeypatch.context() as patch:
        def failed(*args):
            raise OSError("磁盘空间不足")
        patch.setattr(report, "publish", failed)
        result = jobs.run(now=evening(day))
        assert result["status"] == jobs.FAILED and result["stage"] == "生成日报"
        assert "磁盘空间不足" in result["detail"]
    assert len(forward.history(forward_day.ledger())) == 2
    path.write_bytes(b"changed")
    assert jobs.run(now="2026-12-21 08:15")["status"] == jobs.DONE
    assert len(forward.history(forward_day.ledger())) == 2
    assert read(day)["sessions"] == 1
    assert all(a["daily"] is not None for a in read(day)["accounts"])


def test_bad_cache_and_network_retry(market, fast, monkeypatch):
    seal(market(), FIRST)
    day = CAL.next_session(FIRST)
    put_cache(day, b"bad")
    def offline():
        raise OSError("行情服务不可用")
    monkeypatch.setattr(forward_day, "update", offline)
    failure = jobs.run(now=evening(day))
    assert failure["status"] == jobs.FAILED and "行情服务不可用" in failure["detail"]
    assert len(forward.history(forward_day.ledger())) == 1
    monkeypatch.setattr(forward_day, "update", lambda: put_cache(day, market(day)))
    assert jobs.run(now="2026-12-18 20:30")["status"] == jobs.DONE
    assert len(forward.history(forward_day.ledger())) == 2


def test_integrity_gate_blocks_advancement_and_republication(market, fast, no_download):
    seal(market(), FIRST)
    assert jobs.run(now=evening(FIRST))["status"] == jobs.DONE
    original = read()
    with managed(sqlite3.connect(forward_day.ledger())) as conn, conn:
        row = forward.history(forward_day.ledger())[0]
        row["prices"][CODES[0]] += .01
        conn.execute("UPDATE rounds SET payload=?", (json.dumps(row),))
    assert jobs.run(now=evening(FIRST))["status"] == jobs.FAILED
    assert jobs.run(now=evening(CAL.next_session(FIRST)))["stage"] == "复核上期"
    assert read() == original


def test_lock_and_interrupted_run(market, fast, no_download):
    jobs.root().mkdir(parents=True)
    with managed(sqlite3.connect(jobs.root() / "worker.sqlite3")) as lock:
        lock.execute("BEGIN IMMEDIATE")
        assert jobs.run(now=evening(FIRST))["status"] == jobs.BUSY
    assert not jobs.history()
    assert jobs.run(now=evening(FIRST))["status"] == jobs.MISSING
    with managed(sqlite3.connect(jobs.root() / "runs.sqlite3")) as conn, conn:
        conn.execute("UPDATE runs SET status=?", (jobs.RUNNING,))
    jobs.run(now=evening(FIRST))
    assert jobs.history()[1]["status"] == jobs.FAILED and "中断" in jobs.history()[1]["detail"]


def test_alert_thresholds_and_minimum_sample():
    def group(name, k):
        equity = 100. if k < 20 else {forward.GROUPS[0]:100., forward.DEFENCE:98.,
                                     forward.GROUPS[2]:94.}[name]
        return dict(daily=[dict(decision=True, equity=equity, drawdown=equity/100-1,
                                cash=equity, cost=0., receivable=0., bond_weight=0., paid=0., dividend=0.)],
                    weights={}, executions=[], orders=[], reason="维持持仓", guard=1.)
    rows = [dict(accounts={name: group(name, k) for name in forward.GROUPS}, cash=100.)
            for k in range(21)]
    messages = []
    def alert(*args):
        messages.append(args)
    assert not daily._accounts(rows[:-1], alert)[-1][0]["recent"]
    assert not messages
    groups, _, _, compared = daily._accounts(rows, alert)
    assert compared[0]["recent"] == pytest.approx(-.02)
    assert len([a for a in messages if "落后" in a[2]]) == 3
    assert any("当前回撤" in a[2] for a in messages)
    assert any("单日亏损" in a[2] for a in messages)
    for idx in (0, 3):
        for a in rows[idx]["accounts"].values():
            a["daily"][0]["decision"] = False
        messages.clear()
        assert all(c["recent"] is None for c in daily._accounts(rows, alert)[-1])
        assert not any("落后" in a[2] for a in messages)
        for a in rows[idx]["accounts"].values():
            a["daily"][0]["decision"] = True


def test_html_escapes_local_values(market, fast, no_download):
    seal(market(), FIRST)
    jobs.run(now=evening(FIRST))
    doc = read()
    doc["funds"][0]["name"] = "<script>alert(1)</script>"
    page = report.html(doc)
    assert "<script" not in page and "&lt;script&gt;" in page
    assert len(ZipFile(BytesIO(report.files(doc)["日报.zip"])).namelist()) == 3


def test_app_open_run_select_and_job_settings(market, fast, no_download, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from quant.ui import keys, workspace_data, daily_panel
    monkeypatch.setattr(workspace_data, "DEFAULT_CACHE_ROOT", runner.DEFAULT_CACHE_ROOT)
    actions = []
    def task(action):
        actions.append(action)
        return dict(state="Disabled" if action == "Disable" else "Ready", times=["17:30"])
    monkeypatch.setattr(daily_panel, "_native", task)
    real_clock = closing.closing_session
    monkeypatch.setattr(closing, "closing_session", lambda now=None: FIRST if now is None else real_clock(now))
    seal(market(), FIRST)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "quant/ui/app.py"), default_timeout=80).run()
    app.button(key=keys.nav_key("日报")).click().run()
    assert not app.exception and not jobs.root().exists()
    app.button(key="daily_run").click().run()
    assert not app.exception and not app.warning and app.success
    assert len(app.get("download_button")) == 3
    app.segmented_control(key="daily_view").set_value("预警记录").run()
    assert not app.exception and app.metric
    app.segmented_control(key="daily_view").set_value("运行与设置").run()
    app.button(key="daily_status").click().run()
    assert not app.exception and not app.warning
    assert app.button(key="daily_switch").label == "暂停每日任务"
    app.button(key="daily_switch").click().run()
    assert app.button(key="daily_switch").label == "恢复每日任务"
    app.button(key="daily_switch").click().run()
    assert actions == ["Status", "Disable", "Enable"]
    app.button(key="daily_rebuild").click().run()
    assert not app.exception and len(jobs.history()) == 2
    assert len(forward.history(forward_day.ledger())) == 1
