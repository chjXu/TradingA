"""宏观采集、跨时区对齐、策略对照和独立任务。全部使用离线样本。"""
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from quant import macro as lab, paper
from quant.analytics import macro as analysis
from quant.analytics.environment import observe
from quant.data import closing as quotes, macro as data
from quant.exceptions import DataError
from quant.ui import daily_run, forward_day, macro_day as jobs, runner
from tests.test_environment import CAL, DAY, snapshot


NOW = DAY + pd.Timedelta(hours=18)


def sample(day=DAY):
    stamp = (day+pd.Timedelta(hours=18)).tz_localize("Asia/Shanghai").isoformat()
    index = pd.bdate_range(end=day-pd.Timedelta(days=1), periods=450)
    levels = dict(us2=4., us10=4.1, cny=7., vix=16.)
    series = {k: pd.Series(levels.get(k, 100.), index=index) for k in data.MARKETS}
    series["effr"] = pd.Series(4., index=index[:-1])
    for k in ("cpi", "jobs"):
        series[k] = pd.Series([3.], index=[day.replace(day=1)-pd.offsets.MonthBegin()])
    return data.Snapshot(day, stamp, series, dict.fromkeys(series, stamp), {})


def save(s):
    path = runner.DEFAULT_CACHE_ROOT.parent/"macro"/f"{s.day:%Y-%m-%d}_test.zip"
    quotes._publish(path, data.pack(s))
    return path


def inspect(s):
    return analysis.summary(s, analysis.monitor(s, pd.DatetimeIndex([s.day])))


def test_strict_cutoff_units_and_grouped_conditions():
    s = sample()
    s.series["vix"].loc[DAY] = 80.
    s.series["vix"].loc[DAY+pd.Timedelta(days=1)] = 90.
    s.series["cpi"].iloc[-1] = 99.
    assert inspect(s)["score"] == 0
    for key, value in dict(dxy=102., cny=7.105, us10=4.4, hsi=95.).items():
        s.series[key].iloc[-1] = value
    doc = inspect(s)
    assert doc["triggers"] == ["长端利率上行", "美元走强"]
    assert doc["spread"] == pytest.approx(40.)
    assert doc["levels"]["us10"]["move20"] == pytest.approx(30.)
    assert doc["levels"]["dxy"]["move20"] == pytest.approx(.02)
    assert (doc["state"], doc["cap"]) == ("关注", .6)
    for key, value in dict(n225=95., sp=95., nas=93., oil=112.).items():
        s.series[key].iloc[-1] = value
    s.series["vix"].loc[DAY-pd.Timedelta(days=1)] = 25.
    doc = inspect(s)
    assert (doc["score"], doc["state"], doc["cap"]) == (6, "高压", .3)


def test_age_and_gaps_are_unknown_not_clear():
    s = sample()
    for key in ("gold", "us2", *data.CONTEXT):
        del s.series[key]
    assert inspect(s)["state"] == "常态" and inspect(s)["spread"] is None
    assert not jobs.complete(inspect(s))
    oil = s.series.pop("oil")
    for missing in (None, oil.iloc[:-5], oil.iloc[-19:], pd.concat([oil.iloc[:-60], oil.iloc[-3:]])):
        if missing is not None:
            s.series["oil"] = missing
        doc = inspect(s)
        assert doc["state"] == analysis.UNAVAILABLE and doc["cap"] is None
        assert doc["score"] is None and doc["missing"] == ["油价上行"]


def test_links_respect_holidays_and_missing_domestic_prices():
    days = CAL.sessions("2026-08-01", DAY)[-61:]
    values = pd.Series(100.+np.sin(np.arange(61)), index=days)
    s = sample()
    s.series["sp"] = pd.Series(values.to_numpy(), index=days-pd.Timedelta(days=1))
    s.series["nas"] = s.series["sp"].drop(s.series["sp"].index[-1])
    result = analysis.monitor(s, days)
    result.flags["波动升高"] = 0.
    result.flags.loc[days[:5], "波动升高"] = 1.
    result.flags.loc[days[-1], "波动升高"] = 1.
    study = analysis.linkage(result, values.to_frame("ETF"))
    matrix, counts = study["corr"], study["counts"]
    event = next(r for r in study["impacts"] if r["label"] == "波动升高")
    assert event["active"] == 5 and event["inactive"] == 55
    assert event["mean"] == pytest.approx(values.pct_change().iloc[1:6].mean())
    assert counts["sp"] == 60 and counts["nas"] == 59
    assert matrix.at["sp", "ETF"] == pytest.approx(1.)
    assert np.isnan(matrix.at["gold", "ETF"])
    with pytest.raises(DataError, match="行情缺失"):
        analysis.linkage(result, values.iloc[:-1].to_frame("ETF"))


def test_cpi_exact_month_and_live_futures_timestamp(monkeypatch):
    rows = [dict(year=str(y), period=m, value=str(v)) for y, m, v in [
        (2025, "M01", 100), (2025, "M03", 102), (2026, "M01", 105),
        (2026, "M02", 110), (2026, "M13", 200)]]
    payload = dict(status="REQUEST_SUCCEEDED", Results=dict(series=[dict(seriesID=data.BLS["cpi"], data=rows)]))
    monkeypatch.setattr(data, "_get", lambda url: json.dumps(payload))
    cpi = data._bls("cpi")
    assert len(cpi) == 1 and cpi.loc["2026-01-01"] == pytest.approx(5.)
    stamps = [int(pd.Timestamp(t, tz="UTC").timestamp()) for t in
              ("2026-12-28 15:00", "2026-12-29 00:00")]
    chart = dict(meta=dict(symbol="GC=F", exchangeTimezoneName="America/New_York"),
                 timestamp=stamps, indicators=dict(quote=[dict(close=[100, 999])]))
    payload = dict(chart=dict(result=[chart]))
    assert data._chart("GC=F").to_dict() == {DAY-pd.Timedelta(days=1): 100.}
    with pytest.raises(DataError, match="代码"):
        data._chart("CL=F")


def test_corruption_and_lookahead_rejected():
    s = sample()
    raw = data.pack(s)
    buf = BytesIO()
    with ZipFile(BytesIO(raw)) as original, ZipFile(buf, "w") as bad:
        for member in original.namelist():
            bad.writestr(member, b"broken" if member == "sp.csv" else original.read(member))
    with pytest.raises(DataError, match="清单"):
        data.unpack(buf.getvalue())
    s.series["sp"].loc[DAY] = 200.
    with pytest.raises(DataError, match="晚于"):
        data.unpack(data.pack(s))


def test_refresh_recovery_partial_and_total_outage(tmp_path, monkeypatch):
    root = tmp_path/"bars"
    quotes._publish(tmp_path/"macro"/"2026-12-28_invalid.zip", b"x")
    s = sample()
    failed = set()

    def download(key, day):
        if key in failed:
            raise OSError("离线")
        group = ("us2", "us10") if key == "us2" else (key,)
        return {k: s.series[k] for k in group}

    monkeypatch.setattr(data, "_download", download)
    first = jobs.read(data.refresh(root, now=NOW))
    assert jobs.complete(inspect(first))
    failed.update(["us2", "vix"])
    path = data.refresh(root, now=NOW+pd.Timedelta(hours=1))
    second = jobs.read(path)
    assert set(second.errors) == {"us2", "us10", "vix"}
    assert second.updated["us10"] == first.fetched != second.updated["sp"]
    assert not jobs.complete(inspect(second))
    failed.update(data.NAMES)
    with pytest.raises(DataError, match="全部"):
        data.refresh(root, now=NOW+pd.Timedelta(hours=2))
    assert data.latest(root) == path


def test_study_identity_when_quiet_and_low_coverage(snapshot):
    env = observe(snapshot)
    s = sample()
    meta, nav = lab.study(s, snapshot, env)
    assert meta["intervals"] == len(nav)-1 == sum(i["count"] for i in meta["grouped"])
    assert meta["tightened"] == 0
    np.testing.assert_array_equal(nav[lab.BASE], nav[lab.OVERLAY])
    for base, extra in zip(meta["summary"][::2], meta["summary"][1::2], strict=True):
        assert base["cost"] == extra["cost"] and base["trades"] == extra["trades"]
    del s.series["vix"]
    with pytest.raises(DataError, match="覆盖率"):
        lab.study(s, snapshot, env)


def test_independent_publish_and_history(snapshot, monkeypatch):
    s = sample()
    s.series["vix"][:] = 35.
    s.series["dxy"].iloc[:] = 100.*np.power(1.002, np.arange(len(s.series["dxy"])))
    s.series["oil"].iloc[:] = 100.*np.power(1.008, np.arange(len(s.series["oil"])))
    path = save(s)
    assert jobs.selected_source(sample(CAL.prev_session(DAY))) is None
    output, doc = jobs.publish(path, include_study=True)
    assert doc["state"] == "高压"
    assert "<script" not in output.read_text(encoding="utf-8")
    with ZipFile(output.with_suffix(".zip")) as bundle:
        assert bundle.testzip() is None and bundle.read("监测简报.html") == output.read_bytes()
        meta = json.loads(bundle.read("策略对照.json"))
        assert meta["tightened"] > 0 and meta["summary"][0]["exposure"] > meta["summary"][1]["exposure"]
        assert {"净值对照.csv", "联动矩阵.csv", "历史压力条件.csv", "条件触发后表现.csv"} <= set(bundle.namelist())
        assert len(pd.read_csv(BytesIO(bundle.read("条件触发后表现.csv")))) == 30
    monkeypatch.setattr(data, "refresh", lambda *a, **kw: pytest.fail("重复下载"))
    assert jobs.update(scheduled=True, now=NOW)["status"] == "已复核"
    def offline(*args, **kwargs):
        raise OSError("无网络")
    monkeypatch.setattr(data, "refresh", offline)
    assert jobs.update(now=NOW)["status"] == "失败"
    assert "无网络" in jobs.status()["detail"] and data.latest(runner.DEFAULT_CACHE_ROOT) == path
    assert not forward_day.ledger().exists()


@pytest.mark.parametrize("scheduled,busy", [(True, False), (True, True), (False, False)])
def test_scheduler_order_and_manual_isolation(scheduled, busy, monkeypatch):
    events = []
    def run(**kw):
        events.append("日报")
        return dict(status=daily_run.BUSY if busy else daily_run.EXISTS, day="2026-12-29", detail="")
    def update(*, scheduled):
        assert scheduled
        events.append("宏观")
        return dict(status="失败")
    monkeypatch.setattr(sys, "argv", ["daily_run", "--scheduled"] if scheduled else ["daily_run"])
    monkeypatch.setattr(daily_run, "run", run)
    monkeypatch.setattr(jobs, "update", update)
    assert daily_run.main() == 0
    assert events == (["日报", "宏观"] if scheduled and not busy else ["日报"])


def test_workspace_offline(snapshot, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from quant.ui import dashboard, keys, workspace_data

    clock = quotes.closing_session
    monkeypatch.setattr(quotes, "closing_session", lambda now=None: DAY if now is None else clock(now))
    monkeypatch.setattr(data, "_get", lambda url: pytest.fail("不应联网"))
    monkeypatch.setattr(paper, "DEFAULT_ACCOUNT_PATH", tmp_path/"paper.json")
    for module in (workspace_data, dashboard):
        monkeypatch.setattr(module, "DEFAULT_CACHE_ROOT", runner.DEFAULT_CACHE_ROOT)
    save(sample())
    save(sample(CAL.prev_session(DAY)))
    app = AppTest.from_file(str(Path(__file__).parents[1]/"quant/ui/app.py"), default_timeout=90).run()
    app.button(key=keys.nav_key("宏观")).click().run()
    assert not app.exception and not app.warning and len(app.get("plotly_chart")) >= 2
    for view in ("ETF 联动", "策略对照", "数据核对"):
        app.segmented_control(key="macro_view").set_value(view).run()
        assert not app.exception and not app.warning and len(app.get("download_button")) >= 2
        if view == "ETF 联动":
            for n in (20, 120):
                app.segmented_control(key="macro_window").set_value(n).run()
                assert not app.exception and not app.warning and len(app.dataframe[-1].value) == 6
    app.selectbox(key="macro_day").select(str(CAL.prev_session(DAY).date())).run()
    app.segmented_control(key="macro_view").set_value("ETF 联动").run()
    assert not app.exception and any("更早" in m.value for m in app.info)
    assert not forward_day.ledger().exists() and not paper.DEFAULT_ACCOUNT_PATH.exists()
