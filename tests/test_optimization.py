"""离线验证参数选择、时点、跨窗账户、国债分红与工作台隔离。"""
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from quant import optimization as opt, research
from quant.analytics.environment import observe
from quant.data import closing as quotes, treasury
from quant.data.calendar import TradingCalendar
from quant.data.optimization import extend_history
from quant.exceptions import ConfigError, DataError
from quant.report.optimization import bundle
from quant.ui import archive, close_day, optimize, presets, runner

CAL = TradingCalendar()
END = pd.Timestamp("2026-12-23")
CODES = close_day.CODES
SETTINGS = opt.Settings(40, 10)


def bars(days, price):
    return pd.DataFrame(dict(open=price, close=price, high=price+.01, low=price-.01,
                             volume=1_000_000.), index=days)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    # 252 对分位、滞后 3 日，此后 64 个可研究日，含一个不足整期的尾窗。
    days = CAL.sessions("2025-01-01", END)[-319:]
    t = np.arange(len(days))
    root = tmp_path / "bars"
    monkeypatch.setattr(runner, "DEFAULT_CACHE_ROOT", root)
    monkeypatch.setattr(archive, "ROOT", tmp_path / "outputs" / "research")

    def download(code, day):
        i = CODES.index(code)
        price = 2 + .002*t + .004*np.sin(t/4 + i)
        return bars(days, price).assign(nav=price*1.02), "合成"

    us = pd.bdate_range("2024-01-01", END)
    vix = pd.DataFrame(dict(DATE=us.strftime("%m/%d/%Y"), CLOSE=18.))
    vix.to_csv(tmp_path / "VIX_History.csv", index=False)
    monkeypatch.setattr(quotes, "_download", download)
    monkeypatch.setattr(quotes, "_fetch", lambda *args: vix.to_csv(index=False))
    result = quotes.refresh(root, CODES, now=END+pd.Timedelta(hours=18))
    monkeypatch.setattr(quotes, "_fetch", lambda *args: pytest.fail("研究不可联网"))
    return result


def bond_bars():
    days = CAL.sessions("2026-08-01", END)
    price = np.full(len(days), 130.) + .06*np.arange(len(days))
    for date, _, amount in treasury.DISTRIBUTIONS:
        if pd.Timestamp(date) in days:
            price[days >= pd.Timestamp(date)] -= amount
    return bars(days, price)


def block_premiums(snapshot):
    for f in snapshot.panel.values():
        f.loc[f.premium_rank.notna(), "premium_rank"] = .98
        f["premium_nav"] = f.premium_price / 1.03
        f["premium"] = .03


def test_expand_only_uses_verified_early_pairs_and_never_mutates(snapshot, tmp_path):
    folder = tmp_path / "premium"
    folder.mkdir()
    for c, f in snapshot.panel.items():
        older = pd.DataFrame({"raw_close": 1., "nav": 1.02},
                             index=CAL.sessions("2024-04-01", CAL.prev_session(f.index[0])))
        current = f[["close", "nav"]].rename(columns={"close": "raw_close"})
        pd.concat([older, current]).to_csv(folder / f"{c}.csv", index_label="date")
    root = runner.DEFAULT_CACHE_ROOT
    extended, note = extend_history(snapshot, root)
    assert "核对" in note and len(observe(extended).daily) > len(observe(snapshot).daily) == 64
    pd.testing.assert_frame_equal(observe(extended).daily.tail(64), observe(snapshot).daily)
    path = folder / f"{CODES[0]}.csv"
    wrong = pd.read_csv(path)
    wrong.loc[wrong.index[-1], "nav"] *= 2
    wrong.to_csv(path, index=False)
    fallback, note = extend_history(snapshot, root)
    assert fallback is snapshot and "冲突" in note


@pytest.mark.parametrize("premium,rank,release,expected", [
    (.03, .80, 25, .125), (.03, .949, 50, .15), (.03, .95, 50, .10),
    (.20, .80, 50, .10), (.03, .82, 0, .10),
])
def test_only_moderate_new_weight_is_released(premium, rank, release, expected):
    assert opt.relaxed_target(.20, .10, .10, premium, rank, release) == pytest.approx(expected)
    assert opt.relaxed_target(.08, .08, .10, premium, rank, release) == .08


def test_training_filters_and_tie_break():
    def row(total, dd=-.02, turnover=1, fills=1):
        return dict(total=total, drawdown=dd, turnover=turnover, fills=fills)

    original, a, b, c, d, e, f, *_ = opt.candidates(True)
    scores = {original: row(.05), a: row(.052), b: row(.20, -.031), c: row(.09, fills=0)}
    assert opt.choose(scores) == original
    assert [v["reason"] for v in scores.values()] == ["默认对照", "得分改善不足", "回撤超限", "无成交"]
    scores.update({d: row(.09), e: row(.09, turnover=.6), f: row(.09, turnover=.6)})
    assert opt.choose(scores) == e


def test_dates_fallback_and_continuous_control(snapshot):
    sample = opt.prepare(snapshot)
    calls = []
    result = opt.validate(sample, SETTINGS, progress=lambda i, n: calls.append((i, n)))
    assert calls[-1][0] == calls[-1][1] == len(calls)
    assert result.folds.sessions.tolist() == [10, 10, 4]
    assert result.folds.selected.eq(opt.BASE).all()
    assert result.verdict == "完整窗口不足"
    assert result.folds.decision.iloc[0] == sample.days[39]
    assert result.folds.test_start.iloc[0] == sample.days[40]
    assert result.trials.groupby("fold").chosen.sum().eq(1).all()
    control = research.study(snapshot, presets.ASSET_DEFAULT_WEIGHTS, length=25).strategy.runs[research.BASE]
    for r in result.runs.values():
        pd.testing.assert_series_equal(r.nav, control.nav)
        assert r.fills.date.min() == sample.days[40]
    assert (1 + result.folds.rolling_return).prod() == pytest.approx(control.nav.iloc[-1])
    assert result.stress.excess.abs().max() < 1e-12
    assert result.stress.rolling_cost.iloc[-1] > result.stress.rolling_cost.iloc[0]


def test_future_changes_cannot_select_earlier_policy(snapshot):
    sample = opt.prepare(snapshot)
    first = opt.validate(sample, SETTINGS)
    cutoff = sample.days[49]
    for f in snapshot.panel.values():
        f.loc[f.index > cutoff, ["open", "close", "low", "high"]] *= .94
        f.loc[f.index > cutoff, "vix_close"] = 43.
    changed = opt.validate(opt.prepare(snapshot), SETTINGS)
    a, b = (r.trials[r.trials.fold <= 2] for r in (first, changed))
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(first.nav.loc[:cutoff], changed.nav.loc[:cutoff])
    assert not first.nav.equals(changed.nav)


def test_bond_pnl_pending_dividend_and_audit_bundle(snapshot):
    block_premiums(snapshot)
    sample = opt.prepare(snapshot, bond=bond_bars())
    result = opt.validate(sample, SETTINGS)
    assert len(result.grid) == 9
    assert result.folds.selected.eq(opt.Candidate(0, 100).label).all()
    assert result.runs[opt.BASE].n_fills == 0
    run = result.runs[opt.ROLLING]
    assert run.receivable.iloc[-1] > 0
    assert result.contributions.loc[treasury.CODE, "difference"] == pytest.approx(run.final_equity - SETTINGS.cash)
    assert result.contributions.contribution.sum() == pytest.approx(result.stress.excess.iloc[0])
    assert result.signals.exposure.eq(0).all()
    assert result.signals[treasury.CODE].eq(1).all()
    assert result.without_best == pytest.approx(result.complete.excess.min())
    with ZipFile(BytesIO(bundle(result))) as archive_zip:
        assert archive_zip.testzip() is None
        assert json.loads(archive_zip.read("实验设置.json"))["snapshot"] == snapshot.key
        assert len(pd.read_csv(archive_zip.open("训练与筛选.csv"))) == 27
        assert len(pd.read_csv(archive_zip.open("样本外净值.csv"))) == 25
        assert "应收" in archive_zip.read("验证简报.md").decode()


def test_hard_stop_liquidates_bond_even_without_equity(snapshot):
    block_premiums(snapshot)
    raw = bond_bars()
    raw.loc[raw.index[-5]:, ["open", "close", "low", "high"]] *= .94
    raw.loc[raw.index[-4]:, ["open", "close", "low", "high"]] *= .94
    sample = opt.prepare(snapshot, bond=raw)
    days = sample.days[-12:]
    run, signals = opt._run(sample, days, {days[0]: opt.Candidate(0, 100)}, 100_000.)
    assert signals[days[-4]]["guard"] == 0
    assert run.weights[treasury.CODE].iloc[-3:].eq(0).all()


def test_gaps_and_short_windows_are_explicit(snapshot):
    with pytest.raises(DataError, match="缺少报价"):
        opt.prepare(snapshot, bond=bond_bars().drop(pd.Timestamp("2026-12-22")))
    with pytest.raises(DataError, match="至少需要"):
        opt.validate(opt.prepare(snapshot))
    with pytest.raises(ConfigError):
        opt.Settings(39, 10)
    with pytest.raises(ConfigError):
        opt.Settings(50, 5)
    with pytest.raises(ConfigError):
        opt.Settings(cash=np.inf)


def test_checks_exclude_partial_window(snapshot):
    result = opt.validate(opt.prepare(snapshot), SETTINGS)
    windows = pd.DataFrame(dict(sessions=[10, 10, 10, 10, 1], rolling_return=[.02, .03, .01, .04, .40],
                                base_return=[.01, .01, .01, .01, 0.]))
    windows["excess"] = windows.rolling_return - windows.base_return
    stressed = result.stress.assign(excess=.001)
    passing = replace(result, folds=windows, stress=stressed)
    assert passing.verdict == "通过观察条件"
    assert passing.without_best == pytest.approx(1.02*1.03*1.01-1.01**3)
    stressed.at[2, "excess"] = -.001
    assert passing.verdict == "未通过稳健性检查"


def test_command_saves_only_on_request(snapshot):
    opts = dict(train=40, test=20, cash_only=True)
    optimize.run(**opts)
    assert not archive.ROOT.parent.exists()
    folder = optimize.run(**opts, save=True)
    with ZipFile(folder / "验证包.zip") as z:
        assert z.read("验证简报.md").decode() == (folder / "验证简报.md").read_text(encoding="utf-8")
    assert not close_day.ledger().exists()


def test_app_requires_run_and_hides_stale_results(snapshot, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from quant import paper
    from quant.ui import keys, workspace_data

    monkeypatch.setattr(paper, "DEFAULT_ACCOUNT_PATH", tmp_path / "manual.json")
    monkeypatch.setattr(workspace_data, "DEFAULT_CACHE_ROOT", runner.DEFAULT_CACHE_ROOT)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "quant/ui/app.py"), default_timeout=90).run()
    app.button(key=keys.nav_key("研究")).click().run()
    app.segmented_control(key="study_view").set_value("优化与验证").run()
    assert not app.exception and not app.warning
    app.selectbox(key="opt_train").select(40).run()
    app.selectbox(key="opt_test").select(10).run()
    assert not app.metric and not app.get("download_button")
    app.button(key="opt_run").click().run()
    assert not app.exception and not app.warning
    assert app.metric and app.get("download_button")
    for detail in ("参数敏感性", "压力与归因", "训练明细"):
        app.segmented_control(key="opt_detail").set_value(detail).run()
        assert not app.exception and not app.warning
    app.number_input(key="opt_cash").set_value(200000.).run()
    assert not app.metric and not app.get("download_button")
    assert not close_day.ledger().exists() and not paper.DEFAULT_ACCOUNT_PATH.exists()
