from dataclasses import replace
from zipfile import ZipFile

import pandas as pd
import pytest

from quant.analytics.research import attribution, cash_ledger
from quant.data import treasury
from quant.ui import archive, runner
from quant.ui.vix_study import profile_example


@pytest.fixture
def market(tmp_path, monkeypatch):
    root = tmp_path / "bars"
    monkeypatch.setattr(runner, "DEFAULT_CACHE_ROOT", root)
    days = pd.bdate_range("2025-12-23", "2025-12-31")
    for fqt, code in ((1, "159659"), (0, treasury.CODE)):
        folder = root / f"d_fqt{fqt}"
        folder.mkdir(parents=True)
        price = pd.Series(10. if fqt else 100., index=days)
        if fqt == 0:
            price.loc["2025-12-26":] -= .833
        pd.DataFrame(dict(open=price, close=price, high=price+.1, low=price-.1,
                          volume=1_000_000.)).to_csv(folder / f"{code}.csv", index_label="date")
    dates = pd.bdate_range("2025-12-22", "2025-12-31")
    vix = pd.DataFrame(dict(DATE=dates.strftime("%m/%d/%Y"), CLOSE=20.))
    vix.loc[dates == "2025-12-23", "CLOSE"] = 14.
    vix.loc[dates == "2025-12-24", "CLOSE"] = 36.
    vix.to_csv(tmp_path / "VIX_History.csv", index=False)
    return replace(profile_example(code="159659", idle_bond=True), start="2025-12-23",
                   end="2025-12-31", cost_preset="zero", warmup=0)


def test_dividend_receivable_not_spendable_and_replay(market, tmp_path):
    out = runner.run(market)
    assert out.ok, out.failure
    # 零费用预设按单份撮合，用来隔离现金分红和成交价格的影响。
    assert [c.name for c in out.checks if c.ok is False] == ["成本拖累量级"]
    r = out.result
    assert r.fills.code.tolist() == ["159659", "159659", "511260", "511260", "159659"]
    assert r.fills.date.dt.day.tolist() == [23, 25, 25, 26, 26]
    assert r.fills.side.tolist() == ["buy", "sell", "buy", "sell", "buy"]
    assert r.fills.shares.iloc[-1] == 99167
    assert r.dividends.amount.tolist() == pytest.approx([8330.])
    assert r.receivable.loc["2025-12-26"] == pytest.approx(8330.)
    assert r.cash.loc["2025-12-26"] == pytest.approx(0.)
    assert r.receivable.iloc[-1] == 0
    assert r.cash.iloc[-1] == pytest.approx(8330.)
    assert (r.nav-1).abs().max() < 1e-10
    assert cash_ledger(r).difference.abs().max() < 1e-6
    assert attribution(r).loc["511260", "pnl"] == pytest.approx(0., abs=1e-6)
    path = archive.save(*archive.bundle(out), root=tmp_path)
    with ZipFile(path) as file:
        assert "dividends.csv" in file.namelist()
    rec = archive._read_experiment(path)
    assert not archive.can_reuse(rec, replace(market, params={}))
    (tmp_path / "bars/d_fqt0/511260.csv").write_text("invalid")
    replay = archive.replay(rec)
    assert replay.ok, replay.failure
    pd.testing.assert_frame_equal(r.dividends, replay.result.dividends)
    assert r.nav.equals(replay.result.nav)
    assert r.manifest.data_sha256 == replay.result.manifest.data_sha256


def test_treasury_replay_after_threshold_change_and_cutoff(market):
    pending = runner.run(replace(market, end="2025-12-29"))
    assert pending.ok, pending.failure
    assert pending.result.receivable.iloc[-1] == pytest.approx(8330.)
    assert pending.result.total_return == pytest.approx(0.)
    assert [c.name for c in pending.checks if c.ok is False] == ["成本拖累量级"]
    # 扫描时共享行情快照，只改阈值。VIX 未降至 13，不能凭空获得国债红利。
    other = replace(market, params={**market.params, "sell_threshold": 13})
    out = runner.run(other, sample=runner.prepare(market))
    assert out.ok, out.failure
    assert out.result.n_fills == 1 and out.result.dividends.empty
    # 维持国债到分红日，价格缺口与确权相抵。
    hold = runner.run(replace(market, params={**market.params, "buy_threshold": 37}))
    assert hold.ok and hold.result.n_fills == 3
    assert hold.result.weights["511260"].iloc[-1] > .99
    assert (hold.result.nav-1).abs().max() < 1e-10


def test_treasury_requires_valid_idle_mode_and_data(market, tmp_path):
    with pytest.raises(ValueError, match="只能选择一种"):
        profile_example(keep_half=True, idle_bond=True)
    with pytest.raises(ValueError):
        profile_example("vix_balanced", idle_bond=True)
    with pytest.raises(ValueError):
        replace(market, params={"idle_bond": "是"})
    assert not runner.run(replace(market, codes=("511260",))).ok
    assert not runner.run(replace(market, benchmark="511260")).ok
    path = tmp_path / "bars/d_fqt0/511260.csv"
    pd.read_csv(path).drop(index=2).to_csv(path, index=False)
    bad = runner.run(market)
    assert not bad.ok and "交易日不一致" in bad.failure.detail
    path.rename(path.with_suffix(".bak"))
    missing = runner.run(market)
    assert not missing.ok and "不复权" in missing.failure.detail
    assert runner.run(replace(market, params={})).ok


def _window(tmp_path, monkeypatch, primary, bond, low, *, dividend=None):
    root = tmp_path / "bars"
    monkeypatch.setattr(runner, "DEFAULT_CACHE_ROOT", root)
    for code, days, fqt in (("513500", primary, 1), (treasury.CODE, bond, 0)):
        folder = root / f"d_fqt{fqt}"
        folder.mkdir(parents=True)
        price = pd.Series(10. if fqt else 100., index=days)
        if not fqt and dividend:
            price.loc[dividend[0]:] -= dividend[1]
        pd.DataFrame(dict(open=price, high=price+.1, low=price-.1, close=price,
                          volume=1_000_000.)).to_csv(folder / f"{code}.csv", index_label="date")
    dates = pd.bdate_range(primary[0] - pd.offsets.BDay(), primary[-1])
    vix = pd.DataFrame(dict(DATE=dates.strftime("%m/%d/%Y"), CLOSE=20.))
    vix.loc[dates == low, "CLOSE"] = 14.
    vix.to_csv(tmp_path / "VIX_History.csv", index=False)
    return replace(profile_example(code="513500", idle_bond=True), start=str(primary[0].date()),
                   end=str(primary[-1].date()), warmup=0, cost_preset="zero")


@pytest.mark.parametrize("common", [True, False])
def test_listing_common_start_and_archive(tmp_path, monkeypatch, common):
    days = pd.bdate_range("2017-08-21", "2017-08-31")
    # 8 月 24 日国债上市，28 日主标的无报价，国债快照先于主标的结束。
    spec = _window(tmp_path, monkeypatch, days.delete(5), days[3:-1], "2017-08-18")
    spec = replace(spec, common_start=common)
    out = runner.run(spec)
    assert out.ok, out.failure
    r = out.result
    assert r.start == (days[3] if common else days[0])
    assert r.end == days[-2]
    assert out.sample.sessions.equals(r.nav.index)
    assert days[5] in r.nav.index
    if common:
        assert r.fills.date.tolist() == [days[3]]
    else:
        assert r.fills.date.tolist() == [days[0], days[1], days[4]]
        assert r.fills.code.tolist() == ["513500", "513500", "511260"]
        assert r.cash.loc[days[2]] == r.initial_cash
    rec = archive._read_experiment(archive.save(*archive.bundle(out), root=tmp_path))
    assert rec.info["spec"]["start"] == spec.start and rec.info["end"] == "2017-08-30"
    replay = archive.replay(rec)
    assert replay.ok and replay.result.nav.equals(r.nav)
    assert replay.result.manifest.data_sha256 == r.manifest.data_sha256
    outside = runner.run(replace(spec, end="2017-08-23"))
    assert not outside.ok and "没有共同" in outside.failure.detail


def test_confirmed_missing_bond_session_is_not_a_quote(tmp_path, monkeypatch):
    days = pd.bdate_range("2018-08-13", "2018-08-22")
    spec = _window(tmp_path, monkeypatch, days, days.delete(4), "2018-08-13")
    out = runner.run(spec)
    assert out.ok, out.failure
    assert out.result.nav.index.equals(days)
    assert days[4] not in out.sample.source.get_bars(treasury.CODE).index
    assert out.result.weights.loc[days[4], treasury.CODE] == pytest.approx(1.)
    assert any("2018-08-17" in notice for notice in out.notices)


def test_extended_dividend_and_last_verified_day(tmp_path, monkeypatch):
    days = pd.bdate_range("2026-12-17", "2026-12-28")
    spec = _window(tmp_path, monkeypatch, days, days, "2026-12-17", dividend=("2026-12-22", 2.0381))
    out = runner.run(spec)
    assert out.ok, out.failure
    assert out.result.end == pd.Timestamp("2026-12-23")
    assert out.result.dividends.pay_date.tolist() == [pd.Timestamp("2026-12-25")]
    assert out.result.receivable.iloc[-1] == pytest.approx(20381.)
    assert out.result.total_return == pytest.approx(0.)
