"""个人流水、已封存跟踪和风险估计的独立核算样例。"""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from quant import assets, closing
from quant.analytics import assets as analysis
from quant.data import closing as quotes
from quant.data.calendar import TradingCalendar
from quant.exceptions import ConfigError, DataError
from quant.ui import archive, assets_data as data, close_day, runner

CODES = close_day.CODES
A, B, C, D, E = CODES
DAYS = ["2026-12-24", "2026-12-25", "2026-12-28", "2026-12-29"]


def levels():
    return pd.DataFrame({A: [10., 11., 12., 13.], B: [20., 18., 17., 19.]},
                        index=pd.to_datetime(DAYS))


def opening():
    return dict(kind="opening", date=DAYS[0], shares={A: 10}, cash=100., costs={A: 8.})


def trades():
    return [
        dict(date=DAYS[1], kind="deposit", amount=50.),
        dict(date=DAYS[1], kind="sell", code=A, shares=10, price=11., fee=2.),
        dict(date=DAYS[1], kind="buy", code=B, shares=5, price=19., fee=1.),
        dict(date=DAYS[2], kind="dividend", code=B, amount=4.),
        dict(date=DAYS[2], kind="withdraw", amount=60.),
    ]


def test_cash_equity_and_realized_profit_are_separate():
    result = analysis.statement(levels(), opening(), trades())
    np.testing.assert_allclose(result.daily.cash, [100., 162., 106., 106.])
    np.testing.assert_allclose(result.daily.equity, [200., 252., 191., 201.])
    np.testing.assert_allclose(result.daily.pnl, [0., 2., -1., 10.])
    assert result.daily.nav.iloc[-1] == pytest.approx((252/250)*(251/252)*(201/191))
    assert "hold" not in result.daily
    a, b = result.attribution.loc[A], result.attribution.loc[B]
    assert (a.realized, a.float_change, a.net) == (28., -20., 8.)
    assert b.net == 3. and b.dividend == 4.
    assert b.float_change == pytest.approx(-1.)
    assert result.holdings.loc[B, "cost"] == pytest.approx(19.2)
    assert result.holdings.loc[A, "shares"] == 0
    assert result.attribution.net.sum() == pytest.approx(11.)
    assert result.transactions.balance.iloc[-1] == result.daily.cash.iloc[-1]


def test_period_starts_after_selected_close():
    period = analysis.statement(levels(), opening(), trades(), since=DAYS[1])
    assert len(period.transactions) == 2
    assert period.daily.pnl.sum() == pytest.approx(9.)
    assert period.attribution.at[A, "net"] == 0.
    assert period.attribution.at[B, "net"] == 9.
    late = analysis.statement(levels(), opening(), trades(), since=DAYS[2])
    assert late.transactions.empty
    assert late.daily.hold.iloc[-1] == pytest.approx(201/191)
    assert late.daily.drawdown.min() == 0


def test_partial_sale_and_changing_cost_basis():
    items = [dict(date=DAYS[1], kind="buy", code=A, shares=10, price=11., fee=2.),
             dict(date=DAYS[2], kind="sell", code=A, shares=5, price=12., fee=1.)]
    out = analysis.statement(levels(), {**opening(), "cash": 200.}, items)
    assert out.holdings.at[A, "cost"] == pytest.approx(9.6)
    assert out.attribution.at[A, "realized"] == pytest.approx(11.)
    assert out.attribution.at[A, "net"] == pytest.approx(42.)
    assert out.attribution.at[A, "gross"] == pytest.approx(45.)
    assert out.daily.hold.iloc[-1] == pytest.approx(330/300)


def test_journal_consistency_undo_and_no_double_write(tmp_path):
    db = tmp_path / "book.sqlite3"
    assert assets.load(db).opening is None and not db.exists()
    book = assets.append(db, 0, opening(), levels())
    for item in trades():
        book = assets.append(db, book.revision, item, levels())
    assert assets.load(db).report(levels()).daily.cash.iloc[-1] == 106.
    with pytest.raises(ConfigError, match="刷新"):
        assets.append(db, 1, trades()[0], levels())
    with pytest.raises(ConfigError, match="现金不足"):
        assets.append(db, book.revision, dict(date=DAYS[-1], kind="withdraw", amount=200.), levels())
    assert assets.load(db) == book
    # 撤销的目标为最后输入的交易，而非最后的估值日。
    book = assets.append(db, book.revision, dict(kind="undo"), levels())
    assert book.report(levels()).daily.cash.iloc[-1] == 166.
    assert book.revision == 7 and len(book.entries) == 4
    for _ in range(5):
        book = assets.append(db, book.revision, dict(kind="undo"), levels())
    assert not book.opening and book.revision == 12
    assert assets.append(db, 12, opening(), levels()).opening == opening()


@pytest.mark.parametrize("changes", [
    {"date": DAYS[0]}, {"date": "2026-12-30"}, {"code": "other"}, {"shares": -1},
    {"shares": 1.5}, {"shares": 11}, {"fee": -1}, {"price": 0.}, {"price": np.nan},
    {"kind": "unknown"}, {"kind": "buy", "shares": 1000},
])
def test_bad_events_refused(changes):
    with pytest.raises(ConfigError):
        analysis.statement(levels(), opening(), [{**trades()[1], **changes}])


def test_price_gaps_are_not_silently_filled():
    book = assets.Book(opening=opening())
    with pytest.raises(DataError):
        book.report(levels().drop(pd.Timestamp(DAYS[1])))
    with pytest.raises(DataError):
        book.report(levels().mask(levels() == 11))


def test_risk_uses_equity_weights_and_preserves_negative_contribution():
    prices = pd.DataFrame({A: [100., 110., 99., 108.9], D: [100., 98., 99.96, 97.9608]},
                          index=pd.to_datetime(DAYS))
    holdings = pd.DataFrame({"weight": [.50, .25], "value": [500., 250.],
                             "close": prices.iloc[-1]}, index=[A, D])
    r = analysis.risk(prices, holdings, window=3)
    assert r.volatility == pytest.approx(np.std([.045, -.045, .045], ddof=1) * np.sqrt(252))
    assert r.contribution.sum() == pytest.approx(1.)
    assert r.contribution[D] < 0
    assert r.us_weight == .5 and r.largest == .5
    assert analysis.stress(holdings, {A: -.1, D: .05}).sum() == pytest.approx(-37.5)
    no_positions = analysis.risk(prices, holdings.assign(weight=0.), window=3)
    assert no_positions.volatility == 0. and no_positions.contribution.isna().all()
    with pytest.raises(DataError):
        analysis.risk(prices, holdings, window=20)
    with pytest.raises(DataError):
        analysis.risk(prices, holdings.assign(close=99.), window=3)


def _snapshot(end):
    index = TradingCalendar().sessions("2026-04-01", end)
    t = np.arange(len(index))
    panel = {}
    for i, c in enumerate(CODES):
        px = 2 + .004*t + .002*np.sin(t+i)
        panel[c] = pd.DataFrame(dict(open=px-.01, high=px+.05, low=px-.04, close=px,
                                    volume=1e6, vix_date=20261223, vix_close=18.,
                                    premium_date=20261221, premium=-.01, premium_rank=.35), index=index)
    return quotes.ClosingSnapshot(index[-1], end, panel, {}, "")


def test_sealed_records_reconcile_after_gap_and_reject_corrupt_cash():
    first = closing.plan(_snapshot(DAYS[0]), cash=100000., shares={A: 100})
    last = closing.plan(_snapshot(DAYS[-1]), previous=first)
    assert last["missed"] == 2
    result = analysis.tracked([last, first])
    assert len(result.daily) == 2
    assert result.transactions.execution.unique().tolist() == [DAYS[1]]
    assert result.attribution.net.sum() == pytest.approx(last["equity"] - first["equity"])
    assert result.attribution.slippage.sum() > 0
    assert result.attribution.gross.sum() - result.attribution.net.sum() == pytest.approx(
        sum(x["fees"] + x["slippage"] for x in last["executions"]))
    assert analysis.tracked([first, last], since=DAYS[-1]).daily.pnl.sum() == 0
    with pytest.raises(DataError, match="不连续"):
        analysis.tracked([last])
    last["account"]["cash"] += 1
    with pytest.raises(DataError, match="现金"):
        analysis.tracked([last, first])


def test_read_only_demo_and_offline_export(tmp_path):
    p = assets.prices_for(_snapshot(DAYS[-1]), tmp_path)
    report = data.demo(p).report(p)
    assert report.daily.equity.iloc[0] == pytest.approx(100000.)
    assert len(report.daily) == 61
    assert not list(tmp_path.iterdir())
    report = analysis.statement(levels(), opening(), trades())
    with ZipFile(BytesIO(data.export(report, data.PERSONAL))) as z:
        assert len(z.namelist()) == 4
        flows = pd.read_csv(z.open("个人账本-资金流水.csv"))
        assert flows["现金余额"].iloc[-1] == 106.


def test_page_create_book_trade_deposit_undo_risk_and_tracking(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from quant import paper
    from quant.ui import assets_panel, keys, workspace_data
    from quant.ui import closing_panel

    monkeypatch.setattr(archive, "ROOT", tmp_path / "research")
    monkeypatch.setattr(paper, "DEFAULT_ACCOUNT_PATH", tmp_path / "manual.json")
    for m in (runner, workspace_data):
        monkeypatch.setattr(m, "DEFAULT_CACHE_ROOT", tmp_path / "bars")
    snapshot = _snapshot(DAYS[-1])
    path = tmp_path / "closing" / f"{snapshot.key}_test.zip"
    path.parent.mkdir()
    path.touch()
    monkeypatch.setattr(assets_panel, "_snapshot", lambda path: snapshot)
    # 以合成快照为时钟，避免运行机器过了样本末日后所有视图都提示过期。
    monkeypatch.setattr(quotes, "closing_session", lambda: snapshot.day)
    monkeypatch.setattr(closing_panel, "render", lambda: None)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "quant/ui/app.py"), default_timeout=40).run()
    app.button(key=keys.nav_key("资产")).click().run()
    assert not app.exception
    assert app.segmented_control(key="asset_source").value == data.DEMO
    assert not data.database().exists()
    app.segmented_control(key="asset_source").set_value(data.PERSONAL).run()
    app.selectbox(key="asset_start").select(DAYS[0])
    app.number_input(key="asset_cash").set_value(10000.)
    app.number_input(key=f"asset_shares_{A}").set_value(100)
    next(b for b in app.button if b.label == "创建本地个人账本").click().run()
    assert not app.exception and assets.load(data.database()).opening["cash"] == 10000.
    app.number_input(key="asset_qty").set_value(100)
    app.number_input(key="asset_price").set_value(2.)
    next(b for b in app.button if b.label == "保存流水").click().run()
    assert len(assets.load(data.database()).entries) == 1
    app.segmented_control(key="asset_entry_kind").set_value("deposit").run()
    app.number_input(key="asset_flow").set_value(2000.)
    next(b for b in app.button if b.label == "保存流水").click().run()
    assert len(assets.load(data.database()).entries) == 2
    app.checkbox(key="asset_confirm_3").check().run()
    app.button(key="asset_undo_3").click().run()
    assert len(assets.load(data.database()).entries) == 1
    for view in ("损益归因", "资金流水", "风险分析"):
        app.segmented_control(key="asset_view").set_value(view).run()
        assert not app.exception and not app.warning
    app.slider(key="asset_shock_三只美股 ETF").set_value(-20).run()
    assert not app.exception and len(app.slider) == 3
    with monkeypatch.context() as later:
        later.setattr(quotes, "closing_session", lambda: TradingCalendar().next_session(snapshot.day))
        app.run()
        assert any("估值日期早于最近收盘日" in msg.value for msg in app.warning)
    app.segmented_control(key="asset_source").set_value(data.TRACKING).run()
    assert any("尚无封存" in msg.value for msg in app.info)
    app.segmented_control(key="asset_source").set_value(data.PERSONAL).run()
    original = assets.load(data.database())
    monkeypatch.setattr(closing_panel, "render", closing_panel._initial)
    app.button(key="asset_preview").click().run()
    assert not app.exception and app.session_state[keys.NAV] == "总览"
    assert app.number_input(key="close_cash").value == 9800.
    assert app.number_input(key=f"close_qty_{A}").value == 200
    assert app.number_input(key="close_peak").value == 0
    assert assets.load(data.database()) == original
    assert not close_day.ledger().exists() and not paper.DEFAULT_ACCOUNT_PATH.exists()
