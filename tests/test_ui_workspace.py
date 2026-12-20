"""回归检查仅使用临时日线、档案和本地模拟账户。"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from quant import paper
from quant.data import names
from quant.ui import archive, dashboard, keys, presets, runner
from quant.ui import workspace_data as data

APP = Path(__file__).parents[1] / "quant/ui/app.py"


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    root = tmp_path / "bars"
    monkeypatch.setattr(archive, "ROOT", tmp_path / "research")
    monkeypatch.setattr(paper, "DEFAULT_ACCOUNT_PATH", tmp_path / "paper.json")
    monkeypatch.setattr(names, "_TABLE", names.NameTable())
    for module in (runner, dashboard, data):
        monkeypatch.setattr(module, "DEFAULT_CACHE_ROOT", root)
    monkeypatch.setattr(runner, "real_cache", lambda: type("Local", (), {
        "describe": lambda self: "临时行情",
        "get_bars": lambda *a, **k: pytest.fail("意外联网"),
    })())
    return root


def sample_bars(root, *, raw=True):
    for fqt in ([0, 1] if raw else [1]):
        folder = root / f"d_fqt{fqt}"
        folder.mkdir(parents=True, exist_ok=True)
        for i, code in enumerate([*presets.ASSET_DEFAULT_CODES["ETF"], presets.DEFAULT_BENCHMARK]):
            days = pd.bdate_range("2024-01-02", periods=155)
            seq = np.arange(len(days))
            close = 10 + i + seq / 60 + np.sin(seq / 5 + i) / 5
            pd.DataFrame(dict(date=days, open=close, high=close+.12, low=close-.12,
                              close=close, volume=1_000_000)).to_csv(folder / f"{code}.csv", index=False)


def start():
    return AppTest.from_file(str(APP), default_timeout=50).run()


def check(at):
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def go(at, page):
    at.button(key=keys.nav_key(page)).click().run()
    check(at)
    assert at.session_state[keys.NAV] == page


def test_navigation_empty_no_account_or_orders(isolated):
    app = start()
    check(app)
    assert app.session_state[keys.NAV] == "总览"
    assert not app.get("plotly_chart")
    assert [b.label for b in app.sidebar.button][:6] == list(presets.NAV_SECTIONS)
    for page in presets.NAV_SECTIONS[1:]:
        go(app, page)
    assert not paper.DEFAULT_ACCOUNT_PATH.exists()
    assert not archive.ROOT.exists()


def test_ledger_and_saved_inputs(isolated):
    sample_bars(isolated)
    app = start()
    go(app, "回测")
    # 账本用例需同时持有全部标的，显式选用买入并持有。
    app.selectbox(key=keys.STRATEGY).select("buy_and_hold").run()
    app.toggle(key=keys.OFFLINE).set_value(True)
    app.number_input(key=keys.CASH).set_value(330000.)
    app.button(key=keys.RUN).click().run()
    check(app)
    r = archive.history()[0][0]
    snap = data.from_record(r)
    live = data.from_outcome(app.session_state[keys.OUTCOME][0])
    assert snap.spec == live.spec and snap.spec.initial_cash == 330000
    assert snap.last.equity == pytest.approx(live.last.equity)
    assert snap.holdings().market_value.sum() == pytest.approx(live.last.market_value)
    assert set(snap.holdings().code) == set(snap.spec.codes)
    go(app, "总览")
    assert len(app.get("plotly_chart")) == 1
    app.segmented_control(key=keys.HORIZON).set_value("近一月").run()
    for choice in ["委托", "成交", "持仓"]:
        app.segmented_control(key=keys.LEDGER).set_value(choice).run()
        check(app)
    go(app, "风控")
    assert len(app.get("plotly_chart")) == 1
    app = start()
    app.button(key=keys.CONTINUE).click().run()
    check(app)
    assert app.session_state[keys.NAV] == "回测"
    assert app.session_state[keys.CASH] == 330000.
    assert app.session_state[keys.ARCHIVED].path == r.path
    assert not paper.DEFAULT_ACCOUNT_PATH.exists()
    app.segmented_control(key=keys.MODE).set_value(presets.MODE_COMPARE).run()
    check(app)
    assert app.dataframe


def test_strategy_scan_and_validation_survive_navigation(isolated):
    sample_bars(isolated)
    app = start()
    go(app, "策略")
    app.button(key="desk_config_momentum").click().run()
    check(app)
    assert app.session_state[keys.STRATEGY] == "momentum"
    assert app.session_state[keys.NAV] == "回测"
    app.toggle(key=keys.OFFLINE).set_value(True)
    app.segmented_control(key=keys.MODE).set_value(presets.MODE_SWEEP).run()
    app.text_input(key=keys.sweep_values_key("days")).set_value("5,10")
    app.multiselect(key=keys.sweep_values_key("cycle")).set_value(["weekly"])
    app.button(key=keys.RUN).click().run()
    check(app)
    assert app.session_state[keys.SWEEP_RESULT].shape == (2, 1)
    app = start()
    app.button(key=keys.CONTINUE).click().run()
    check(app)
    assert app.session_state[keys.MODE] == presets.MODE_SWEEP
    assert app.session_state[keys.SWEEP_RESULT].shape == (2, 1)
    app.segmented_control(key=keys.MODE).set_value(presets.MODE_VALIDATE).run()
    app.number_input(key=keys.TRAIN).set_value(75)
    app.number_input(key=keys.TEST).set_value(40)
    app.text_input(key=keys.CANDIDATES).set_value("5, 10")
    app.button(key=keys.RUN).click().run()
    check(app)
    assert app.session_state[keys.VALIDATED][0].ok
    go(app, "总览")
    go(app, "回测")
    assert app.session_state[keys.MODE] == presets.MODE_VALIDATE
    assert app.number_input(key=keys.TRAIN).value == 75


def test_named_profiles_default_switch_scan_and_history(isolated):
    sample_bars(isolated)
    app = start()
    go(app, "回测")
    assert app.selectbox(key=keys.STRATEGY).value == "momentum_growth"
    assert app.multiselect(key=keys.asset_codes_key("ETF")).value == list(presets.ASSET_DEFAULT_CODES["ETF"])
    app.toggle(key=keys.OFFLINE).set_value(True)
    app.button(key=keys.RUN).click().run()
    check(app)
    outcome = app.session_state[keys.OUTCOME][0]
    assert outcome.spec.strategy == "momentum_growth"
    assert outcome.spec.params == dict(days=61, cycle="monthly", target_vol_pct=20,
                                       market_filter=True, weak_cap_pct=40)
    app.segmented_control(key=keys.MODE).set_value(presets.MODE_VALIDATE).run()
    check(app)
    assert app.selectbox(key=keys.VALIDATION_STRATEGY).value == "momentum_growth"
    assert app.selectbox(key=keys.VALIDATION_CYCLE).value == "monthly"
    assert app.text_input(key=keys.CANDIDATES).value == "21, 41, 61, 81"
    app.selectbox(key=keys.VALIDATION_STRATEGY).select("momentum_stable").run()
    app.segmented_control(key=keys.MODE).set_value(presets.MODE_SWEEP).run()
    check(app)
    assert app.selectbox(key=keys.STRATEGY).value == "momentum_stable"
    app.text_input(key=keys.sweep_values_key("days")).set_value("41,61")
    app.multiselect(key=keys.sweep_values_key("cycle")).set_value(["monthly"])
    app.button(key=keys.RUN).click().run()
    check(app)
    result = app.session_state[keys.SWEEP_RESULT]
    assert result.shape == (2, 1) and result.n_failed == 0
    assert all(c.spec.params["target_vol_pct"] == 16 for c in result.cells)
    app.selectbox(key=keys.STRATEGY).select("momentum_growth").run()
    app.segmented_control(key=keys.MODE).set_value(presets.MODE_VALIDATE).run()
    check(app)
    assert app.selectbox(key=keys.VALIDATION_STRATEGY).value == "momentum_growth"


@pytest.mark.parametrize("key, vol", [("momentum_stable", 16), ("momentum_growth", 20)])
def test_profile_strategy_card_validation_and_restoration(isolated, key, vol):
    sample_bars(isolated)
    app = start()
    go(app, "策略")
    app.button(key=f"desk_validate_{key}").click().run()
    check(app)
    assert app.session_state[keys.VALIDATION_STRATEGY] == key
    assert app.session_state[keys.OFFLINE] and not archive.history()[0]
    app.date_input(key=keys.START).set_value(pd.Timestamp("2024-02-01").date())
    app.number_input(key=keys.TRAIN).set_value(85)
    app.number_input(key=keys.TEST).set_value(30)
    app.button(key=keys.RUN).click().run()
    check(app)
    outcome = app.session_state[keys.VALIDATED][0]
    assert outcome.ok and outcome.validation.control is not None
    assert outcome.spec.params["target_vol_pct"] == vol and outcome.spec.params["weak_cap_pct"] == 40
    record, = archive.history()[0]
    assert archive.replay(record).result.nav.equals(outcome.result.nav)
    app = start()
    app.button(key=keys.CONTINUE).click().run()
    check(app)
    assert app.session_state[keys.VALIDATION_STRATEGY] == key
    assert app.session_state[keys.ARCHIVED].info["spec"]["strategy"] == key
    assert len(app.get("plotly_chart")) == 2
    assert not paper.DEFAULT_ACCOUNT_PATH.exists()


def test_managed_momentum_load_compare_and_restore(isolated):
    sample_bars(isolated)
    app = start()
    go(app, "策略")
    app.button(key="desk_momentum_example").click().run()
    check(app)
    assert app.session_state[keys.MODE] == presets.MODE_VALIDATE
    assert app.session_state[keys.VALIDATION_STRATEGY] == "managed_momentum"
    assert app.session_state[keys.VALIDATION_WARMUP] == 100
    assert app.session_state[keys.VALIDATION_CYCLE] == "monthly"
    assert app.session_state[keys.OFFLINE]
    app.date_input(key=keys.START).set_value(pd.Timestamp("2024-02-01").date())
    app.number_input(key=keys.TRAIN).set_value(85)
    app.number_input(key=keys.TEST).set_value(30)
    app.number_input(key=keys.VALIDATION_VOL).set_value(20)
    app.number_input(key=keys.VALIDATION_WEAK_CAP).set_value(40)
    app.button(key=keys.RUN).click().run()
    check(app)
    outcome = app.session_state[keys.VALIDATED][0]
    assert outcome.ok and outcome.validation.control is not None
    assert len(app.get("plotly_chart")) >= 2
    saved, = archive.history()[0]
    assert saved.control_nav().equals(outcome.validation.control.nav)
    replay = archive.replay(saved)
    assert replay.ok and replay.result.nav.equals(outcome.result.nav)
    app = start()
    app.button(key=keys.CONTINUE).click().run()
    check(app)
    assert app.session_state[keys.VALIDATION_VOL] == 20
    assert app.session_state[keys.VALIDATION_WEAK_CAP] == 40
    assert app.session_state[keys.VALIDATION_FILTER] is True
    assert len(app.get("plotly_chart")) == 2
    assert not paper.DEFAULT_ACCOUNT_PATH.exists()


def test_local_candles_and_paper_only(isolated):
    sample_bars(isolated)
    app = start()
    go(app, "行情")
    app.segmented_control(key="desk_period").set_value("周K").run()
    check(app)
    assert len(app.get("iframe")) == 1
    go(app, "交易")
    app.number_input(key="paper_cash").set_value(100000.)
    next(b for b in app.button if "创建本地模拟" in b.label).click().run()
    check(app)
    assert paper.PaperAccount().initialized
    assert app.button(key="paper_submit").disabled
    app.number_input(key="paper_amount").set_value(100).run()
    app.button(key="paper_submit").click().run()
    check(app)
    assert paper.PaperAccount().history[-1]["status"] == "成交"
    app.segmented_control(key="paper_side").set_value("卖出")
    app.number_input(key="paper_amount").set_value(10000).run()
    app.button(key="paper_submit").click().run()
    check(app)
    assert paper.PaperAccount().history[-1]["status"] == "拒单"
    for choice in ("委托", "成交", "持仓"):
        app.segmented_control(key="paper_ledger").set_value(choice).run()
        check(app)
    assert len(paper.PaperAccount().history) == 2
    assert not archive.history()[0]


def test_adjusted_bars_cannot_fill_paper_orders(isolated):
    sample_bars(isolated, raw=False)
    paper.PaperAccount().initialize(50000)
    app = start()
    go(app, "交易")
    assert all(b.key != "paper_submit" for b in app.button)
    assert not paper.PaperAccount().history
    with pytest.raises(data.ConfigError):
        data.paper_quote(next(iter(data.local_files(1).values())))


def test_unreadable_account_blocks_submission(isolated):
    sample_bars(isolated)
    paper.DEFAULT_ACCOUNT_PATH.write_text("invalid", encoding="utf-8")
    app = start()
    go(app, "交易")
    assert app.warning
    assert not any(b.key == "paper_submit" or "创建本地模拟" in b.label for b in app.button)
    assert paper.DEFAULT_ACCOUNT_PATH.read_text(encoding="utf-8") == "invalid"


def test_paper_quote_rejects_a_suspended_bar(isolated):
    sample_bars(isolated)
    path = data.local_files(0)["159655"]
    bars = pd.read_csv(path)
    bars.loc[bars.index[-1], "volume"] = 0
    bars.to_csv(path, index=False)
    with pytest.raises(data.ConfigError):
        data.paper_quote(path)


def test_missing_benchmark_remains_missing():
    daily = pd.DataFrame({"nav": [1., 1.4, 1.2], "benchmark": [1., 1.08, np.nan]},
                         index=pd.to_datetime(["2025-01-01", "2025-09-04", "2025-09-19"]))
    frame = data.returns_frame(daily, "近一月")
    assert len(frame) == 2 and frame.nav.iloc[0] == 0
    assert frame.nav.iloc[-1] == pytest.approx(1.2 / 1.4 - 1)
    assert pd.isna(frame.benchmark.iloc[-1])
    assert "benchmark" not in data.returns_frame(daily[["nav"]], "全部")


def test_trend_example_load_run_restore_and_scan(isolated):
    from quant.ui.workspace import trend_example

    spec = trend_example()
    assert len(spec.codes) == 8 and spec.offline and spec.warmup == 120
    assert spec.codes[:5] == presets.ASSET_DEFAULT_CODES["ETF"]
    folder = isolated / "d_fqt1"
    folder.mkdir(parents=True)
    dates = pd.bdate_range("2024-05-01", "2025-04-30")
    x = np.arange(len(dates))
    for i, code in enumerate((*spec.codes, spec.benchmark)):
        prices = 10 + x / 50 + np.sin(x / 3 + i) / 10
        pd.DataFrame(dict(date=dates, open=prices, high=prices+.1, low=prices-.1,
                          close=prices, volume=2000000)).to_csv(folder / f"{code}.csv", index=False)

    app = start()
    go(app, "策略")
    app.button(key="desk_trend_example").click().run()
    check(app)
    assert app.session_state[keys.NAV] == "回测"
    assert app.session_state[keys.STRATEGY] == "trend_rotation"
    assert app.session_state[keys.OFFLINE]
    assert not archive.history()[0]
    app.button(key=keys.RUN).click().run()
    check(app)
    outcome = app.session_state[keys.OUTCOME][0]
    assert outcome.ok and outcome.spec == spec
    orders = outcome.result.orders
    assert pd.Timestamp(orders.iloc[0].submitted) == outcome.result.start
    assert (pd.to_datetime(orders.date) > pd.to_datetime(orders.submitted)).all()
    go(app, "总览")
    assert app.get("plotly_chart")
    app = start()
    app.button(key=keys.CONTINUE).click().run()
    check(app)
    assert app.session_state[keys.STRATEGY] == "trend_rotation"
    assert app.number_input(key=keys.param_key("trend_rotation", "slots")).value == 2
    app.segmented_control(key=keys.MODE).set_value(presets.MODE_SWEEP).run()
    app.text_input(key=keys.sweep_values_key("lookback")).set_value("40,60")
    app.text_input(key=keys.sweep_values_key("slots")).set_value("2")
    app.button(key=keys.RUN).click().run()
    check(app)
    scan = app.session_state[keys.SWEEP_RESULT]
    assert scan.shape == (2, 1) and scan.n_failed == 0
    assert scan.cells[1].outcome.metrics["total_return"] == pytest.approx(outcome.result.total_return)
    assert not paper.DEFAULT_ACCOUNT_PATH.exists()
