"""多 ETF 研究可以从本地表恢复，不自动联网或运行。"""
import json

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from quant.ui import allocation_study as study


def _page():
    from quant.ui import allocation_panel
    allocation_panel.render_validation()


def _records():
    dates = pd.bdate_range("2025-03-03", periods=3)
    return {
        "settings": pd.DataFrame([dict(dict.fromkeys(study.CODES, .15), train=252, test=63,
                                       capital=100000., lag=3, slippage=2, candidates=24)]),
        "comparison": pd.DataFrame([dict(方案=study.DYNAMIC, 累计收益=.01, 最大回撤=-.02,
                                         夏普=1., 平均仓位=.48, 成交=10, 成本=150.)]),
        "nav": pd.DataFrame({"date": dates, study.DYNAMIC: [1., .98, 1.01]}),
        "weights": pd.DataFrame([dict(dict.fromkeys(study.CODES, .1), 现金=.5)]),
        "folds": pd.DataFrame([dict(test_start=dates[0], test_end=dates[-1], qualified=2,
                                    days=20, count=2, vol_pct=16, test_return=.01, test_drawdown=-.02)]),
    }


def test_read_run_and_reject_overweight(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "ROOT", tmp_path)
    study.save(_records(), tmp_path / "primary")
    calls = []

    def run(weights, **kwargs):
        calls.append((weights, kwargs["capital"], len(kwargs["candidates"])))
        return _records()

    monkeypatch.setattr(study, "compare", run)
    app = AppTest.from_function(_page, default_timeout=30).run()

    assert not app.exception and not app.error
    assert app.selectbox(key="alloc_cached_run").value == "主验证"
    assert not app.checkbox[0].value
    assert not calls and app.number_input[0].value == 15
    assert app.dataframe[0].value["累计收益"].iloc[0] == .01
    app.number_input[0].set_value(100.)
    app.button[0].click().run()
    assert not calls and app.warning
    app.number_input[0].set_value(11.)
    app.checkbox[0].set_value(True)
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert calls == [((.11, .15, .15, .15, .15), 100000., 36)]
    assert len(list((tmp_path / "history").glob("*/settings.csv"))) == 1
    assert app.selectbox(key="alloc_cached_run").value.startswith("自定义")
    app.run()
    assert len(calls) == 1


@pytest.mark.parametrize("has_primary", [True, False])
def test_default_uses_primary_before_expanded_or_custom(tmp_path, monkeypatch, has_primary):
    monkeypatch.setattr(study, "ROOT", tmp_path)
    other = _records()
    other["settings"]["candidates"] = 36
    study.save(other, tmp_path / "expanded")
    study.save(other, tmp_path / "history" / "latest")
    if has_primary:
        study.save(_records(), tmp_path / "primary")
    else:
        (tmp_path / "holdings.json").write_text(json.dumps(dict.fromkeys(study.CODES, 10)))
    calls = []

    def compare(weights, **kwargs):
        calls.append((weights, kwargs["candidates"]))
        return _records()

    monkeypatch.setattr(study, "compare", compare)
    app = AppTest.from_function(_page, default_timeout=30).run()
    assert not app.exception and not calls
    assert app.selectbox(key="alloc_cached_run").value == "主验证"
    assert not app.checkbox[0].value
    assert bool(app.dataframe) == has_primary
    assert app.number_input[0].value == (15 if has_primary else 10)
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert calls == [((.15 if has_primary else .10,) * 5, study.GRID)]
    assert len(study.GRID) == 24
    assert app.selectbox(key="alloc_cached_run").value.startswith("自定义")
    fresh = AppTest.from_function(_page, default_timeout=30).run()
    assert fresh.selectbox(key="alloc_cached_run").value == "主验证"
    assert not fresh.checkbox[0].value and len(calls) == 1


def test_expanded_cache_cannot_impersonate_primary(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "ROOT", tmp_path)
    expanded = _records()
    expanded["settings"]["candidates"] = 36
    study.save(expanded, tmp_path / "primary")
    study.save(expanded, tmp_path / "expanded")
    app = AppTest.from_function(_page, default_timeout=30).run()
    assert not app.exception and not app.dataframe
    assert any("主验证缓存的参数不匹配" in w.value for w in app.warning)
    assert not app.checkbox[0].value
    app.selectbox(key="alloc_cached_run").select("探索 · 加入 24% 波动目标").run()
    assert app.checkbox[0].value and app.dataframe
    app.selectbox(key="alloc_cached_run").select("主验证").run()
    assert not app.checkbox[0].value and not app.dataframe
