"""策略参数 schema 的测试。

这一层存在的唯一理由是：`weights` 这**一个键**在四个策略里有两种完全不同的
目标类型（`buy_and_hold` 要会归一化的 dict，`diversification` 要顺序即语义的
list，`momentum` 根本没有）。所以断言的重点全在"翻译出来的**类型和顺序**对不对"，
而不在"控件渲染得漂不漂亮"。
"""

from __future__ import annotations

import pytest

from quant.data.instrument import AssetClass, Instrument
from quant.strategy.periodic_rebalance import CYCLES
from quant.strategy.registry import available, build
from quant.ui.presets import (
    COST_PRESETS,
    DEFAULT_BENCHMARK,
    FILL_MODES,
    REAL_CODE_PRESETS,
    cost_model_for,
)
from quant.ui.schema import (
    CYCLE_CHOICES,
    PARAM_SPECS,
    Kind,
    default_params,
    default_spec,
    default_ui,
    spec_from_ui,
    validate_params,
)

CODES = ["AAA", "BBB", "CCC"]


class TestCoverage:

    def test_every_registered_strategy_has_a_schema(self):
        """注册表与 schema 不能各说各话。

        新增一个策略却忘了加 schema 时，界面会渲染出一个没有任何参数
        可调的卡片——而 `validate_params` 会明确报"schema 缺失，属于框架 bug"。
        这条测试让它在 CI 里就先红。
        """
        assert set(available()) - set(PARAM_SPECS) == set()

    def test_schema_has_no_strategies_that_do_not_exist(self):
        assert set(PARAM_SPECS) - set(available()) == set()

    @pytest.mark.parametrize("name", sorted(PARAM_SPECS))
    def test_default_spec_is_accepted_by_the_real_constructor(self, name):
        """默认值必须能通过**真实构造函数**的校验。

        这一条同时钉住四件事：默认值合法（`momentum` 的 `days>=2`、
        `diversification` 的权重和 `<=1`）、翻译出来的类型正确
        （dict 还是 list）、没有多传参数（`cycle` 传给 `buy_and_hold`
        会被 `build()` 包成 `ConfigError`）、以及标的被正确带上。
        """
        codes = ["159655"] if name in ("vix_sp500", "vix_threshold", "vix_extreme", "vix_balanced") else CODES
        strategy = build(default_spec(name, codes))
        assert strategy.codes == tuple(codes)


class TestWeightsTranslation:
    """`weights` 一键两义——本模块全部设计的理由。"""

    def test_buy_and_hold_gets_a_dict_keyed_by_code(self):
        params = default_params("buy_and_hold", CODES)
        assert isinstance(params["weights"], dict)
        assert set(params["weights"]) == set(CODES)

    def test_diversification_gets_a_ordered_list(self):
        params = default_params("diversification", CODES)
        assert isinstance(params["weights"], list)
        assert len(params["weights"]) == len(CODES)

    def test_momentum_has_no_weights_at_all(self):
        """`MomentumStrategy.__init__` 不接受 weights，传了会被 build() 拒绝。"""
        assert "weights" not in default_params("momentum", CODES)

    def test_buy_and_hold_defaults_sum_to_the_code_count_not_to_one(self):
        """BH 会归一化，所以默认 1.0/只是合法的。

        断言"和等于 1"看起来更整齐，但那是**错的**——它会把
        `BuyAndHold` 的归一化行为在界面层预先做掉，用户填 1/1/1 与
        填 0.33×3 就不再等价了。
        """
        params = default_params("buy_and_hold", CODES)
        assert sum(params["weights"].values()) == pytest.approx(len(CODES))

    def test_diversification_defaults_sum_to_exactly_one(self):
        """DIV **不归一化**，默认全填 1 会因为和 > 1 一打开界面就报错。"""
        params = default_params("diversification", CODES)
        assert sum(params["weights"]) == pytest.approx(1.0)

    def test_diversification_weights_follow_the_code_order(self):
        """★ 顺序即语义。任何"按值排序"的规范化都会静默换掉标的的权重。"""
        spec = {
            "name": "diversification",
            "codes": ["AAA", "BBB"],
            "weights": [1.0, 0.0],
            "cycle": "monthly",
        }
        strategy = build(spec)
        assert strategy.weights == {"AAA": 1.0, "BBB": 0.0}

        reversed_spec = {**spec, "codes": ["BBB", "AAA"]}
        assert build(reversed_spec).weights == {"BBB": 1.0, "AAA": 0.0}

    def test_missing_codes_are_filled_in_with_zero(self):
        """用户刚加了一个标的、还没来得及填权重时，界面状态里没有这个键。

        `BuyAndHold._normalize` 对缺失标的直接抛
        `ValueError("这些标的没有给权重")`，所以翻译时必须补齐。
        """
        spec = next(s for s in PARAM_SPECS["buy_and_hold"] if s.key == "weights")
        assert spec.to_spec({"AAA": 1.0}, ["AAA", "BBB"]) == {"AAA": 1.0, "BBB": 0.0}


class TestValidation:

    def test_diversification_rejects_a_total_above_one(self):
        errors = validate_params(
            "diversification", {"weights": {"AAA": 5.0}, "cycle": "monthly"}, ["AAA"]
        )
        assert len(errors) == 1
        assert "超过 100%" in errors[0]
        assert "留作现金" in errors[0]   # 提示要说清楚正确的做法

    def test_diversification_allows_a_total_below_one(self):
        """和小于 1 是**合法**的：差额自动留作现金。"""
        assert validate_params(
            "diversification", {"weights": {"AAA": 0.6}, "cycle": "monthly"}, ["AAA"]
        ) == []

    def test_buy_and_hold_does_not_object_to_a_total_other_than_one(self):
        """刻意**不**校验和是否为 1：BH 自己归一化，1/1/1 与 0.33×3 等价。

        在这里报错就是把合法的输入拦下来。
        """
        assert validate_params("buy_and_hold", {"weights": {"AAA": 3.0}}, ["AAA"]) == []

    def test_buy_and_hold_rejects_an_all_zero_portfolio(self):
        errors = validate_params("buy_and_hold", {"weights": {"AAA": 0.0}}, ["AAA"])
        assert errors and "必须为正" in errors[0]

    def test_negative_weights_are_rejected(self):
        for name in ("buy_and_hold", "diversification"):
            errors = validate_params(
                name, {"weights": {"AAA": -0.1}, "cycle": "monthly"}, ["AAA"]
            )
            assert errors and "不能为负" in errors[0]

    def test_momentum_rejects_a_lookback_below_two(self):
        errors = validate_params(
            "momentum",
            {"days": 1, "cycle": "daily", "hold_cash_when_negative": True},
            ["AAA"],
        )
        assert errors and "至少 2" in errors[0]

    def test_no_codes_is_an_error(self):
        assert validate_params("momentum", {"days": 20}, []) != []

    def test_unknown_strategy_is_reported_as_a_framework_bug(self):
        errors = validate_params("no_such_strategy", {}, ["AAA"])
        assert errors and "框架 bug" in errors[0]

    def test_clean_defaults_produce_no_errors(self):
        for name in sorted(PARAM_SPECS):
            assert validate_params(name, default_ui(name, CODES), CODES) == []

    def test_validate_wants_raw_ui_values_not_translated_ones(self):
        """★ 抓一个真实的混淆：`validate_params` 收的是**界面原始值**。

        界面原始值里的 weights 永远是 `dict[code, float]`，两种 Kind 都一样；
        分叉只发生在 `to_spec`。把**翻译后**的值（DIV 的 weights 是 list）
        传进来是错的，而且错得很安静——`list.get` 不存在，报出来的
        AttributeError 会从内层函数里冒出来，看不出是哪一步用错了形状。

        这条断言那个明确的中文报错还在。
        """
        translated = default_params("diversification", CODES)   # weights 是 list
        assert isinstance(translated["weights"], list)

        with pytest.raises(TypeError, match="界面原始值应当是 dict"):
            validate_params("diversification", translated, CODES)

    def test_translated_params_preserve_inputs_and_include_fixed_risk(self):
        """仅 weights 转换形状。命名策略还需保存不可编辑的风险设置。"""
        targets = {"momentum_growth": 20, "momentum_stable": 16}
        thresholds = {"vix_extreme": (36, 14), "vix_balanced": (30, 15)}
        for name in sorted(PARAM_SPECS):
            ui = default_ui(name, CODES)
            params = default_params(name, CODES)
            fixed = {}
            if name in targets:
                fixed = dict(target_vol_pct=targets[name], market_filter=True, weak_cap_pct=40)
            if name in thresholds:
                buy, sell = thresholds[name]
                assert ui == dict(buy_threshold=buy, sell_threshold=sell)
            if fixed:
                assert set(ui).isdisjoint(fixed), name
                assert {key: params[key] for key in fixed} == fixed, name
            assert set(ui) | set(fixed) == set(params), name
            for key in ui:
                if key == "weights":
                    continue
                assert ui[key] == params[key], (name, key)

    def test_raw_ui_weights_is_always_a_dict(self):
        for name in sorted(PARAM_SPECS):
            ui = default_ui(name, CODES)
            if "weights" in ui:
                assert isinstance(ui["weights"], dict), name
                assert set(ui["weights"]) == set(CODES), name

    def test_params_from_ui_excludes_the_framework_fields(self):
        """★ `RunSpec.params` **不接受** `name`/`codes`——塞进去会被
        `__post_init__` 拒绝，而那两个键正是 `spec_from_ui` 会加上的。

        界面层需要的是"正好那一部分参数"，所以它有独立的函数，
        而不是让调用方自己 filter——那种写法把这条约束抄了两份。
        """
        from quant.ui.schema import params_from_ui

        params = params_from_ui("diversification", default_ui("diversification", CODES), CODES)
        assert "name" not in params and "codes" not in params
        assert set(params) == {"weights", "cycle"}

    def test_default_params_is_params_from_ui_of_the_defaults(self):
        """两者必须等价——它们只是"默认值从哪来"不同。"""
        from quant.ui.schema import params_from_ui

        for name in sorted(PARAM_SPECS):
            assert default_params(name, CODES) == \
                params_from_ui(name, default_ui(name, CODES), CODES), name

    def test_spec_from_ui_matches_default_spec(self):
        """界面上原样点"运行"（不改任何控件）应当等价于默认配置。"""
        for name in sorted(PARAM_SPECS):
            assert spec_from_ui(name, default_ui(name, CODES), CODES) == \
                default_spec(name, CODES), name


class TestCycles:

    def test_cycle_choices_cover_exactly_the_supported_cycles(self):
        """显示名 → 真实值的映射必须和 `CYCLES` 完全一致。

        两处清单各改各的，是这类"下拉框里少了一个选项"问题的标准来源。
        """
        assert set(CYCLE_CHOICES.values()) == set(CYCLES) | {None}

    def test_every_cycle_param_defaults_to_a_valid_choice(self):
        for name, specs in PARAM_SPECS.items():
            for spec in specs:
                if spec.kind is Kind.CYCLE:
                    assert spec.default in CYCLE_CHOICES.values(), name

    def test_cycle_labels_are_unique(self):
        assert len(CYCLE_CHOICES) == len(set(CYCLE_CHOICES))


class TestPresets:

    def test_every_preset_code_is_recognisable_as_something(self):
        """预设里不能出现 `Instrument` 判不出类型的字符串。

        预设的作用之一就是让用户**看见**标的类型怎么影响成本与 T+1/T+0；
        放一个 `UNKNOWN` 进去，那行说明就失去意义了。
        """
        for code in REAL_CODE_PRESETS:
            assert Instrument.from_code(code).asset_class is not AssetClass.UNKNOWN, code

    def test_default_benchmark_is_not_a_tradable_preset(self):
        """★ 基准不能同时是策略交易的标的——引擎会抛 `ConfigError`。

        如果候选清单允许用户选出这个组合，界面上就会有一个必然失败的选项。
        （原先还有一条 `BENCHMARK_PRESETS` ∩ `CODE_PRESETS` 为空，那条随
        「基准候选清单」一起删了——现在只有一个默认基准，这一条就够。）
        """
        assert DEFAULT_BENCHMARK not in REAL_CODE_PRESETS

    def test_the_two_cost_presets_are_actually_different(self):
        """两个成本预设必须真的不一样。

        这条看着像废话，但它挡的是一件真事：如果 `cost_model_for` 把两个
        键都映射到同一个模型（比如忘了 `zero` 分支），界面上的开关会变成
        一个纯粹的装饰——来回切没有任何变化，而且不会有任何报错。
        """
        realistic = cost_model_for("realistic")
        zero = cost_model_for("zero")

        assert realistic.slippage_bps > 0
        assert realistic.commission_rate > 0
        assert zero.slippage_bps == 0
        assert zero.commission_rate == 0
        assert zero.stamp_duty_rate == 0
        assert zero.transfer_fee_rate == 0
        assert zero != realistic

    def test_zero_cost_also_removes_the_lot_size_constraint(self):
        """`ZERO_COST` 把 `lot_size` 设成 1，`LEGACY_COST` 保持 100。

        "整手"是会拒单的，所以零成本的对账口径下必须连它一起关掉，
        否则新旧对账会被一堆"不足一手"的拒单污染。
        """
        assert cost_model_for("zero").lot_size == 1

    def test_realistic_preset_is_the_engine_default(self):
        """`CostModel()` 本身就是"真实成本"——没有另一个叫 DEFAULT 的常量。
        如果哪天有人给它加了必填参数，这条会红。"""
        assert cost_model_for("realistic") == type(cost_model_for("realistic"))()

    def test_unknown_cost_preset_is_rejected(self):
        """★ 未知预设必须**炸**，不能默默退回真实成本。

        原来那版写的是 `if preset == "zero": ... else: return CostModel()`——
        也就是"不认识的一律当 realistic"。失败方式很难发现：一个拼错的键
        会静静地拿到真实成本，而调用方以为自己选了别的。回测照跑、有结果、
        数字看着合理，只是和以为的配置不是一回事。
        """
        with pytest.raises(KeyError, match="nonsense"):
            cost_model_for("nonsense")

    def test_every_cost_preset_is_constructible(self):
        """清单和工厂不能各说各话：列在下拉框里的每一个都要能造出来。"""
        for preset in COST_PRESETS:
            assert cost_model_for(preset) is not None

    def test_the_ui_fill_modes_are_all_supported_by_the_engine(self):
        """★ 界面能选的成交模式，引擎必须都认。

        两处清单是分开维护的（`presets.FILL_MODES` 管显示文案、
        `engine._FILL_MODES` 管执行）。如果界面多出一个引擎不认的键，
        用户选中它就会在**运行**阶段炸——而不是在选的时候。
        """
        from quant.backtest.engine import _FILL_MODES

        assert set(FILL_MODES) <= set(_FILL_MODES)

    def test_legacy_fill_mode_warns_about_lookahead_in_its_label(self):
        """`legacy` 复刻的是前视偏差，它的文案必须说清楚这件事。

        这条文案是用户在**点之前**唯一能看到的警告。
        """
        assert "前视偏差" in FILL_MODES["legacy"]
