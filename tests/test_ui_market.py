"""行情页取数层。**全部不依赖 streamlit。**

真正的保证在这里，不在 `test_ui_app.py`（那个文件模块级 `importorskip`，装不上
streamlit 时整份跳过）。

## 这个文件防的是什么

行情页有四格，而**四格同时画出来**这件事本身就是风险来源：一格出事不能带走
另外三格。所以这里成对地钉住"接住"和"不接住"的边界：

* 通道说不清（`NoDataError` / `DataSourceUnavailable` / 区间不合法）→ 变成
  一句话，另外三格照画；
* **框架自己的 bug**（`RuntimeError` 之类）→ 照旧往外抛。宽 catch 的代价是
  把**代码错误**说成**数据问题**（`docs/semantics.md`："不许把猜测写成事实"），
  这条断言就是那条规矩在本页的落点。

## 数据从哪来

`_FakeSource` 是**内存里的假通道**，按代码给不同的 frame。它只实现
`get_bars` 一个方法——`market.build` 要的就是这一个，多实现一分就是在测
没写的东西。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.data.sources.web_source import is_quote_code
from quant.exceptions import DataError, NoDataError
from quant.report.figures import BOLL_COLORS, MA_COLORS
from quant.ui import market
from quant.ui.presets import (
    MARKET_FQTS,
    MARKET_PANELS,
    OVERLAY_BOLL,
    OVERLAY_DEFAULT,
    OVERLAYS,
    MarketPanel,
    MarketPeriod,
)

#: 最新一个"已收盘交易日"。**写死**，不取 `latest_closed_session()`——那会让
#: 断言随运行日期变（跨一次长假就红一次，而且是假红）。
AS_OF = "2026-09-16"


def _frame(n: int = 30, start: str = "2026-08-01",
           *, end: str | None = None) -> pd.DataFrame:
    """`n` 根日线。给了 `end` 就从末尾往前数——"最后一根落在某一天"这类
    断言（默认视野是从最后一根往回推的）需要它，而只给 `start` 是数不准的：
    中间夹着多少休市日得自己算。"""
    index = (pd.bdate_range(end=end, periods=n) if end is not None
             else pd.bdate_range(start, periods=n))
    close = np.linspace(100.0, 130.0, n)
    return pd.DataFrame(
        {"open": close, "high": close + 1.0, "low": close - 1.0,
         "close": close + 0.5, "volume": np.full(n, 1e6)},
        index=index,
    )


class _FakeSource:
    """只认 `get_bars` 的假通道。记录每次请求，供"问的是哪个口径"用。"""

    name = "fake"

    def __init__(self, frames: dict[str, pd.DataFrame] | None = None,
                 boom: Exception | None = None,
                 no_fq: set[str] | None = None) -> None:
        self.frames = frames if frames is not None else {}
        self.boom = boom
        #: 这些标的**没有复权序列**：`fqt != 0` 抛 `NoDataError`。腾讯对
        #:   `sh513520` / 指数就是这么回的（有行情，但没有 `qfqday`）。
        self.no_fq = set(no_fq or ())
        self.calls: list[tuple[str, int]] = []

    def get_bars(self, code, start=None, end=None, freq="d", fqt=1):
        self.calls.append((code, int(fqt)))
        if self.boom is not None:
            raise self.boom
        if int(fqt) != 0 and code in self.no_fq:
            raise NoDataError(f"腾讯通道**有** {code} 的行情，但**没有它的前复权序列**")
        if code not in self.frames:
            raise NoDataError(f"通道在 {start}~{end} 没有 {code} 的行情")
        return self.frames[code]


def _panel(title: str) -> MarketPanel:
    return next(p for p in MARKET_PANELS if p.title == title)


# --------------------------------------------------------------------------- 区间

class TestTheWindow:
    def test_it_is_a_year_ending_at_as_of(self):
        start, end = market.window(AS_OF)
        assert end == pd.Timestamp(AS_OF)
        assert (end - start).days == 365

    def test_the_end_is_the_as_of_it_was_given_not_today(self):
        """★ `as_of` 是**参数**，不是"今天"。

        取"今天"的话这个函数就没法测了：断言会随运行日期变。而且调用方传的是
        `latest_closed_session()`——最近一个**已收盘**的交易日，周末和长假里
        它不等于今天，也不该等于。
        """
        start, end = market.window("2024-01-05")
        assert end == pd.Timestamp("2024-01-05")
        assert start == pd.Timestamp("2023-01-05")
        # ★ 往回**一年**，不是"往回 365 天"：这一档跨过了 2024-02-29，
        #   365 天会落到 2023-03-02，而"一年前"是 2023-03-01（366 天）。
        #   方向上**多给一天**——少给才是问题（少一段就是图上少一截，不报错）。
        assert market.window("2024-03-01")[0] == pd.Timestamp("2023-03-01")
        assert market.window("2024-03-01")[0] != \
            pd.Timestamp("2024-03-01") - pd.Timedelta(days=365)

    def test_it_gives_more_than_a_trading_year(self):
        """★ 按**自然日**推 365 天，所以比 250 个交易日**多**。

        少给才是问题：少一段就是图上少一截，而且不会报错。多出来的由通道
        自己裁（`_clamp_range`）。
        """
        start, end = market.window(AS_OF)
        assert (end - start).days == 365 > 250


# --------------------------------------------------------------------------- 周期


class TestThePeriods:
    """「周期」那一排标签：日K / 周K / 月K / 年K，以及每一档往回取多久。

    ★ 页面上第一档是「日K」，所以默认那一档必须**恰好**是 `window()` 的
      默认值——两处各写一个"日K"，改一处忘另一处就会出现"打开时是日K、
      那一排里高亮的是周K"。
    ★ 2026-09-18 标签从「日线 / 周线 / 月线 / 年线」改成「日K / 周K / 月K /
      年K」（照东财），**它同时是 `session_state` 里的值**——所以这个文件里
      那些 `period_of(...)` 的字面量也必须一起改，只改一处就是"按标签找不到
      周期"，当场 `KeyError`。
    """

    def test_the_default_is_the_first_offered_period(self):
        from quant.ui.presets import MARKET_PERIOD_DEFAULT, MARKET_PERIODS

        assert MARKET_PERIODS[0].label == MARKET_PERIOD_DEFAULT
        assert market.DEFAULT_PERIOD is MARKET_PERIODS[0]
        assert market.window(AS_OF) == market.window(AS_OF, market.DEFAULT_PERIOD)

    def test_the_four_periods_are_what_the_tab_row_shows(self):
        from quant.ui.presets import MARKET_PERIODS

        assert [p.label for p in MARKET_PERIODS] == ["日K", "周K", "月K", "年K"]
        assert [p.rule for p in MARKET_PERIODS] == [None, "W-FRI", "ME", "YE"]

    def test_the_day_period_is_not_a_no_op_resample(self):
        """★ 日线那一档的 `rule` 是 `None`，**不是** `"D"`。

        写 `"D"` 也能跑，但那会多走一趟重采样、还会把 index 换成一张新的
        （丢掉 `freq` 属性），而"日线不动"本来就是最简单也最该保持的样子。
        """
        from quant.ui.presets import MARKET_PERIODS

        assert MARKET_PERIODS[0].rule is None
        frame = _frame(n=5)
        assert market.resample(frame, MARKET_PERIODS[0]) is frame

    def test_the_month_and_year_rules_are_the_ones_pandas_3_still_wants(self):
        """★ 必须是 `ME` / `YE`，**不是** `M` / `Y`。

        `"M"` 在 pandas 3 里被 `FutureWarning` 换掉了（`"Y"` 同理）；这个仓库
        的 `filterwarnings` 把 `quant` 自己发出的 FutureWarning 直接判成失败，
        所以写成 `"M"` 会在某次跑测试时突然红——而它究竟什么时候红取决于
        pandas 版本，不是取决于这段代码。这里直接把名字钉住，那就不用猜了。
        """
        from quant.ui.presets import MARKET_PERIODS

        rules = {p.rule for p in MARKET_PERIODS}
        assert "M" not in rules and "Y" not in rules, "pandas 3 里要用 ME / YE"
        assert {"ME", "YE"} <= rules

    def test_it_asks_for_years_not_a_fixed_number_of_days(self):
        """★ 往回两年不是 730 天：跨过闰年时 `DateOffset` 会多给一天。

        写成 730 天的话，从 2024-03-01 往回会落在 2022-03-02（少一天），
        而没人会去核这件事——少给才是问题（少一段就是图上少一截，不报错）。
        """
        two_years = MarketPeriod("两年", None, 2, 3)
        start, _ = market.window("2024-03-01", two_years)
        assert start == pd.Timestamp("2022-03-01")
        assert start != pd.Timestamp("2024-03-01") - pd.Timedelta(days=730)

    def test_the_longer_the_period_the_further_back_it_looks(self):
        """★ 周期越长取得越久——不然切到年线就只剩一根，切到周线是一大片。

        这条钉的是"每个周期图上都有差不多的**根数**"：1 年日线 ≈ 244 根、
        5 年周线 ≈ 260 根、10 年月线 ≈ 120 根。单调递增就够了，精确值
        （`lookback_years`）是给人调的表。
        """
        from quant.ui.presets import MARKET_PERIODS

        years = [p.lookback_years for p in MARKET_PERIODS]
        assert years == sorted(years) and len(set(years)) == len(years)
        for period in MARKET_PERIODS:
            start, end = market.window(AS_OF, period)
            assert start == pd.Timestamp(AS_OF) - pd.DateOffset(years=period.lookback_years)

    def test_every_period_looks_back_far_enough_for_its_view_and_its_ma(self):
        """★ 取得比看的**多一截**：默认视野之外还要够 MA20 的预热。

        取得刚刚好（"我看到六十根，就取六十根"）的话，视野里能看到多少根、
        均线开头就有多少根是空的——MA20 要 20 根预热。这条把"取多少"和
        "看多少"**绑在一起**，而不是让两张表各写一个数、等着哪天对不上。

        ★ 年线那一档**故意不在这个断言里**：它取到的是通道能给的上限（20 年
          ≈ 20 根年线），20 根里再扣掉 20 根预热，MA20 就只剩一个点。这是
          "通道只有这么多年"的直接后果，不是取值取错了——`short_note` 那边
          也一样：够不着就说出来，不假装够得着。
        """
        from quant.ui.presets import MARKET_PERIODS

        #: 一个交易日历年大约多少根日线 / 周线 / 月线。
        per_year = {None: 244, "W-FRI": 52, "ME": 12}
        for period in MARKET_PERIODS:
            if period.rule not in per_year:
                continue
            have = period.lookback_years * per_year[period.rule]
            view = {None: 61, "W-FRI": 65, "ME": 63}[period.rule]
            # 最长的那根均线（`market.MA_WINDOWS` = 浏览页那张表）。
            need = view + max(market.MA_WINDOWS)
            assert have >= need, \
                (f"{period.label}取 {have} 根，而看要 {view} + 预热 {max(market.MA_WINDOWS)}")

    def test_the_year_period_asks_for_more_than_the_fallback_can_give(self):
        """★ 年线那一档**明知**超过回退链里那两条通道，这是有意的。

        `web_source.py` 顶部那张表：新浪一条最多 1023 根日线（≈4 年），腾讯
        美股 640 根（≈2.5 年）。年线要"能画多久画多久"，所以它必然够不着
        ——够不着**不等于不能说**：那一截由 `market.short_note` 在图下面讲
        明白（实测：上证指数 20 年拿得到 4861 根，道琼斯 3 年就只剩 641 根）。
        ★ 换句话说不许静默：这条断言存在的意义是"当初知道自己在超出"。
        """
        from quant.ui.presets import MARKET_PERIODS

        year = next(p for p in MARKET_PERIODS if p.rule == "YE")
        assert year.lookback_years * 244 > 1023

    def test_an_unknown_period_is_an_error_not_a_fallback(self):
        """★ 不认识的标签**抛**，不回退到日线。

        回退的话会画出一张**频率不对**的图，而图上没有任何东西说明它不对
        ——横轴还是那根横轴，蜡烛还是那么几根，看着完全正常。
        """
        with pytest.raises(ValueError, match="没有这个周期"):
            market.period_of("季线")

    def test_every_period_gets_a_comparable_number_of_bars(self):
        """★ 四种周期打开时，图上的**密度**是接近的（都约 60 根）。

        这是 `view_months` 那张表存在的理由：日线三个月、周线十五个月、
        月线六十三个月，折成各自的根数差不多。★ 年线那一档故意给到超过任何
        通道能提供的长度，于是它落到 `view_window` 的夹取上、变成"全部画出来"
        ——不需要为它写一个"全部"的特例。
        """
        from quant.ui.presets import MARKET_PERIODS

        #: 一个"三个月"里各有几根：日线 ≈ 61 个交易日、周线 ≈ 13 周、月线 = 3 个月。
        #: ★ 日线那份是 `1 年 ≈ 244 根` 折算来的，三个都是粗略值——这条断言要的
        #:   是"量级一致"，不是精确根数。
        per_three_months = {None: 61, "W-FRI": 13, "ME": 3}
        day_months = market.period_of("日K").view_months

        for period in MARKET_PERIODS:
            if period.rule == "YE":
                assert period.view_months >= 12 * 20, "年线那一档该长到夹在数据第一根上"
                continue
            shown = per_three_months[period.rule] * (period.view_months / day_months)
            assert 40 <= shown <= 80, f"{period.label} 打开时是 {shown:.0f} 根"


class TestTheResampling:
    """日线 → 该周期的 K 线。**本地合并**，不去调通道的周月线接口。"""

    def test_the_bars_are_merged_the_usual_way(self):
        """手算：周一到周三三根日线 → 一根周线。

        开=第一根的开、高=最高的高、低=最低的低、收=最后一根的收、量=三天之和。
        """
        frame = pd.DataFrame(
            {"open": [10.0, 11.0, 12.0], "high": [11.0, 12.0, 13.0],
             "low": [9.0, 10.0, 11.0], "close": [10.5, 11.5, 12.5],
             "volume": [100.0, 200.0, 300.0]},
            index=pd.bdate_range("2026-09-14", periods=3),      # 周一到周三
        )
        bars = market.resample(frame, market.period_of("周K"))
        assert len(bars) == 1
        bar = bars.iloc[0]
        assert (bar["open"], bar["high"], bar["low"], bar["close"]) == \
            (10.0, 13.0, 9.0, 12.5)
        assert bar["volume"] == 600.0

    def test_a_week_with_no_trading_at_all_is_not_a_bar(self):
        """★ 整周休市（春节）**不产生一根幽灵蜡烛**。

        这是这个函数里最容易写错的一处：`sum()` 对"这一段一根 K 线都没有"
        的 bin 返回的是 **0.0 而不是 NaN**（pandas 的 `min_count` 缺省是 0），
        所以 `dropna(how="all")` 会看着 volume 非空、把这一行留下——图上于是
        多出一根开高低收全是 NaN、成交量 0 的蜡烛，而那看起来就是一根
        "跌到底"的蜡烛。判据只能是 `close`。
        """
        #: 2026-02-16 那一周整周休市（春节），前后各有行情。
        index = pd.DatetimeIndex(["2026-02-09", "2026-02-10",
                                  "2026-02-23", "2026-02-24"])
        frame = pd.DataFrame(
            {"open": [10.0, 11.0, 12.0, 13.0], "high": [11.0, 12.0, 13.0, 14.0],
             "low": [9.0, 10.0, 11.0, 12.0], "close": [10.5, 11.5, 12.5, 13.5],
             "volume": [100.0, 200.0, 300.0, 400.0]},
            index=index,
        )
        bars = market.resample(frame, market.period_of("周K"))
        assert len(bars) == 2, "休市那一周不该变成一根蜡烛"
        assert bars["close"].notna().all()

    def test_the_axis_takes_the_last_real_day_of_each_bar(self):
        """★ 横轴刻度是**这一格里最后一根真实行情的那天**，不是区间的末尾。

        两者在走完的周期上一样，但**最后一格不一样**：`W-FRI` / `ME` / `YE`
        的标签是这一段区间的末尾，而当前这一周 / 月 / 年还没走完——标签会落在
        **未来**（今天是周三，标签是这周五），图上于是出现一根画在"今天右边"
        的蜡烛，横轴也白白多出一截。
        """
        frame = _frame(n=3, start="2026-09-14")          # 周一到周三
        bars = market.resample(frame, market.period_of("周K"))
        assert bars.index[0] == pd.Timestamp(frame.index[-1]) == pd.Timestamp("2026-09-16")
        # 而 pandas 自己给的标签是那一周的周五，落在数据**后面**。
        assert bars.index[0] != pd.Timestamp("2026-09-18")

    def test_the_unfinished_bar_is_kept(self):
        """★ 当前这一根**故意不剔除**：收盘价就是最新价、量是"至今为止"的和。

        剔掉它 = 图上看不到今天，那比"最后一根的量看着小"糟得多。
        """
        frame = _frame(n=3, start="2026-09-14")
        bars = market.resample(frame, market.period_of("年K"))
        assert len(bars) == 1
        assert bars["close"].iloc[-1] == frame["close"].iloc[-1]

    def test_a_weekly_bar_never_holds_more_than_its_own_week(self):
        """一周一根：五周的行情合出来就是五根，不是一根。"""
        frame = _frame(n=25, start="2026-07-06")         # 五个完整自然周
        assert len(market.resample(frame, market.period_of("周K"))) == 5
        assert len(market.resample(frame, market.period_of("月K"))) == 2


class TestTheDefaultView:
    """打开时先显示哪一段。**取多少 ≠ 先看多少**——这是两件事，别合并。

    ★ 长度跟着**周期**走：日线三个月、周线十五个月、月线六十三个月，都是
      约 60 根（见 `TestThePeriods.test_every_period_gets_a_comparable_number_of_bars`）。
    """

    def test_it_shows_the_last_three_months(self):
        frame = _frame(n=200, start="2026-01-02")
        start, end = market.view_window(frame)
        assert end == pd.Timestamp(frame.index[-1])
        assert start == end - pd.DateOffset(months=3)
        assert (end - start).days < 365, \
            "默认视野必须比取到的区间窄，否则「缩放」没有东西可缩"

    def test_the_length_follows_the_period(self):
        """★ 换了周期，**打开时显示的那一段跟着换**。

        不换的话：月线上"最近三个月"= 三根蜡烛，而年线上 = 一根——同一个
        `DateOffset(months=3)` 在四种周期上是四种完全不同的东西。
        ★ 年线那一档给到 20 年，比任何通道能提供的都长，于是它落到下面那条
        "夹在数据第一根上"里、变成"全部画出来"——不需要为它写一个特例。
        """
        # ★ 这个 frame 得**比周线那一档（15 个月）还长**，否则起点一路夹到
        #   第一根上，三种周期算出来是同一段——那样这条断言什么都测不出来。
        frame = _frame(n=400, start="2024-01-02")
        week = market.view_window(frame, market.period_of("周K"))
        year = market.view_window(frame, market.period_of("年K"))

        # 周线一屏是 15 个月，比日线那 3 个月**更早**开始——起点是往前推的，
        # 不是往后挪的（写反了在图上看着是"周线只显示最近三个月"）。
        assert week[0] == week[1] - pd.DateOffset(months=15)
        assert week[0] < market.view_window(frame)[0], "周线的视野该比日线更长"
        assert week[1] == year[1] == pd.Timestamp(frame.index[-1])
        assert year[0] == pd.Timestamp(frame.index[0]), "年线该落到'全部画出来'那一条上"

    def test_it_counts_months_on_the_calendar_not_in_days(self):
        """★ 三个月**不是一个固定天数**。

        页面上写着"最近 3 个月"，所以 5 月 31 日往回三个月该落在 2 月 29 日
        （闰年）或 2 月 28 日，而**不是**"减 90 天"得来的 3 月 2 日。差这两天
        没人会去核，但它是一句和事实对不上的话——和 `window()` 那条"按自然日
        推 365 天"是同一类偏差，只是方向相反。
        """
        cal = _frame(n=200, end="2024-05-31")
        start, _ = market.view_window(cal)
        assert start == pd.Timestamp("2024-02-29")
        assert start != pd.Timestamp("2024-05-31") - pd.Timedelta(days=90)

        # 非闰年同月同日：2 月只有 28 天，`DateOffset` 会夹到月末。
        plain = _frame(n=200, end="2023-05-31")
        assert market.view_window(plain)[0] == pd.Timestamp("2023-02-28")

    def test_a_short_history_starts_at_its_own_first_bar(self):
        """★ 起点**夹在数据的第一根上**。

        刚上市的标的只有两周行情，不夹的话图左边空出一大块——而图上没有
        任何东西能区分"这段时间没行情"和"这段时间没取到"。
        """
        frame = _frame(n=10, start="2026-09-01")
        start, end = market.view_window(frame)
        assert start == pd.Timestamp(frame.index[0]) > \
            end - pd.DateOffset(months=3)

    def test_the_indices_are_what_the_category_axis_takes(self):
        """★ 分类轴的 `range` 收的是**序号**，不是日期。

        plotly 的规矩：axis `type` 是 `category` 时，range 用"每个类别按
        出现的先后从 0 开始编号"的那个号。交日期进去**不报错**，只是夹出
        一个别的区间——所以这层转换得有个地方算，不能让 `views` 去猜。
        """
        frame = _frame(n=200, start="2026-01-02")
        start, _ = market.view_window(frame)
        i0, i1 = market.view_indices(frame)

        assert i1 == len(frame) - 1, "视野的右端一直是最后一根（能看到今天）"
        assert 0 < i0 < i1
        assert pd.Timestamp(frame.index[i0]) >= start, "第一根画早了"
        assert pd.Timestamp(frame.index[i0 - 1]) < start, \
            "i0 不是**第一根**落进视野的——前面还藏着一根"

    def test_a_short_history_still_starts_at_zero(self):
        """★ 起点早于第一根时 `searchsorted` 给 0——`view_window` 那条夹取

        在序号这一层**自动**成立，不用再写一遍。
        """
        frame = _frame(n=10, start="2026-09-01")
        assert market.view_indices(frame) == (0, 9)

    def test_an_empty_frame_is_not_a_view(self):
        """★ 空 frame 抛，不给一个"空的默认区间"——那会画出一张空白图，

        而空白图和"这只标的歇了三个月"在屏幕上是同一个样子（`build` 为空
        frame 专门写一句话，就是为这个）。
        """
        with pytest.raises(ValueError):
            market.view_window(_frame(n=0))
        with pytest.raises(ValueError):
            market.view_window(None)


# --------------------------------------------------------------------------- 均线


class TestTheMovingAverages:
    """均线：**窗口表、算法、配色三样都和浏览页共用同一份**。"""

    def test_it_is_the_plain_rolling_mean(self):
        """手算：`[1,2,3,4]` 的 3 根均线是 `[-, -, 2, 3]`。"""
        frame = pd.DataFrame(
            {"close": [1.0, 2.0, 3.0, 4.0]},
            index=pd.bdate_range("2026-09-01", periods=4),
        )
        series = market.moving_averages(frame, (3,))[3]
        assert series.isna().tolist() == [True, True, False, False]
        assert series.dropna().tolist() == [2.0, 3.0]

    def test_the_windows_are_the_browse_pages_windows(self):
        """★ 两张 K 线画的是**同一批**窗口——不是两份写得很像的常量。"""
        from quant.ui import browse

        assert market.MA_WINDOWS == browse.MA_WINDOWS
        assert tuple(market.moving_averages(_frame())) == browse.MA_WINDOWS

    def test_every_window_has_a_colour(self):
        """★ 行情页是 `MA_COLORS[w]` **直接下标**（不 `.get(w, 灰)`）。

        所以配色表少一个窗口就是当场 `KeyError`——这正是想要的：一根灰线
        看着像个正经图例，没有人会去查。浏览页那边找不到会退到灰，两张图
        于是画得不一样，而这里就是那个约束的落点。
        """
        assert set(market.MA_WINDOWS) <= set(MA_COLORS)

    def test_it_is_warm_where_the_default_view_starts(self):
        """★ **在取回的一整帧上算**，不是在图上显示的那一段上算。

        这是这一页唯一能探到"算错那一段"的地方：默认视野只有最后三个月，
        而 MA20 需要 20 根预热。要是先在 `view_window` 切出三个月再算，
        视野开头会有 19 个空点——图上表现为"均线从中间才开始"，**不报错**，
        看着还像是那只标的本来就该从那儿开始。
        """
        frame = _frame(n=200, start="2026-01-02")
        visible, _ = market.view_window(frame)
        assert visible > frame.index[0], "这个 frame 得比默认视野长，否则测不出来"

        for window, series in market.moving_averages(frame).items():
            shown = series.loc[frame.index >= visible]
            assert shown.notna().all(), f"MA{window} 在默认视野的第一根上就是空的"

    def test_a_window_longer_than_the_history_is_all_empty_not_an_error(self):
        """刚上市的标的 + 20 根均线：整条线是空的，而不是抛异常。

        ★ 均线画不出来是**正常**的（"这段没有可平均的东西"），和"取不到行情"
          是两件事——前者只有一根线不画，后者整格都会变成一句话。
        """
        frame = _frame(n=10, start="2026-09-01")
        assert market.moving_averages(frame, (20,))[20].isna().all()


# --------------------------------------------------------------------------- 格子顶上那两行读数


def _bars(rows, start: str = "2026-01-05") -> pd.DataFrame:
    """`[(开, 高, 低, 收), ...]` → 一帧日线。逐根手写，期望值能心算。"""
    index = pd.bdate_range(start, periods=len(rows))
    return pd.DataFrame(
        [(o, h, low, c, 1e6) for o, h, low, c in rows],
        columns=["open", "high", "low", "close", "volume"], index=index,
    )


class TestTheQuote:
    """每格顶上那行报价的**口径**（`market.last_quote`）。

    ★ **页面上那一行 2026-09-18 删掉了**（`views.render_market_quote` 跟着删），
      但这个类留着：它钉的是"喂进来的是**合并后**的 frame，口径跟着周期走"
      这条判据——那件事不会因为页面不摆它就不成立，哪天挂回去照旧适用。
    """

    def test_it_reads_the_last_bar(self):
        frame = _bars([(10.0, 10.5, 9.5, 10.0), (11.0, 11.5, 10.8, 11.0)])
        quote = market.last_quote(frame)
        assert quote.close == 11.0
        assert quote.open == 11.0
        assert quote.high == 11.5
        assert quote.low == 10.8
        assert quote.change == pytest.approx(0.1)      # 11 / 10 - 1
        assert quote.direction == 1

    def test_one_bar_has_no_change_at_all(self):
        """★ 只有一根 bar 时涨跌幅是 `None`，**不是 `0.0`**。

        "没有上一根可以比"和"今天平盘"在屏幕上必须长得不一样：前者是「—」。
        写成 0.0 的话页面上会印一个 `0.00%`，那是在说一个不存在的基准。
        """
        quote = market.last_quote(_bars([(10.0, 10.5, 9.5, 10.2)]))
        assert quote.close == 10.2
        assert quote.change is None
        assert quote.direction is None
        assert quote.change_text == "—"

    def test_a_flat_bar_has_no_sign(self):
        """平盘**不带符号**：`+0.00%` 读起来是涨，而它没有方向。"""
        quote = market.last_quote(_bars([(10.0, 10.5, 9.5, 10.0), (10.0, 10.2, 9.9, 10.0)]))
        assert quote.direction == 0
        assert quote.change_text == "0.00%"

    def test_a_zero_previous_close_does_not_become_infinity(self):
        """上一根收盘是 `0` 时**不给涨跌幅**，而不是除以 0。

        `f"{inf:+.2%}"` 打印出来是 `+inf%`——一个看着像数字的东西。
        """
        quote = market.last_quote(_bars([(0.0, 0.0, 0.0, 0.0), (10.0, 10.5, 9.5, 10.0)]))
        assert quote.change is None
        assert quote.change_text == "—"

    def test_the_decimals_follow_the_magnitude(self):
        """★ ETF 挂在 1.2 元，一律两位小数会把真实波动四舍五入掉。"""
        assert market._price(1.234) == "1.234"
        assert market._price(3875.6) == "3,875.60"
        assert market._price(10.0) == "10.00"
        assert market._price(float("nan")) == "—"
        assert market._price(None) == "—"

    def test_an_empty_frame_has_no_quote(self):
        assert market.last_quote(None) is None
        assert market.last_quote(pd.DataFrame()) is None


class TestTheQuoteFollowsThePeriod:
    """★ 报价行的口径**跟着周期走**——喂错的 frame 是这条唯一的探测器。"""

    #: 两周日线。第一周收到 11.4，第二周收到 12.5。
    DAILY = [
        (10.0, 10.5, 9.5, 10.2), (10.2, 10.8, 10.0, 10.6),
        (10.6, 11.0, 10.4, 10.9), (10.9, 11.2, 10.7, 11.1),
        (11.1, 11.5, 11.0, 11.4),
        (11.4, 11.6, 11.2, 11.3), (11.3, 12.0, 11.3, 11.9),
        (11.9, 12.2, 11.8, 12.1), (12.1, 12.4, 12.0, 12.3),
        (12.3, 12.6, 12.2, 12.5),
    ]

    def test_daily_reads_today(self):
        quote = market.last_quote(_bars(self.DAILY))
        assert quote.open == 12.3               # 最后**一天**的开盘
        assert quote.high == 12.6
        assert quote.change == pytest.approx(12.5 / 12.3 - 1)

    def test_weekly_reads_the_whole_week(self):
        """★ 周线上「开」是**本周第一根**的开、涨跌幅是**本周 vs 上周**。

        这正是页面上**不能写"今日"**的原因：那句话在日线上对、在周线上是假的，
        而两种写法在屏幕上长得一模一样。
        """
        weekly = market.resample(_bars(self.DAILY), market.period_of("周K"))
        assert len(weekly) == 2
        quote = market.last_quote(weekly)
        assert quote.open == 11.4               # 本周（第二周）的开盘
        assert quote.high == 12.6               # 本周的最高
        assert quote.low == 11.2
        assert quote.close == 12.5
        assert quote.change == pytest.approx(12.5 / 11.4 - 1), \
            "涨跌幅的分母是**上一根周线**的收盘，不是上一根日线"


def _texts(readout) -> dict[int | str, str]:
    """读数 → `身份: 文本`（均线是窗口号，布林线是 `"upper"` 那几个）。
    比 `LinePoint` 那一长串好读。"""
    return {point.key: point.text for point in readout}


class TestTheMaReadout:
    """每格顶上第二行：各条均线**最后一根**上的读数。"""

    def test_it_reads_the_last_bar_of_every_window(self):
        frame = _frame(n=10, start="2026-09-01")
        readout = _texts(market.ma_readout(frame))
        assert list(readout) == list(market.MA_WINDOWS)
        # `_frame` 的收盘是 linspace(100,130,10)+0.5 → MA5 就是最后五根的均值。
        assert readout[5] == market._price(frame["close"].iloc[-5:].mean())
        assert readout[20] == "—", "窗口比 frame 长时是「—」，不是 0"

    def test_every_window_gets_a_point_in_window_order(self):
        """★ 五条一条都不能少、顺序就是 `MA_WINDOWS` 的顺序。

        `MA_COLORS` 的键、图例里的名字、这排读数三处的次序是同一份——
        顺序错开的话，`MA30` 那格会印成 MA60 的值，而两串数字长得一样像。
        """
        frame = _frame(n=70, start="2026-01-05")
        points = market.ma_readout(frame)
        assert [p.key for p in points] == list(market.MA_WINDOWS)
        assert [p.label for p in points] == [f"MA{w}" for w in market.MA_WINDOWS]
        assert all(p.text != "—" for p in points), \
            "70 根日线够最长那根均线用了，不该有「—」"

    def test_the_readout_follows_the_period_too(self):
        """★ 均线读数也读**合并后**的 frame：周线上的 MA5 是 5 **根周线**。

        和报价行同一条口径。喂日线进去的话，周线上那排读数会是一个问号
        才能解释的数——而它看着完全正常。
        """
        daily = _frame(n=30, start="2026-01-05")          # 6 周
        weekly = market.resample(daily, market.period_of("周K"))
        assert len(weekly) >= 5, "周线得够 MA5 用，否则这条测的是「—」"
        weekly_ma5 = market._price(weekly["close"].iloc[-5:].mean())
        assert _texts(market.ma_readout(weekly))[5] == weekly_ma5
        assert _texts(market.ma_readout(daily))[5] != weekly_ma5, \
            "日线和周线的 MA5 算出来一样——读的是同一帧？"


class TestTheMaDirection:
    """每条均线后面那个 `↑` / `↓`：**最后两根**均线在抬头还是低头。"""

    @staticmethod
    def _sloped(n: int, slope: float):
        """一条自己说了算的斜坡：收盘价从 100 起，每根走 `slope`。"""
        index = pd.bdate_range("2026-01-05", periods=n)
        close = 100.0 + slope * np.arange(n)
        return pd.DataFrame(
            {"open": close, "high": close + 1.0, "low": close - 1.0,
             "close": close, "volume": np.full(n, 1e6)},
            index=index,
        )

    def test_a_rising_series_points_up_and_a_falling_one_points_down(self):
        """★ 方向就是"最后两根谁高"——喂一条斜坡进去，五条全该指同一边。

        `MA_WINDOWS` 全都要 60 根才齐，所以这里给 80 根。
        """
        up = market.ma_readout(self._sloped(80, +0.5))
        down = market.ma_readout(self._sloped(80, -0.5))
        assert [p.direction for p in up] == [1] * len(market.MA_WINDOWS)
        assert [p.arrow for p in up] == ["↑"] * len(market.MA_WINDOWS)
        assert [p.arrow for p in down] == ["↓"] * len(market.MA_WINDOWS)

    def test_a_flat_series_gets_no_arrow(self):
        """★ 走平**不给箭头**，也不给 `→`。

        `→` 是一句"它在走平"的读数，而均线本来就天天在动——真正走平的那天
        只是四舍五入看不出来。东方财富那一页走平处也是空着的。
        """
        points = market.ma_readout(self._sloped(80, 0.0))
        assert [p.direction for p in points] == [0] * len(market.MA_WINDOWS)
        assert [p.arrow for p in points] == [""] * len(market.MA_WINDOWS)

    def test_one_bar_has_nothing_to_compare_so_no_arrow(self):
        """★ 只有一根时方向是 `None`，不是 `0`。

        `0` 会在页面上印成一个"走平"的读数，而那一天根本**没有上一根可以
        比**——和 `Quote.change` 里 `None` / `0.0` 那条是同一件事。
        """
        points = market.ma_readout(self._sloped(1, +0.5))
        assert [p.direction for p in points] == [None] * len(market.MA_WINDOWS)
        assert [p.arrow for p in points] == [""] * len(market.MA_WINDOWS)

    def test_a_window_longer_than_the_frame_has_no_arrow(self):
        """★ NaN 的均线（窗口比行情长）既没有值也没有方向。

        年线上常见：取 20 年、最长那根要 60 根年线，美股那一格更是只取得到
        2.5 年。那几格的读数是「—」，箭头必须跟着空——`NaN` 和谁比都是
        `False`，随手写 `last > previous` 会**静默**给出 `↓`（NaN 比较是
        False），于是「—」后面跟一个 `↓`。
        """
        points = market.ma_readout(self._sloped(10, +0.5))     # MA20 起就不够了
        by_window = {p.key: p for p in points}
        assert by_window[5].text != "—" and by_window[5].arrow == "↑"
        for window in (20, 30, 60):
            assert by_window[window].text == "—"
            assert by_window[window].arrow == "", \
                f"MA{window} 算不出来却给了箭头"


# --------------------------------------------------------------------------- 布林线


class TestTheBollinger:
    """布林线三条轨：中轨**就是** MA20，上下轨是中轨 ± k 个标准差。

    ★ 它是「均线 / 布林线 二选一」里的另一半（用户 2026-09-18 选的，照东财
      K 线页那个「均线 ▾」下拉），参数取东财缺省 **BOLL(20,2)**。
    """

    @staticmethod
    def _bars(closes) -> pd.DataFrame:
        """给定收盘价的极小一帧（开高低都贴着收盘），用来**手算**布林线。

        ★ 不用 `_frame`：那条是 linspace，均值好算、标准差不好手算，而这组
          测试要断的正是标准差那一步。
        """
        close = np.asarray(closes, dtype=float)
        index = pd.bdate_range("2026-01-05", periods=len(close))
        return pd.DataFrame(
            {"open": close, "high": close, "low": close, "close": close,
             "volume": np.full(len(close), 1e6)},
            index=index,
        )

    def test_the_middle_band_is_exactly_the_ma20(self):
        """★ 中轨**不是**另算一遍均值，它就是 `moving_averages` 里的 MA20。

        ★ 连着颜色一起钉：`BOLL_COLORS["mid"]` 必须仍等于 `MA_COLORS[20]`
          ——同一个东西在同一个页面上是同一个颜色（两套是二选一的，不会同时
          出现，所以用户来回切的时候"中间那条线"的颜色不该跳）。
          把 20 从 `MA_COLORS` 里换掉却忘了 `BOLL_COLORS`，症状只是"布林线的
          中轨换了个颜色"，不报错、也不难看。
        """
        frame = _frame(n=70, start="2026-01-05")
        mid = market.bollinger_bands(frame)["mid"]
        ma20 = market.moving_averages(frame)[market.BOLL_WINDOW]
        pd.testing.assert_series_equal(mid, ma20, check_names=False)
        assert BOLL_COLORS["mid"] == MA_COLORS[market.BOLL_WINDOW], "中轨换颜色了"

    def test_the_bands_are_the_sample_standard_deviation(self):
        """★ 标准差这一步取的是**样本**标准差（pandas 缺省的 `ddof=1`）。

        手算：收盘 `1 / 2 / 3`，窗口 3、k = 1 → 中轨 = 2；
        样本标准差 = `sqrt(((1-2)² + (2-2)² + (3-2)²) / (3-1))` = **1.0**
        → 上轨 3、下轨 1。
        ★ 总体标准差（`ddof=0`）会是 `sqrt(2/3)` ≈ 0.8165 → 上轨 2.8165。
          两者在细样本上差得出来，而图上只表现为"带子宽了一点点"——所以
          这一条把口径钉死。★ **这是选定的口径，不是实测**：本机到不了东财
          （域名被 RST），没法和它的数字对一遍（`market.bollinger_bands` 那条 ★）。
        """
        bands = market.bollinger_bands(self._bars([1.0, 2.0, 3.0]), window=3, k=1.0)
        assert bands["mid"].iloc[-1] == pytest.approx(2.0)
        assert bands["upper"].iloc[-1] == pytest.approx(3.0)
        assert bands["lower"].iloc[-1] == pytest.approx(1.0)

    def test_the_first_window_minus_one_bars_are_empty(self):
        """★ 预热：不足 `window` 根时三条轨都是 NaN（页面上写「—」）。

        和均线同一条判据，但布林线**更**需要它：标准差那一列在 `window=1`
          时就是 NaN，别顺手把窗口当成"均线那种 w-1"来想。
        """
        bands = market.bollinger_bands(self._bars([1.0] * 8), window=3)
        assert bands["upper"].isna().tolist() == [True, True] + [False] * 6
        assert bands["mid"].isna().tolist() == [True, True] + [False] * 6
        assert bands["lower"].isna().tolist() == [True, True] + [False] * 6

    def test_three_bands_with_three_names_and_three_colours(self):
        """★ 三条轨、三张表**同一组键**：`bollinger_bands` / `BOLL_LABELS` /
        `BOLL_COLORS`。

        `views` 拿键去 `BOLL_COLORS[key]` **直接下标**取色、去 `BOLL_LABELS[key]`
        取名字，缺一个就是当场 `KeyError`——加了一条轨却没决定颜色/名字，正该响。
        """
        assert set(market.bollinger_bands(_frame(n=70, start="2026-01-05"))) == \
            set(market.BOLL_LABELS) == set(BOLL_COLORS)

    def test_the_bollinger_window_does_not_outrun_the_warmup(self):
        """★ 布林线的窗口也不能比**最长那根均线**还长。

        `presets.MARKET_PERIODS` 的 `lookback_years` 是按"默认视野 + 最长均线的
        预热"定的（月线那一档 11 年 = 132 根，刚够 63 + 60）——比 60 还长的窗口
        会让月线那一档当场不够，而图上只表现为"带子开头空一截"。
        和 `TestTheVolumeMa::test_the_volume_windows_do_not_outrun_the_warmup`
        是同一条。
        """
        assert market.BOLL_WINDOW <= max(market.MA_WINDOWS)

    def test_the_readout_names_the_three_bands_in_order(self):
        """★ 上 → 中 → 下，顺序就是 `bollinger_bands` 那个 dict 的顺序。

        图例删了之后，这一行是这三条线**唯一**的名字（同均线那条）。
        顺序错开的话，「上轨」那格会印成下轨的值，而两串数字长得一样像。
        """
        frame = _frame(n=70, start="2026-01-05")
        points = market.boll_readout(frame)
        assert [p.key for p in points] == ["upper", "mid", "lower"]
        assert [p.label for p in points] == ["上轨", "中轨", "下轨"]
        assert all(p.text != "—" for p in points), "70 根够 BOLL(20) 用了"
        # 中轨那格印的就是 MA20 那格印的数（同一条线、同一个格式化）。
        assert points[1].text == _texts(market.ma_readout(frame))[market.BOLL_WINDOW]

    def test_a_rising_band_points_up(self):
        """方向那条判据（比最后两根）在布林线上**照旧**——上下轨也在动。"""
        points = market.boll_readout(_frame(n=70, start="2026-01-05"))
        assert [p.arrow for p in points] == ["↑"] * 3

    def test_a_window_longer_than_the_frame_is_a_dash_with_no_arrow(self):
        """★ 同均线那条：算不出来时「—」，**后面不跟箭头**。

        `NaN` 和谁比都是 `False`，随手写 `last > previous` 会静默给出一个 `↓`
        ——「—」后面跟一个向下的箭头，那是一句关于价格的假话。
        """
        points = market.boll_readout(self._bars([1.0, 2.0]))
        assert [p.text for p in points] == ["—"] * 3
        assert [p.arrow for p in points] == [""] * 3

    def test_it_is_computed_on_the_frame_it_is_given(self):
        """★ 喂进去的是**合并后**的 frame：周线上的 BOLL(20) 是 20 **根周线**。

        和均线、报价同一条口径。喂日线进去的话，周线上那条带子会比它该有的
        样子窄一大截——而它看着完全正常。
        """
        daily = _frame(n=60, start="2026-01-05")          # 12 周
        weekly = market.resample(daily, market.period_of("周K"))
        assert len(weekly) < market.BOLL_WINDOW, "这帧周线得短到算不出中轨"
        assert market.boll_readout(weekly)[1].text == "—"
        assert market.boll_readout(daily)[1].text != "—"


class TestTheOverlayChoice:
    """「均线 / 布林线」二选一：**读数和图必须看同一个选择**。

    ★ 两套一起画就是十一条线挤在一格里（用户 2026-09-18 选的二选一，照东财
      那个「均线 ▾」下拉）。★ 只有一边跟着变的话——图换了、读数没换——读数里
      那行数字和图上的线**对不上**，而两边各自看着都正常。
    """

    def test_the_default_is_the_moving_averages(self):
        points = market.overlay_readout(_frame(n=70, start="2026-01-05"))
        assert [p.label for p in points] == [f"MA{w}" for w in market.MA_WINDOWS]

    def test_choosing_bollinger_swaps_the_whole_row(self):
        frame = _frame(n=70, start="2026-01-05")
        points = market.overlay_readout(frame, OVERLAY_BOLL)
        assert [p.label for p in points] == ["上轨", "中轨", "下轨"]
        # ★ 不是"多出来三条"：五条均线那几格**一个都不该在**。
        assert not [p for p in points if isinstance(p.key, int)]

    def test_the_choice_is_a_value_from_the_overlay_table(self):
        """★ 默认值必须是 `OVERLAYS` 里的**值**，不是下标（同 `MARKET_PERIOD_DEFAULT`）。

        下标一旦被当成值存进 `session_state`，控件找不到那个选项会**静默退回
        第一项**——页面上看着像"它自己切回了均线"。
        """
        assert OVERLAY_DEFAULT in OVERLAYS
        assert market.overlay_readout(
            _frame(n=70, start="2026-01-05"), OVERLAY_DEFAULT)[0].label == "MA5"


# --------------------------------------------------------------------------- 成交量那三条


def _vol_bars(volumes, start: str = "2026-01-05") -> pd.DataFrame:
    """只有成交量有意义的一帧：`[量, ...]`（**股**）→ 日线，开高低收全是 10 元。

    ★ 价格定死成一个和成交量毫无关系的数（10.0）是**故意的**：均线要是算到了
      `close` 那一列上，期望值就对不上——那是这一组测试唯一的探测器，而
      屏幕上只表现为"量均线画在一个和成交量不相干的水平上"。
    """
    index = pd.bdate_range(start, periods=len(volumes))
    return pd.DataFrame(
        [(10.0, 10.0, 10.0, 10.0, float(v)) for v in volumes],
        columns=["open", "high", "low", "close", "volume"], index=index,
    )


class TestTheVolumeMa:
    """成交量那三条均线：窗口表、算法、**读数那一行的量纲**。

    ★ 读数那一行**页面上 2026-09-18 删掉了**（用户点名，和报价行同一轮），
      但这一组照旧：它钉的是"量是**股**、按亿/万印，不是价格那套小数位"，
      而那件事不会因为页面不摆它就不成立——图上那三条线还在，哪天要挂回去
      照旧适用。
    """

    def test_it_is_the_plain_rolling_mean_of_the_volume(self):
        """手算：`[1,2,3,4]` 万股的 3 根量均线是 `[-, -, 2万股, 3万股]`。

        ★ 期望值里那个 `2e4` **不是** close 那一列的 10.0：这一条同时是
          "均线算在哪一列上"的探测器（`web_source` 那个"按 OHLC 读会静默
          把开收对调"的坑，同一个形状）。
        """
        series = market.volume_moving_averages(_vol_bars([1e4, 2e4, 3e4, 4e4]), (3,))[3]
        assert series.isna().tolist() == [True, True, False, False]
        assert series.dropna().tolist() == [2e4, 3e4]

    def test_the_volume_windows_are_a_table_of_their_own(self):
        """★ 量均线的窗口**不是** `MA_WINDOWS[:3]`，是另一张表。

        写成切片看着省事，但下次动价均线（比如再加一条 MA120）量均线会跟着
        **默默地**变——图上只表现为"那三条线的样子不太一样"，不报错。
        """
        assert market.VOLUME_MA_WINDOWS is not market.MA_WINDOWS
        assert tuple(market.volume_moving_averages(_vol_bars([1e8] * 12))) == \
            market.VOLUME_MA_WINDOWS

    def test_the_volume_windows_do_not_outrun_the_warmup(self):
        """★ 量均线里最长那根**不能比价均线里最长的还长**。

        `presets.MARKET_PERIODS` 的 `lookback_years` 是按"默认视野 + **最长的
        均线**的预热"定的（月线那一档 11 年 = 132 根，刚够 63 + 60）。量均线
        要是更长，月线那一档当场不够——而图上只表现为"量均线开头空一截"，
        和"这只标的上市晚"长得一模一样。
        """
        assert max(market.VOLUME_MA_WINDOWS) <= max(market.MA_WINDOWS)

    def test_every_volume_window_has_a_colour(self):
        """★ 行情页那三条线是 `MA_COLORS[w]` **直接下标**（同价均线那条）。

        所以配色表少一个窗口就是当场 `KeyError`——加窗口时必须同时决定颜色。
        """
        assert set(market.VOLUME_MA_WINDOWS) <= set(MA_COLORS)

    def test_the_readout_is_in_shares_even_when_the_price_is_not(self):
        """★ 量那一行的文字走 `_volume`（**亿股 / 万股**），不是价格的 `_price`。

        两根 1.5 亿股的均线读成 `150000000.00`（价格那套两位小数）也不报错，
        屏幕上只是"量那一行的小数点位置有点怪"——所以这一条把量纲钉死。
        """
        frame = _vol_bars([1e8, 2e8] + [1e8] * 18)      # 20 根，够最长那根量均线
        by_window = {p.key: p for p in market.volume_ma_readout(frame)}
        # 20 根的平均 = (1 + 2 + 18×1) 亿 / 20 = 1.05 亿股；最后 5 根全是 1 亿股。
        assert by_window[20].text == "1.05亿股"
        assert by_window[5].text == "1.00亿股"
        # 价格那套格式化读出来会是 `105,000,000.00`——两者不同，才证得了量纲。
        assert market._price(1.05e8) != by_window[20].text

    def test_the_small_side_is_written_in_ten_thousands(self):
        """几百万股的量按亿写是 `0.04亿股`，看着像没有量——所以往下分了一档。"""
        assert market._volume(4.567e7) == "4,567万股"
        assert market._volume(1234) == "1,234股"
        assert market._volume(None) == "—"
        assert market._volume(float("nan")) == "—"

    def test_a_window_longer_than_the_frame_is_a_dash_with_no_arrow(self):
        """★ 同价均线那条：算不出来时「—」，**后面不跟箭头**。

        `NaN` 和谁比都是 `False`，随手写 `last > previous` 会静默给出一个 `↓`
        ——「—」后面跟一个向下的箭头，那是一句关于量的假话。
        """
        points = market.volume_ma_readout(_vol_bars([1e8, 2e8]))
        assert [p.text for p in points] == ["—"] * len(market.VOLUME_MA_WINDOWS)
        assert [p.arrow for p in points] == [""] * len(market.VOLUME_MA_WINDOWS)

    def test_the_readout_follows_the_period_too(self):
        """★ 合并成周线之后，量均线读的是**这一周合并后的成交量**的平均。

        量和价的窗口数的是同一件事（**根数**），所以周线上的量均线是"几周"。
        """
        frame = _vol_bars([1e8] * 10)
        weekly = market.resample(frame, market.period_of("周K"))
        assert len(weekly) < len(frame)
        for point in market.volume_ma_readout(weekly):
            assert point.text == "—", "这帧周线不够 5 根，读出来该是「—」"


# --------------------------------------------------------------------------- 少的那一截


class TestTheShortNote:
    """图左边少的那一截：**说事实，不说成因**。"""

    def test_a_full_window_says_nothing(self):
        frame = _frame(n=30, start="2026-09-16")
        assert market.short_note(frame, "2026-09-16") is None

    def test_a_weekend_start_is_not_a_short_window(self):
        """起点落在休市日、第一根在下一个交易日——那不是"少了一截"。"""
        frame = _frame(n=10, start="2026-09-21")      # 周一
        assert market.short_note(frame, "2026-09-19") is None   # 周六

    def test_even_a_long_holiday_is_not_a_short_window(self):
        """★ 15 天的余量是给长假留的：春节连休那种也不该冒出一句话。"""
        frame = _frame(n=10, start="2026-02-23")
        assert market.short_note(frame, "2026-02-13") is None

    def test_a_really_short_frame_names_both_days(self):
        frame = _frame(n=10, start="2026-06-01")
        note = market.short_note(frame, "2023-09-16")
        assert "2026-06-01" in note and "2023-09-16" in note

    def test_it_does_not_guess_why(self):
        """★ 判据只有"第一根比要的起点晚"，而**成因至少三种**：

        通道只能给这么久（美股那条 640 根的上限）/ 这只标的上市晚 / 那一段
        真的没有行情。从 frame 上分不出来——和浏览页那条「数据缺口（成因未知）」
        同一条规矩，不许把猜测写成事实。
        """
        note = market.short_note(_frame(n=10, start="2026-06-01"), "2023-09-16")
        for guess in ("通道", "上市", "停牌", "截断", "没有数据"):
            assert guess not in note, f"那句话把成因说成了事实：{guess}"

    def test_a_missing_frame_has_nothing_to_say(self):
        assert market.short_note(None, "2026-09-16") is None
        assert market.short_note(_frame(n=0), "2026-09-16") is None

    def test_build_carries_it_when_the_frame_starts_late(self):
        """接上线：晚取回来的那一帧会带着这句话，`PanelView` 上拿得到。"""
        frame = _frame(n=10, start="2026-06-01")
        source = _FakeSource({"sh000001": frame})
        view = market.build(source, _panel("国内指数"), "sh000001",
                            pd.Timestamp("2023-09-16"), pd.Timestamp("2026-09-16"))
        assert view.ok and view.note and "2026-06-01" in view.note

        on_time = market.build(
            _FakeSource({"sh000001": _frame(n=30, start="2026-09-16")}),
            _panel("国内指数"), "sh000001",
            pd.Timestamp("2026-09-16"), pd.Timestamp("2026-09-16"))
        assert on_time.ok and on_time.note is None

    def test_it_is_judged_on_the_daily_bars_not_on_the_merged_ones(self):
        """★ 判在**日线**上：合并成周 / 月 / 年线**之前**就得判完。

        合并之后 frame 的第一根是"这一段区间的**末尾**"（周末 / 月末 / 年末），
        拿它和起点比会平白多出几十天——年线上会冒出一句"图上的第一根比这段
        区间的起点晚了三百多天——前面那一段是空的"，而前面一根都不缺。
        ★ 这句话是**假的**，而且看起来完全像真的：它给的日期和天数都算得对，
          只有那句结论不对。
        """
        frame = _frame(n=30, start="2026-09-16")
        for label in ("周K", "月K", "年K"):
            view = market.build(
                _FakeSource({"sh000001": frame}), _panel("国内指数"), "sh000001",
                pd.Timestamp("2026-09-16"), pd.Timestamp("2026-10-30"),
                market.period_of(label))
            assert view.ok
            assert len(view.frame) >= 1, f"{label}该合并出至少一根"
            assert view.note is None, f"{label}上冒出一句不该有的短窗口提示：{view.note}"

    def test_a_failed_panel_does_not_get_one(self):
        """取不到时那句是"为什么没画出来"，不是"图上的第一根是……"。"""
        view = market.build(_FakeSource(), _panel("国内指数"), "sh000001",
                            pd.Timestamp("2023-09-16"), pd.Timestamp("2026-09-16"))
        assert not view.ok and view.note is None


# --------------------------------------------------------------------------- 四格

class TestThePanels:
    def test_there_are_four_of_them(self):
        assert [p.title for p in MARKET_PANELS] == ["国内指数", "美股指数", "日韩指数", "ETF"]

    def test_every_choice_is_a_code_the_channel_accepts(self):
        """★ 下拉里的代码必须**过得了取数那一关**。

        真实通道只认代码，而 `is_quote_code` 就是那条判据的**唯一**出处
        （它自己不重抄前缀表，见 `web_source`）。这里选错一个代码，页面上
        就是那一格永远报错——而四个区域里最贵的那种错。
        """
        for panel in MARKET_PANELS:
            for code, name in panel.choices:
                assert is_quote_code(code), f"{panel.title} 里的 {code}（{name}）取不到"

    def test_every_choice_has_a_name(self):
        """只有代码没人认得出（`sh513880` 是什么？）。"""
        for panel in MARKET_PANELS:
            for code, name in panel.choices:
                assert name.strip(), f"{code} 没有名字"
                assert name != code, f"{code} 的名字就是代码本身"

    def test_the_index_panels_spell_out_the_market_prefix(self):
        """★ 指数**必须显式带前缀**，这是 `_secid` 的 docstring 里那条歧义。

        `000001` 既是深市股票（平安银行）也是沪市指数（上证指数），裸着写
        会被读成股票——画出来是一根像模像样的蜡烛，**而且不报错**。所以
        区域 1 里的每一个代码都得是 `sh`/`sz` 开头的六位数字。
        """
        for code, _ in _panel("国内指数").choices:
            assert code[:2] in ("sh", "sz"), code
            assert len(code) == 8 and code[2:].isdigit(), code

    def test_the_us_panel_is_all_us_codes(self):
        """★ 美股走的是**另一条通道**（`TencentUsTransport`），判据就是 `us` 前缀。

        少一个 `us` 前缀，这个代码会掉进 A 股那条路——而那条对六位数字以外的
        形态直接 `DataError`。
        """
        for code, _ in _panel("美股指数").choices:
            assert code.startswith("us"), code

    def test_the_korea_japan_panel_says_it_is_a_proxy(self):
        """★ 日经和韩国的指数**没有 K 线通道**（实测：腾讯不认 jp/kr 前缀，
        新浪的全球 K 线服务已下线）。那一格画的是 A 股上市的跟踪基金。

        这条断言守的是**页面上的实话**：代理就是代理，不能让用户以为自己在看
        日经指数。哪天通道变了、真能取到指数了，这条会转红——那时该改的是
        这一格的内容和这句话，而不是把它删掉。
        """
        note = _panel("日韩指数").note
        assert note, "日韩那一格必须说明它画的是什么"
        assert "代理" in note
        assert "没有 K 线通道" in note

    def test_the_other_panels_do_not_carry_a_note(self):
        """通用的话走页级的 `views.MARKET_CALIBER`，别在每个区域里各说一遍。"""
        for panel in MARKET_PANELS:
            if panel.title != "日韩指数":
                assert panel.note is None, f"{panel.title} 挂了一条区域专用的说明"


# --------------------------------------------------------------------------- 取数

class TestBuild:
    def test_it_asks_for_the_adjusted_series_first(self):
        """★ **先要前复权**。理由在 `presets.MARKET_FQTS` 的注释里：不复权价在
        除权日有一根跳空，那不是行情。

        这条断言是给那个常量的：改了顺序而这里没跟着变，图上就会静默换成
        另一个口径。★ 顺带钉住"只问一次"——取到了就不该再去问下一档。
        """
        source = _FakeSource({"sh000001": _frame()})
        view = market.build(source, _panel("国内指数"), "sh000001", *_window())
        assert source.calls == [("sh000001", MARKET_FQTS[0])]
        assert MARKET_FQTS == (1, 0)
        assert view.fqt == 1

    def test_it_falls_back_when_the_code_has_no_adjusted_series(self):
        """★ `sh513520` 那一类：要前复权时通道回的是"有行情，但没有复权序列"。

        退到不复权是**唯一**能让这一格画出来的办法（本地算不出来：前复权要
        除权除息那张表，而 `web_source` 只解析 OHLCV——见 `MARKET_FQTS` 的 ★）。
        ★ 于是那一格的口径**跟前三格不是一个**，页面上必须写着（`view.fqt`
        就是给它用的）。
        """
        source = _FakeSource({"sh513520": _frame()}, no_fq={"sh513520"})
        view = market.build(source, _panel("日韩指数"), "sh513520", *_window())
        assert view.ok and view.fqt == 0
        assert source.calls == [("sh513520", 1), ("sh513520", 0)]

    def test_a_panel_that_could_not_be_fetched_has_no_caliber(self):
        """取不到数就没有"这一帧是什么口径"这回事——**不能默认成前复权**：
        那一格下面会印出一句图上根本没有的话。"""
        view = market.build(_FakeSource({}), _panel("国内指数"), "sh000001", *_window())
        assert not view.ok and view.fqt is None

    def test_the_last_calibers_error_is_the_one_that_surfaces(self):
        """★ 全档都取不到时抛的是**最后**一个异常，不是第一个。

        `_empty` 那句"改用不复权口径能取到"只在**不复权真的能取到**时才成立；
        不复权也取不到的时候留着它，就是页面上一句**假的**指路（"换个口径就好
        了"），而用户照着做还是空的。
        """
        class _TwoErrors(_FakeSource):
            """两档各有各的错：前复权说"没有复权序列"，不复权说"压根没有"。"""

            def get_bars(self, code, start=None, end=None, freq="d", fqt=1):
                self.calls.append((code, int(fqt)))
                if int(fqt) != 0:
                    raise NoDataError("有行情，但没有它的前复权序列")
                raise NoDataError("这段区间一根 K 线都没有")

        source = _TwoErrors()
        view = market.build(source, _panel("日韩指数"), "sh513520", *_window())
        assert not view.ok
        assert source.calls == [("sh513520", 1), ("sh513520", 0)]
        assert "一根 K 线都没有" in view.error, "留下的是第一个口径那句话"

    def test_it_carries_the_name_from_the_table(self):
        """名字来自 `presets` 那份表（**通道返回的真名**），不在这里编。"""
        source = _FakeSource({"sh000001": _frame()})
        view = market.build(source, _panel("国内指数"), "sh000001", *_window())
        assert view.ok and view.name == "上证指数"

    def test_a_code_not_in_the_table_falls_back_to_the_code_itself(self):
        """表里没有就只给代码——**宁缺毋滥**，不编一个名字出来（同 `views._titled`）。"""
        source = _FakeSource({"sh000001": _frame()})
        view = market.build(source, _panel("国内指数"), "sh000001", *_window())
        assert view.ok

        odd = market.build(source, _panel("国内指数"), "sh999999", *_window())
        assert odd.name == "sh999999"

    def test_a_missing_code_becomes_a_sentence_not_an_exception(self):
        """★ 四格并排画，一格取不到不该把另外三格带走。"""
        source = _FakeSource({})
        view = market.build(source, _panel("国内指数"), "sh000001", *_window())
        assert not view.ok
        assert "sh000001" in view.error

    def test_the_channels_own_wording_is_passed_through(self):
        """★ 通道已经分清了"没数据"和"有行情但没有复权序列"（`_empty`）。

        这里重写一遍就是把那个区分又抹平——用户看到的两句话会一模一样，
        而他该做的下一步完全不同（换口径 vs 查代码）。
        """
        source = _FakeSource(boom=NoDataError(
            "腾讯通道**有** sh513520 的行情，但**没有它的前复权序列**"))
        view = market.build(source, _panel("日韩指数"), "sh513520", *_window())
        assert not view.ok
        assert view.error == "腾讯通道**有** sh513520 的行情，但**没有它的前复权序列**"

    def test_an_unavailable_channel_becomes_a_sentence_too(self):
        source = _FakeSource(boom=DataError("请求被重置"))
        assert not market.build(source, _panel("ETF"), "sh510300", *_window()).ok

    def test_an_empty_frame_is_not_a_success(self):
        """★ 通道没抛但给了空表，**不能说成"取到了"**。

        那样图上是一片空白，而空白和"这只标的歇了半年"在屏幕上是同一个样子。
        """
        source = _FakeSource({"sh000001": _frame(n=0)})
        view = market.build(source, _panel("国内指数"), "sh000001", *_window())
        assert not view.ok
        assert "一根 K 线都没有" in view.error

    def test_a_framework_bug_is_not_swallowed(self):
        """★ 这条是上面那几条的**反面**，缺了它宽 catch 也能全绿。

        `build` 只接 `QuantError` / `ValueError`（和 `app._browse_page` 同一张
        名单）。别的异常往外抛——那是框架 bug，需要完整调用栈。吞掉的话屏幕上
        写的是"取不到"，而那句把**代码错误**说成了**数据问题**。
        """
        source = _FakeSource(boom=RuntimeError("get_bars 里有个 bug"))
        with pytest.raises(RuntimeError, match="bug"):
            market.build(source, _panel("国内指数"), "sh000001", *_window())

    def test_it_does_not_go_near_the_network_itself(self):
        """取数**只经过传进来的 source**——这一页不自己 new 一个通道。

        另开一条路的话，"界面上看到的行情"和"回测真正用的行情"会是两份东西，
        而它们只会在某天悄悄分叉。
        """
        source = _FakeSource({"sh000001": _frame()})
        market.build(source, _panel("国内指数"), "sh000001", *_window())
        assert len(source.calls) == 1


def _window():
    return market.window(AS_OF)
