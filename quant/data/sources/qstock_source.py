"""qstock 适配器：把 qstock 包成一个 `DataSource`。

`quant/data/sources/__init__.py:15-21` 早就留了这个槽（`__getattr__` 延迟导入），
这个文件就是把它填上。**模块顶层不 import qstock**——没装 qstock 时
`import quant` 与全部离线测试都必须照常可用。

★ 本机实测（2026-09-13，装了 qstock 1.3.8 之后逐条跑过）
--------------------------------------------------------
1. **`import qstock` 本身就会联网。** `qstock/stock/ths_em_pool.py:15` 在**模块级**
   调用 `latest_trade_date()`，后者走 `push2.eastmoney.com`。所以 qstock 不是
   "装了就能用"，而是"装了、且行情域名通"才能 import。
2. 本机东财的行情域名（`push2his` / `push2`，含 `1.` `7.` 分片）**连接被拒**：
   0.1 秒 RST，不是超时——所以上面那次 import 直接抛 `ConnectionError`。
   `push2delay` 倒是 200，但它的 `klines` 是**空数组**，没有历史 K 线。
   （同一天 `quote.eastmoney.com` 与 `datacenter-web.eastmoney.com` 都是 200，
   新浪与腾讯的行情接口也通 —— 被拦的是东财的**行情**域名，不是这台机器没网。）
3. 因此捕获的必须是 **`Exception` 而不是 `ImportError`**：真正会先炸的是
   `ConnectionError`。而 `ConnectionError` 与"没装包"对使用者的意思是同一件事
   ——"这条通道现在用不了"——所以统一翻译成 `DataSourceUnavailable`。
4. `get_data` 的失败**会以 `ValueError` 的形式出现**：它内部用
   `multitasking` 线程 + `func_set_timeout(10)`，`run()` 里**没有** try/except，
   全部标的都失败时走到 `pd.concat([])` → `ValueError: No objects to concatenate`。
   ★ 那个 ValueError 把"通道不通"和"代码不存在"**混成同一个异常**，而本框架
   对两者的处理天差地别（前者必须吵，后者允许被 `DataPortal` 吞掉当成"尚未上市"）
   —— 所以这里一律按**通道不通**处理，宁可吵也不要静默少一只标的。

想用真实行情且不依赖 qstock 时，用 `web_source.HttpQuoteSource`：它走标准库，
本机实测可用。
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import pandas as pd

from ...exceptions import DataError, DataSourceUnavailable, NoDataError
from ...utils import to_compact
from ..base import DataSource, standardize_bars

__all__ = ["QstockSource"]

#: `qs.get_data` 会多带这些列。前两个是每只标的的常量，后三个是它自己算的
#: 衍生字段（涨幅/涨跌/换手率）——都不是 bar 的一部分，留下会让 qstock 成为
#: 唯一一个"frame 里多几列"的数据源，下游任何一个 `frame.columns` 的断言都要
#: 分支。`成交额` 例外：它映射成 amount，是真有用的信息，留着。
_DROP_COLUMNS = ("name", "code", "名称", "代码", "涨幅", "涨跌", "换手率")


class QstockSource(DataSource):
    """qstock 日线适配器。

    `qs` 可注入（测试传一个假模块进来，全程不联网）：

    >>> class FakeQS:                                   # doctest: +SKIP
    ...     def get_data(self, **kw): ...
    >>> QstockSource(qs=FakeQS())                       # doctest: +SKIP

    不注入时**第一次取数**才 import qstock（不是构造时）——构造 `RunSpec` 的那条
    路径上没人取数，不该为它付出一次网络往返。
    """

    name = "qstock"

    def __init__(self, qs: Any = None, *, freq: str = "d", fqt: int = 1) -> None:
        self._qs = qs
        self.freq = freq
        #: 默认复权口径。1 = 前复权：回测要的是复权价，不复权价在除权日的跳空
        #: 会被策略当成真实跌幅。`get_bars` 的 `fqt` 参数优先于它。
        self.fqt = int(fqt)

    # ------------------------------------------------------------------ 内部

    def _module(self) -> Any:
        if self._qs is None:
            self._qs = self._load()
        return self._qs

    @staticmethod
    def _load() -> Any:
        try:
            import qstock  # noqa: PLC0415  —— 就是要延迟到这个时刻
        except Exception as exc:  # noqa: BLE001  —— 见模块顶部实测第 3 条
            raise DataSourceUnavailable(
                f"qstock 不可用：{type(exc).__name__}: {exc}。"
                "★ 注意 `import qstock` 自己就会联网（模块级 latest_trade_date()），"
                "所以「没装」和「东财行情域名不通」在这里是同一个症状。"
                "不依赖 qstock 的替代通道见 quant.data.sources.HttpQuoteSource。"
            ) from exc
        return qstock

    # ------------------------------------------------------------------ 取数

    def get_bars(self, code: str, start=None, end=None,
                 freq: str | None = None, fqt: int | None = None) -> pd.DataFrame:
        frame = self._fetch([code], start, end, freq, fqt)
        if len(frame) == 0:
            raise NoDataError(f"{code} 在 {start} ~ {end} 区间内没有行情")
        return standardize_bars(self._strip(frame), code)

    def get_panel(self, codes: Iterable[str], start=None, end=None,
                  freq: str | None = None, fqt: int | None = None) -> dict[str, pd.DataFrame]:
        """批量取数走**一次** `qs.get_data`——它接受 code 列表。

        实测：多标的返回的是**纵向拼接**（`axis=0`）的一张表，靠 `code` / `name`
        列区分，不是一个 code 一张表（旧 `lib/api` 里的 `get_price` 才是横向）。
        按列拆分时用 `code` 而不是 `name`：名字可以重复（两只 ETF 都可能叫
        「沪深300ETF」），代码不会。
        """
        codes = list(codes)
        frame = self._fetch(codes, start, end, freq, fqt)
        if "code" not in frame.columns:
            raise DataError(
                "qstock 返回的表里没有 `code` 列，无法把多标的拆开。"
                f"实际列为 {list(frame.columns)}"
            )
        panel: dict[str, pd.DataFrame] = {}
        for wanted in codes:
            part = frame[frame["code"].astype(str) == str(wanted)]
            # 一只标的没有数据是**正常**的（尚未上市 / 区间不对），
            # 让 DataPortal 的 `NoDataError` 分支去处理，这里不要提前炸。
            panel[wanted] = standardize_bars(self._strip(part), wanted) if len(part) else pd.DataFrame()
        return panel

    def _fetch(self, codes: list[str], start, end, freq, fqt) -> pd.DataFrame:
        qs = self._module()
        kwargs: dict[str, Any] = {
            "code_list": codes,
            "freq": freq or self.freq,
            "fqt": self.fqt if fqt is None else int(fqt),
        }
        # ★ 不给 start/end 时**不要**传 None 进去：qstock 的默认值是
        #   `start='19000101'`、`end=latest_trade_date()`，后者会再发一次请求。
        #   传 None 会让它拿 None 去比日期，炸得比"全历史"更难看。
        if start is not None:
            kwargs["start"] = to_compact(start)
        if end is not None:
            kwargs["end"] = to_compact(end)

        span = f"{kwargs.get('start', '19000101')} ~ {kwargs.get('end', '最新')}"
        try:
            frame = qs.get_data(**kwargs)
        except Exception as exc:  # noqa: BLE001  —— 见模块顶部实测第 4 条
            raise DataSourceUnavailable(
                f"qstock 取数失败（{span}）：{type(exc).__name__}: {exc}"
            ) from exc
        if frame is None:
            raise DataSourceUnavailable(f"qstock 取数返回了 None（{span}）")
        return frame

    @staticmethod
    def _strip(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.drop(columns=[c for c in _DROP_COLUMNS if c in frame.columns])
