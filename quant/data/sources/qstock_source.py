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
5. **第 3 条之外还有一道坎，但它和东财无关：`pyfolio` 的 pandas 钉版本。**
   `qstock/__init__.py` 连带走 `qstock/backtest/bt_backtest.py:14` 的
   `import pyfolio as pf`。旧 `requirment.txt` 里靠 `pyfolio-reloaded` 满足它，
   P10′ 重写 requirements 时**漏了这一行**（只搬了 backtrader），于是即使东财通了，
   `import qstock` 也停在 `ModuleNotFoundError: No module named 'pyfolio'`。
   现在已经补回来了，装法见 `requirements-qstock.txt`（**不是**一条 `pip install`
   能搞定的，下面说为什么）。

   两条路，只有第二条走得通：
   - 上游 `pyfolio`（2019 年停更）：**装不上**。它的 `versioneer.py` 还在用
     `configparser.SafeConfigParser`（3.12 已移除），3.14.7 上直接
     `Failed to build 'pyfolio'`。
   - `pyfolio-reloaded`（维护分支，旧 requirements 用的就是它）：装得上，但它的
     METADATA 写着 `Requires-Dist: pandas<3.0,>=1.5.0`，而本仓库跑的是
     **pandas 3.x**。★ 实测这个 pin 是**保守过头**的——`--no-deps` 绕开它、
     配 pandas 3.0.5，`import pyfolio` 与 `import qstock` 都正常（后者随后才撞上
     东财那道坎）。所以不是真不兼容，是声明档着。

   ★ 因此**别写 `pip install pyfolio-reloaded`**：那条命令会让 pip 把 pandas
   降级到 2.x，整个框架跟着塌。装法固定为 `--no-deps` + 单独补依赖，
   `requirements-qstock.txt` 里逐条写着。pip 每次安装都会为此吵一句
   `pyfolio-reloaded 0.9.9 requires pandas<3.0 ... which is incompatible`——
   **那是预期内的，不要"修"它。**
6. 2026-09-13 复查：东财行情域名**仍是 RST 稳态**（`push2his` 连打 6 次，
   0 命中，0.35~1.1 秒 `RemoteDisconnected`）。中途有过一次成功的窗口，
   但不可复现——**不要**据此认为"东财已经通了"。
   实测顺序也印证了第 5 条：补上 pyfolio 之后 `import qstock` 从
   `ModuleNotFoundError` 变成了 `ConnectionError`，卡点确实前移到了东财。
7. **第三道坎：`import qstock` 在非主线程必炸。** `qstock/data/trade.py:25` 是
   一句模块级的 `signal.signal(signal.SIGINT, multitasking.killall)`，而
   `signal.signal()` 只能主线程调 → `ValueError: signal only works in main
   thread of the main interpreter`。**Streamlit 的脚本跑在工作线程里**，所以
   这条在 UI 里必然触发 —— 东财通不通都一样。绕法见 `_tolerate_signal_in_worker`
   （import 期间把 `signal.signal` 换成工线程下跳过的版本，出栈还原）。
   ★ 1 / 5 / 7 三条的症状都是"qstock 不可用"，**排查时要按顺序分开验**，
   别把其中一条的结论安到另一条头上。

想用真实行情且不依赖 qstock 时，用 `web_source.HttpQuoteSource`：它走标准库，
本机实测可用。
"""

from __future__ import annotations

import contextlib
import signal
import threading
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


@contextlib.contextmanager
def _tolerate_signal_in_worker():
    """让 `import qstock` 在**非主线程**里也能过。

    ★ 为什么需要：`qstock/data/trade.py:25` 是一句**模块级**的

        signal.signal(signal.SIGINT, multitasking.killall)

    而 `signal.signal()` 只能主线程调，工线程里直接
    `ValueError: signal only works in main thread of the main interpreter`。

    ★ 这条**跟东财、跟 pyfolio 都是独立的第三道坎**，三者的症状还长得像
    （都表现为"qstock 不可用"），别混。它在 **Streamlit 里必然触发**——脚本
    跑在 ScriptRunner 的工作线程里，所以不管东财通不通，UI 里的 qstock 都会
    先炸在 import 这一步。

    ★ 绕法：import 期间把 `signal.signal` 换成"非主线程就跳过"的版本，出栈
    立刻还原。不碰 qstock 的安装文件，也不影响 import 之外任何代码。
    主线程里 `guarded` 原样转发给真货，行为**逐字节相同**，所以这个包装
    无条件使用是安全的、不需要先探测线程。

    ★ 代价：工线程里 qstock 装不上它的 Ctrl-C 钩子（那个钩子只是收尾
    `multitasking.killall`）。Streamlit 下 Ctrl-C 本来就由服务器接管，
    实际没有损失。
    """
    real = signal.signal

    def guarded(signalnum, handler):
        if threading.current_thread() is threading.main_thread():
            return real(signalnum, handler)
        return None

    signal.signal = guarded
    try:
        yield
    finally:
        signal.signal = real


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
            with _tolerate_signal_in_worker():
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
        列区分，不是一个 code 一张表（旧的 API 层里的 `get_price` 才是横向）。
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
