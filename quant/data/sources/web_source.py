"""真实行情数据源：走公开行情接口，**只用标准库**（urllib + json）。

为什么不直接用 qstock
---------------------
`qstock/stock/ths_em_pool.py:15` 在**模块级**调用 `latest_trade_date()`，也就是
说 `import qstock` 这一件事本身就会向 `push2.eastmoney.com` 发一次请求。
本机实测（2026-09-13）东财的行情域名已经被拒（连接 0.1 秒被 RST），于是
`import qstock` 直接抛 `ConnectionError`——**连 import 都过不去**，更别说取数。
所以真实行情这条路上，qstock 在这台机器上暂时不是一个选项（见 `qstock_source.py`
的实测记录）。这个模块提供的是不依赖任何 SDK 的那条路。

三个通道的实测差异（2026-09-13 逐条跑过）
-----------------------------------------
===================  ==================  =========  ==================  ==============
通道                 域名可用性          复权        任意起止区间        单次上限
===================  ==================  =========  ==================  ==============
东财 `push2his`      ✗ 0.1s 被拒         前/后/无    ✅                  —
东财 `push2delay`    ✅ 200 但**不给 K 线**（`klines` 为空数组）
腾讯 `ifzq`          ✅                  前/后/无    ✅                  ≈640 根
新浪 `getKLineData`  ✅                  只有不复权  ✗（只有 datalen）   ≤1023 根
===================  ==================  =========  ==================  ==============

★ **美股指数是另一个接口**（2026-09-16 实测）：`ifzq` 那条对美股**只回当天一根**
（`usDJI` 请求一个月给 1 行，而同参数的 `sh000001` 给 20 行），得走
`appstock/app/usfqkline/get`。那条**认根数不认日期**，且根数超过 640 直接返空
（不是截断，是零行）。差异与理由见 `TencentUsTransport` 的 docstring。
（东财 `1.push2his` / `7.push2his` 分片域名同样被拒。`quote.eastmoney.com`
和 `datacenter-web.eastmoney.com` 是通的——**被拦的是行情域名，不是这台机器没网**。）

★ 两个通道的字段顺序**不一样**，且弄反了不会报错
--------------------------------------------------
2024-12-18 贵州茅台，同一天两个通道：

* 腾讯 `['2024-12-18', '1557.970', '1571.500', '1577.000', '1547.100', '41162.000']`
  列序是 `date, open, **close**, high, low` —— **不是 OHLC**。
* 新浪 `{'open': '1557.970', 'high': '1577.000', 'low': '1547.100', 'close': '1571.500'}`
  列序是标准 OHLC。

按 OHLC 读腾讯的返回值，会把开盘与收盘、最高与最低全部对调，而**两边都不报错**、
画出来的 K 线还是一根像模像样的蜡烛。`tests/test_data_web_source.py` 里用这一对
**同一天的真实返回值**做成成对夹具钉死它。

★ 成交量单位也不一样：腾讯是**手**（41162），新浪是**股**（4116226）——实测比值
100.0（手是整数，4,116,200 与 4,116,226 的差是取整）。本模块统一换算成**股**，
这样两个通道的同一根 bar 可以直接逐位比对，也免得下游拿两个量纲去比。
"""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, NoReturn, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from ...exceptions import DataError, DataSourceUnavailable, NoDataError
from ...utils import normalize_date
from ..base import DataSource, raise_all_channels_failed, standardize_bars

__all__ = ["HttpQuoteSource", "QuoteTransport", "SinaTransport", "TencentTransport",
           "TencentUsTransport", "SearchHit", "fetch_listing", "is_quote_code",
           "search_instruments"]

#: 行情接口对 UA 挑剔：默认的 `Python-urllib/3.14` 会被拒。这不是伪装，
#: 是不少接口用 UA 做第一道拦截，缺了它连 403 都拿不到、只有一个空响应。
_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) quant-backtest/0.1"
_DEFAULT_TIMEOUT = 12.0

#: 腾讯的成交量单位是手。换算成股是为了与新浪（股）可直接比对。
_LOTS_PER_HAND = 100

#: 新浪的「整市场列表」接口——`list_symbols()` 用它，也就是界面上的名称表。
#: 参数全在**路径的查询串**里（`?page=..&node=..`），所以调用方传 params 即可。
_LISTING_URL = ("http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
                "Market_Center.getHQNodeData")

#: 市场名 → 新浪的 node 名。**只列实测过的那几个**（2026-09-13 实测可用）：
#: `hs_a` 含沪深京 A 股、`etf_hq_fund` 是场内基金、`sh_a` / `sz_a` 是单市场。
_LISTING_NODES = {
    "沪深A": "hs_a",
    "沪A": "sh_a",
    "深A": "sz_a",
    "ETF": "etf_hq_fund",
}

#: 一页多少条。★ 100 是**实测的上限**：`num=500` / `num=1000` 都只回 100 条。
#: 写大了不会报错、只会静默少给几条——那是最坏的一种，所以写死实测值。
_LISTING_PAGE = 100

#: 翻页之间的间隔（秒）。全市场是六十来页连着打，限一下速是基本的体面。
_LISTING_PAUSE = 0.25

#: 翻页上限（保险丝）：`hs_a` 实测 55 页还有货，正常永远撞不到这个数。
#: 撞到了说明接口在无限重复同一页，那时停下来比转圈强。
_LISTING_MAX_PAGES = 200

#: `fetch_json(url, params, timeout) -> 解析好的 JSON`。
#: 这是整个模块**唯一**碰网络的地方，也是测试的注入点：测试传一个假函数进来，
#: 既不联网也不需要 requests。
Fetcher = Callable[[str, Mapping[str, Any], float], Any]


def _http_raw(url: str, params: Mapping[str, Any], timeout: float = _DEFAULT_TIMEOUT) -> bytes:
    """发一次 GET，返回**原始响应体**。失败一律抛 `DataSourceUnavailable`。

    ★ 失败**绝不能**变成 `NoDataError`：`DataPortal` 只吞 `NoDataError`
    （`portal.py:150-160`，语义是"这只标的尚未上市"）。网络故障若被翻译成
    它，那只标的会**从回测里静默消失**——净值少了一条线，界面一字不报。
    """
    query = urlencode({k: v for k, v in params.items() if v is not None})
    request = Request(f"{url}?{query}", headers={"User-Agent": _USER_AGENT})
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read()
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise DataSourceUnavailable(
            f"请求 {url} 失败：{type(exc).__name__}: {exc}"
        ) from exc


def _decode(raw: bytes) -> str:
    """两家通道的编码不保证一致（腾讯行情是 GBK），先 utf-8 再 gbk。

    比 `errors="replace"` 好：后者会"成功"解出一串乱码名字，而乱码名字
    在界面上看着像一只真标的。
    """
    for encoding in ("utf-8", "gbk"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError as exc:
            last = exc
    raise DataError(f"响应既不是 utf-8 也不是 gbk：{last}") from last


#: 非 ASCII 字符的 `\uXXXX` 转义。腾讯 suggest **有时**这么回（见 `_unescape`）。
_ESCAPED_CHAR = re.compile(r"\\u([0-9a-fA-F]{4})")


def _unescape(text: str) -> str:
    """`'\\u6807\\u666e500ETF\\u535a\\u65f6'` → `'标普500ETF博时'`。

    ★ 同一个接口在本机量到**两种形状**（都是实测）：
      * 2026-09-13：`v_hint="sh~600519~贵州茅台~gzmt~GP-A";`——真正的 GBK 中文，
        `tests/test_data_web_source.py` 的 `_SEARCH_PAYLOAD` 就是照那次剪的；
      * 2026-09-19：`v_hint="sh~513500~\\u6807\\u666e500ETF\\u535a\\u65f6~…"`——
        **整个响应是纯 ASCII**，中文全被转义成字面量 `\\uXXXX`（实测连打三次
        都一样，`q` 用 ASCII 的 `600519` 也一样）。
    ★ 所以这**不是编码问题**：`_decode` 那一层没错，字节本来就全是 ASCII。
      是**载荷格式**问题——转义串原样送去界面，用户看到的就是
      `\\u6807\\u666e500ETF\\u535a\\u65f6`，而它**不报错**，只是每个候选名都
      长这样。两种形状都得认：没有 `\\u` 的串原样返回，真中文一个字符都不动。

    ★ 只还原 `\\uXXXX`（BMP 内，够 A 股标的用）。`\\ud83d\\ude00` 那种代理对
      实测没见过，但仍然接住：不接的话它会炸在 `NameTable.save()` 写盘那一步
      （`UnicodeEncodeError`），而这里两行就能合回去。
    """
    if "\\u" not in text:
        return text
    out = _ESCAPED_CHAR.sub(lambda m: chr(int(m.group(1), 16)), text)
    if any("\ud800" <= ch <= "\udfff" for ch in out):
        # 高位 + 低位两个合回一个字符；真落单的那个换成 U+FFFD 也好过炸。
        out = out.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return out


def _http_json(url: str, params: Mapping[str, Any], timeout: float = _DEFAULT_TIMEOUT) -> Any:
    """默认取数实现：标准库 urllib。失败一律抛 `DataSourceUnavailable`。"""
    raw = _http_raw(url, params, timeout)

    last: Exception | None = None
    for encoding in ("utf-8", "gbk"):
        # 这里**不**复用 `_decode`：解码与 json 解析要放在同一个 try 里一起
        # 重试——`_decode` 认了 utf-8 而 JSON 解不出时，还是得回退 gbk。
        try:
            return json.loads(raw.decode(encoding))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            last = exc
    raise DataError(f"{url} 的响应无法解析为 JSON：{last}") from last


def _secid(code: str) -> str:
    """`'600519'` → `'sh600519'`。已经带前缀的原样返回。

    ★ 代码段有**真实歧义**：`000001` 既是深市股票（平安银行）也是沪市指数
    （上证指数），`000300` 是沪深300指数而深市没有这只股票。规则猜不出来，
    所以指数请**显式带前缀**传 `'sh000300'`；不带的按首位数字当股票处理，
    猜错了会得到一个 `NoDataError`（而不是默默画出另一只标的的行情）。

    手敲代码容易踩这个歧义，`search_instruments` 给的是**带前缀**的那一个，
    所以"搜出来的代码"永远比"凭记忆敲的代码"可靠。

    ★ 境外市场另有一套前缀，**大小写不能归一**：腾讯那边 `usDJI` 取得回来、
    `usdji` 报 `{"msg":"param error","data":[]}`（实测 2026-09-16，同批
    `usIXIC` / `usINX` / `usNDX` 一致）。A 股那三个前缀后面只跟数字，所以
    原来的 `lower()` 无害；境外前缀后面跟的是**大写符号**，`lower()` 会把
    一个能用的代码改成一个取不到数的代码，而报出来的是"这只标的没行情"
    ——正好指错方向。所以境外这一段**原样透传**。
    """
    text = str(code).strip()
    lowered = text.lower()
    if lowered[:2] in ("sh", "sz", "bj"):
        return lowered
    if lowered[:2] == "us":
        return text
    if not (len(text) == 6 and text.isdigit()):
        raise DataError(
            f"{code!r} 不是 6 位数字代码。真实行情通道**取数**只认代码"
            "（合成数据源可以按名字取——名字是它自己造的）。"
            "中文名先用 `search_instruments` 查成代码，或用 '510300' 这样的代码，"
            "指数请显式带前缀，如 'sh000300'。"
        )
    if text.startswith("920"):          # 北交所新代码段，首位是 9 但不是沪市
        return "bj" + text
    head = text[0]
    if head in "569":                   # 沪市：60/68 股票、51x/56x/58x ETF、90x B 股
        return "sh" + text
    if head in "0123":                  # 深市：00/30 股票、12x 转债、15x/16x ETF、39 指数
        return "sz" + text
    if head in "48":                    # 北交所：43/83/87/88
        return "bj" + text
    raise DataError(f"认不出 {code!r} 属于哪个市场（首位是 {head!r}）。")


def is_quote_code(code: str) -> bool:
    """这个字符串是不是真实行情通道取得到的代码。

    界面用它做即时提示。**规则只有一处**——就是上面的 `_secid`，这里不重抄
    一遍前缀表，否则两边迟早会各说各话。

    ★ 中文简称（旧代码大量使用的 `'沪深300ETF'`）在这里仍然是 `False`：这个
    函数判的是"**取数**认不认"。名字走的是另一条路——先用
    `search_instruments` 换成代码，再回到这里。
    """
    try:
        _secid(code)
    except DataError:
        return False
    return True


def _clamp_range(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """只留 `[start, end]` 内的行。两个通道都可能给多。"""
    return frame[(frame["date"] >= start) & (frame["date"] <= end)]


# --------------------------------------------------------------------------- 通道


class QuoteTransport(ABC):
    """一个行情通道。注入点就是它——测试传一个假的进来，全程不联网。

    `fetch` 返回的表**不需要**是标准形态（列名可以是通道自己的），
    规整交给 `standardize_bars` 收口；但 `date` 必须是可解析的日期、
    `open/high/low/close/volume` 必须齐全且是同一套语义——★ 列序
    最容易在这里弄错，且弄错了不会报错（见模块顶部）。
    """

    name: str = "unknown"

    @abstractmethod
    def supports(self, fqt: int) -> bool:
        """这个通道给不给得了 `fqt`（0 不复权 / 1 前复权 / 2 后复权）。"""

    @abstractmethod
    def fetch(self, code: str, start, end, fqt: int = 1) -> pd.DataFrame:
        """取 `[start, end]` 的日线。空 → `NoDataError`；通道不通 → `DataSourceUnavailable`。"""


# ------------------------------------------------------------------ 前复权重建

#: 分段线性拟合的残差容差（元）。腾讯的价是 2 位小数、复权价 3 位小数，
#: 落在真实直线上时的残差实测 ≤ 0.001；0.02 只用来把「不是同一条线」切出来。
_QFQ_SEGMENT_TOL = 0.02


def _ols_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """最小二乘直线 `y = a·x + b`。"""
    mx, my = float(x.mean()), float(y.mean())
    sxx = float(((x - mx) ** 2).sum())
    if sxx <= 1e-12:
        return 0.0, my
    a = float(((x - mx) * (y - my)).sum()) / sxx
    return a, my - a * mx


def _best_split(x: np.ndarray, y: np.ndarray) -> int | None:
    """把一段切成两截、残差平方和之和最小的那个下标。

    ★ 用前缀和把每个候选下标的 SSE 一起算（O(n)）。n=2500 的全历史逐点重拟合
      是 O(n²)，每次取数都要重算一遍，太慢；而这一步只是在找「哪一天断的」。
    """
    n = len(x)
    if n < 6:
        return None
    cx = np.concatenate(([0.0], np.cumsum(x)))
    cy = np.concatenate(([0.0], np.cumsum(y)))
    cxx = np.concatenate(([0.0], np.cumsum(x * x)))
    cxy = np.concatenate(([0.0], np.cumsum(x * y)))
    cyy = np.concatenate(([0.0], np.cumsum(y * y)))
    ks = np.arange(2, n - 1)

    def sse(s, e):
        c = e - s
        sx = cx[e] - cx[s]
        sy = cy[e] - cy[s]
        vx = (cxx[e] - cxx[s]) - sx * sx / c
        vy = (cyy[e] - cyy[s]) - sy * sy / c
        cov = (cxy[e] - cxy[s]) - sx * sy / c
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = np.where(vx > 1e-12, cov * cov / vx, 0.0)
        return np.maximum(vy - gain, 0.0)

    total = sse(np.zeros_like(ks), ks) + sse(ks, np.full_like(ks, n))
    return int(ks[int(np.argmin(total))])


def _segment_bounds(raw: np.ndarray, qfq: np.ndarray) -> list[int]:
    """把 `(raw, qfq)` 切成段：每段都落在同一条 `qfq = a·raw + b` 上。

    返回各段起点下标（含 `len(raw)`）。★ 之所以是「分段线性」：腾讯的前复权
    是 `qfq = (raw − 累计现金分红) / 送转倍数`——两次除权之间 a、b 都是常数，
    除权除息日那天才换一组。
    """
    bounds = {0, len(raw)}
    stack = [(0, len(raw))]
    while stack:
        s, e = stack.pop()
        x, y = raw[s:e], qfq[s:e]
        a, b = _ols_line(x, y)
        if float(np.abs(y - (a * x + b)).max()) <= _QFQ_SEGMENT_TOL:
            continue
        cut = _best_split(x, y)
        if cut is None:
            continue
        cut += s
        if not (s < cut < e):
            continue
        bounds.add(cut)
        stack.append((s, cut))
        stack.append((cut, e))
    return sorted(bounds)


def _multiplicative_factor(raw: np.ndarray, qfq: np.ndarray) -> np.ndarray:
    """腾讯「减法前复权」→ 标准乘法前复权的每日因子。

    ★ 实测（2026-12-19，`sz000333`/`sh600519`/`sh601088`/`sh600036`/`sh600900`）：
      腾讯的 `qfqday` 是 `qfq = (raw − 累计现金分红) / 送转倍数`，现金分红**按
      减法扣**。分红多的老股（美的、茅台、神华…）累计分红能超过当年股价，
      于是前复权价**变成负数**；还没变负的那一段也被压得很低，日收益被放大
      「原价/前复权价」倍（000333 在 2016-06-27 的真实涨幅约 −1%，前复权序列
      上是 +105%）。所以不能只把负价裁掉，得换成标准的**乘法**复权。

      标准口径（除权参考价）：对每个除权除息日 e，
          k_e = (P[e−1] − d_e) / (P[e−1] × (1 + s_e))
      其中 d_e 是每股现金分红、s_e 是送转比例。前复权价 = 原价 × ∏_{e>t} k_e。

      从分段参数反推 d_e、s_e：
          a1, b1 = 分段前的 `qfq = a·raw + b` → R1 = 1/a1，D1 = −b1/a1
          a2, b2 = 分段后
          1 + s_e = a2/a1； d_e = D1 / (1 + s_e) − D2

    ★ 这是个**重建**，不是查表：`docs/backtest-system-redesign.md` 说过
      「当前前复权日线会被供应商追溯改写」，而在本机拿不到一张独立的除权
      除息表（东财被 RST）。重建的依据只有同一家接口给的两条序列
      （`day` 与 `qfqday`），所以它对「腾讯怎么算的」这个假设是敏感——
      切段后每段残差 > 容差就整段不算数（`_segment_bounds` 里那一步），
      重建完还有非正价就直接退回腾讯的原序列（见 `_adjusted_qfq`）。
    """
    factor = np.ones(len(raw), dtype=float)
    bounds = _segment_bounds(raw, qfq)
    for i in range(1, len(bounds) - 1):
        k = bounds[i]
        a1, b1 = _ols_line(raw[bounds[i - 1]:k], qfq[bounds[i - 1]:k])
        a2, b2 = _ols_line(raw[k:bounds[i + 1]], qfq[k:bounds[i + 1]])
        if a1 <= 0 or a2 <= 0:
            continue
        mult = a2 / a1                      # = 1 + 送转比例
        d = (-b1 / a1) / mult - (-b2 / a2)  # 每股现金分红
        p = float(raw[k - 1])
        if p <= 0:
            continue
        kk = (p - d) / (p * mult)           # 除权参考价 ÷ 前收盘价
        if not (0.05 < kk < 5):
            continue
        factor[:k] *= kk
    return factor


def _adjusted_qfq(raw: pd.DataFrame, qfq: pd.DataFrame) -> pd.DataFrame:
    """把同区间的「不复权 + 腾讯前复权」重建成**标准乘法前复权**。

    两条序列的日期必须逐行对得上，对不上就原样返回腾讯的 `qfq`（改动前的
    行为）——错的调整比不调整更坏，但那也不该把一次取数变成异常。
    """
    if len(raw) != len(qfq) or raw["date"].tolist() != qfq["date"].tolist():
        return qfq
    x = raw["close"].to_numpy(dtype=float)
    y = qfq["close"].to_numpy(dtype=float)
    factor = _multiplicative_factor(x, y)
    out = raw.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = raw[col].to_numpy(dtype=float) * factor
    prices = out[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        return qfq      # 重建没修好就别换：至少和改动前的行为一样
    return out


class TencentTransport(QuoteTransport):
    """腾讯行情通道。★ 本机实测**唯一**同时给「前复权 + 任意起止区间」的通道。

    业务上这一点很要紧：跨分红送股的区间如果只有不复权价，除权日那根跳空会被
    回测当成真实跌幅，策略会在那天"看到"一个并不存在的下跌。
    """

    name = "腾讯"

    url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    #: 单次请求的根数。实测：请求 700 会**真的给 700**，请求 1000 / 2000 会被
    #: **悄悄**截回 640（没有报错、没有提示）。所以固定按 640 分页，不去试探上限
    #: ——那条边界的行为不可靠，而少给了不会响。
    page_rows = 640
    #: 分页的圈数上限。按 640 根/圈算，够 1000 年日线；只是为了不让任何意外
    #: （比如通道开始"永远返回同一页"）变成一个死循环。
    max_pages = 400

    #: fqt → (请求里的复权后缀, 响应里的节点名)。两处**不同名**：请求是
    #: `qfq`，响应回来的是 `qfqday`。写成一个字典而不是两处 if，是为了让
    #: "新增一种复权"只有一个地方要改。0 的请求后缀是空串——接口用"没有后缀"
    #: 表示不复权，而不是 `none`。
    _FQ = {0: ("", "day"), 1: ("qfq", "qfqday"), 2: ("hfq", "hfqday")}

    #: 复权口径的中文名，**只用来写报错**。键就是 `_FQ` 的键（fqt），新增一种复权时
    #: 这里会跟着缺一项——那是故意的：缺了会 `KeyError`，而不是悄悄回退成一句含糊话。
    _FQ_NAMES = {1: "前复权", 2: "后复权"}

    #: 响应里成交量那一列 → **股** 要乘多少。腾讯给 A 股的是「手」。
    #: ★ 做成类属性而不是写死在 `_parse` 里，是因为**同一列在不同市场不是一个量纲**：
    #:   美股给的是原始股数（见 `TencentUsTransport`）。写死的话，那个通道回来的
    #:   成交量会被凭空乘 100，而屏幕上只是一根高矮不同、看着完全正常的柱子。
    _volume_scale = _LOTS_PER_HAND

    def __init__(self, fetch_json: Fetcher | None = None, timeout: float = _DEFAULT_TIMEOUT):
        self._fetch = fetch_json or _http_json
        self._timeout = timeout

    def supports(self, fqt: int) -> bool:
        return int(fqt) in self._FQ

    def fetch(self, code: str, start, end, fqt: int = 1) -> pd.DataFrame:
        if not self.supports(fqt):
            raise DataError(f"{self.name}通道不支持 fqt={fqt}（可选 0 不复权 / 1 前复权 / 2 后复权）")
        # ★ 这条通道**不服务美股**，而且必须**主动拒绝**，不能靠"取回来是空的"
        #   来兜住：实测它对美股指数**不报错、回一根当天**（`usDJI` 请求一个月
        #   只给 1 行）。那是个成功的返回值，回退链会就此停下，屏幕上出现一根
        #   孤零零的 K 线——比报错难查得多。美股走下面那个
        #   `TencentUsTransport`（同站点、另一个接口）。
        if str(code).strip().lower().startswith("us"):
            raise DataSourceUnavailable(
                f"{self.name}通道不服务美股（{code}）：这个接口对美股只回当天一根。"
                "美股指数由 `TencentUsTransport` 负责。"
            )
        suffix, node_key = self._FQ[int(fqt)]
        secid = _secid(code)
        start_ts, end_ts = normalize_date(start), normalize_date(end)

        rows, last_node = self._pages(secid, start_ts, end_ts, suffix, node_key)
        if not rows:
            raise self._empty(last_node, fqt, code, start, end)
        frame = self._parse(rows, code, start_ts, end_ts)

        if int(fqt) == 1:
            # ★ 前复权要再取一份**不复权**的 `day`：腾讯的 `qfqday` 是减法复权，
            #   分红多的老股会把历史价减成负数（见 `_multiplicative_factor`）。
            #   两条序列都是同一个接口给的，所以只多一次（同区间的）往返。
            raw_rows, _ = self._pages(secid, start_ts, end_ts, *self._FQ[0])
            if raw_rows:
                raw_frame = self._parse(raw_rows, code, start_ts, end_ts)
                frame = _adjusted_qfq(raw_frame, frame)
        return frame

    def _pages(self, secid: str, start_ts: pd.Timestamp, end_ts: pd.Timestamp,
               suffix: str, node_key: str) -> tuple[list[list], dict]:
        """按 `suffix` 往回翻页，返回（区间内全部行, 最后一页的节点）。

        ★ 返回的是**区间末尾**的连续 N 根（实测 end=2022-05-17 时精确回到
          2022-05-17 收尾），所以往前翻页：把 end 挪到上一页首根的前一天。
        """
        pages: list[list[list]] = []
        cursor = end_ts
        last_node: dict = {}
        for _ in range(self.max_pages):
            last_node = self._page(secid, start_ts, cursor, suffix)
            rows = list(last_node.get(node_key) or [])
            if not rows:
                break
            pages.append(rows)
            first = normalize_date(rows[0][0])
            if first <= start_ts:
                break
            cursor = first - pd.Timedelta(days=1)
        return [row for page in pages for row in page], last_node

    def _empty(self, node: dict, fqt: int, code: str, start, end) -> NoDataError:
        """取空了，**先说清楚到底是哪种空**。

        ★ 腾讯对少数标的根本不维护复权序列：请求 `qfq` 回去的节点里**没有**
        `qfqday`，只有不复权的 `day`（实测 `sz159655` 标普500ETF华夏，
        2026-09-13；同批另外 7 只 ETF 都正常，所以这不是普遍现象）。

        原来的写法只看 `qfqday`，取空就报「没有 159655 的行情」——把
        **"这只标的没有复权价"** 说成了 **"这只标的没数据"**。两句话对使用者
        的意思完全不同：前者该换口径或换标的，后者该去查代码写错没有。
        `docs/semantics.md` 那条"不许把猜测写成事实"说的就是这种事。

        ★ `day` 在这里**只用来分辨原因，绝不拿它当兜底数据**：那是不复权价，
        除权日的跳空会被策略当成真实跌幅。所以照样抛 `NoDataError`——
        异常类型不变，只把话说准（换类型会动到 `FallbackSource` /
        `DataPortal` 的分支语义，那是另一件事）。
        """
        unadjusted = self._FQ[0][1]
        if node.get(unadjusted):
            kind = self._FQ_NAMES[fqt]
            return NoDataError(
                f"{self.name}通道**有** {code} 的行情，但**没有它的{kind}序列**："
                f"请求 {kind} 时接口只回了不复权数据，所以 {start}~{end} 取不到。"
                "★ 这不是数据缺口，是该标的在腾讯没有复权数据。"
                "改用不复权口径能取到，但那是**不复权**价，除权日的跳空会被策略"
                "当成真实跌幅——跑之前先想清楚这一点。"
            )
        return NoDataError(f"{self.name}通道在 {start}~{end} 没有 {code} 的行情")

    def _page(self, secid, start: pd.Timestamp, end: pd.Timestamp, suffix: str) -> dict:
        """取一页，返回响应里那只标的的**整个节点**（不是只挑好的那一列）。

        返回整个节点是 `_empty` 需要的：它得看见 `qfqday` 之外还有没有 `day`，
        才能分辨"没数据"和"没复权数据"。挑完再返回就看不出来了。
        """
        payload = self._fetch(
            self.url,
            {"param": f"{secid},day,{start:%Y-%m-%d},{end:%Y-%m-%d},{self.page_rows},{suffix}"},
            self._timeout,
        )
        return ((payload or {}).get("data") or {}).get(secid) or {}

    def _parse(self, rows: Sequence, code: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        records = []
        for row in rows:
            # 正常的行是 6 个字段；偶尔会多一个 dict（除权除息信息，例如
            # `{'cqr': '2024-12-20', 'FHcontent': '10派238.82元'}`）。取前 6 个。
            if not isinstance(row, (list, tuple)) or len(row) < 6:
                continue
            records.append({
                "date": normalize_date(row[0]),
                "open": float(row[1]),
                # ★ 第 2 列是**收盘**，第 3 列才是最高。见模块顶部实测。
                "close": float(row[2]),
                "high": float(row[3]),
                "low": float(row[4]),
                "volume": float(row[5]) * self._volume_scale,
            })
        if not records:
            raise NoDataError(f"腾讯通道返回的 {code} 行情为空或格式无法识别")
        frame = pd.DataFrame.from_records(records)
        frame = _clamp_range(frame, start, end)
        # ★ 翻页是**从后往前**取的（先要区间末尾那一页），所以把几页拼起来是
        #   **倒序**的。不在这里排一次，交给下游的就是一张时间倒流的表——
        #   `standardize_bars` 确实会排序，但通道层的输出不该指望下游替它收拾：
        #   任何直接用通道返回值的地方都会踩到（这一条是被分页测试抓出来的）。
        frame = frame.sort_values("date").drop_duplicates("date", keep="last")
        return frame.reset_index(drop=True)


class TencentUsTransport(TencentTransport):
    """腾讯的**美股指数**通道：同一个站点，**另一个接口**。

    ★ 为什么不给 `TencentTransport` 加个 if 就完事——三条实测差异，
    每一条单独看都能让人把"取不到数"误诊成"这只标的没有行情"：

    1. `fqkline/get`（父类那个接口）对美股指数**只回当天一根**：实测
       `usDJI,day,2026-08-20,2026-09-16,640,qfq` 只给 1 行，而同参数的
       `sh000001` 给 20 行。所以那个接口在这里是废的。
    2. `usfqkline/get` **认根数、不认日期**：带上起止日期请求
       2026-01-01~2026-09-16，回来的仍是"最近 641 根"。于是父类那段
       "把 `end` 往前挪一页"的分页循环在这里**一步都走不动**——每一页拿回
       同一批，`first <= start` 永远不成立，会一路空转到 `max_pages=400`。
       400 次请求换回同一份数据，而且**不报错**。
    3. 根数上限是硬边界，且**失败方式是返空**：`N=640` 给 641 行，
       `N=2000` 给 **0 行**（不是截断到 640，是干净的 `{"version"}`）。
       所以根数按实测的 640 取死，不去试探上限。

    另外两条口径上的事：

    * **后缀必须给，且给 `qfq`**。不给后缀（`usDJI,day,,,640,`）回的是
      `{"version"}` 零行——和"这只标的没数据"长得一模一样。给了之后
      `qfq` 与 `hfq` 回的**数字完全相同**，节点名也**永远是 `day`**
      （不是 `qfqday`）。也就是说这个后缀只是一个"请给数据"的开关，
      返回值是**不复权**的。指数本来就没有除权除息，所以这不是问题，
      但 `supports()` 必须照实说：**只支持 `fqt=0`**。
    * 因此父类的 `_FQ` 在这里**不能用**——那张表的节点名是按后缀变的。
      下面自己写一张，只有一列。
    """

    name = "腾讯美股"
    url = "https://web.ifzq.gtimg.cn/appstock/app/usfqkline/get"
    #: 一次要多少根。640 是实测的上限（再多直接返空，见 docstring 第 3 条）。
    #: 640 个交易日 ≈ 2.5 年，够看。
    rows = 640

    #: 请求里的固定后缀。**不是**复权口径，是"请给数据"的开关（见 docstring）。
    _REQUEST_SUFFIX = "qfq"
    #: 响应里的节点名。**永远是 `day`**，不随后缀变。
    _NODE_KEY = "day"
    #: ★ 美股指数这一列给的是**原始股数**，不是「手」。沿用父类的 ×100 会让
    #: 成交量凭空大 100 倍——图上只是一根高矮不同、看着完全正常的柱子。
    _volume_scale = 1

    def supports(self, fqt: int) -> bool:
        """只有不复权。指数没有除权除息，`fqt=1` 在这条通道上**不存在**
        ——报 False 而不是悄悄按 0 处理：那会让"前复权"这个说法出现在
        一个根本没做复权的地方。"""
        return int(fqt) == 0

    def fetch(self, code: str, start, end, fqt: int = 1) -> pd.DataFrame:
        if not self.supports(fqt):
            raise DataError(
                f"{self.name}通道只有**不复权**价（fqt=0），给不了 fqt={fqt}。"
                "美股指数没有复权序列——指数本身不做除权除息调整。"
            )
        secid = _secid(code)
        start_ts, end_ts = normalize_date(start), normalize_date(end)

        payload = self._fetch(
            self.url,
            {"param": f"{secid},day,,,{self.rows},{self._REQUEST_SUFFIX}"},
            self._timeout,
        )
        node = ((payload or {}).get("data") or {}).get(secid) or {}
        rows = list(node.get(self._NODE_KEY) or [])
        if not rows:
            # ★ 拿父类的 `_empty`：它分辨"没数据"和"没有复权序列"的那套逻辑
            #   在这里退化成一个分支（这里只有不复权这一种序列），但报错
            #   措辞仍然比一句光秃秃的"没有行情"准确。
            raise self._empty(node, fqt, code, start, end)

        # ★ 这里**只有一次请求**，没有分页——见 docstring 第 2 条。
        #   接口忽略日期，所以"取回最近 640 根再裁到区间"是唯一可行的做法：
        #   区间比 640 个交易日更早时，早的那一段**取不到**，`_clamp_range`
        #   会把它静静切掉。这是这条通道的真实边界，不是 bug。
        return self._parse(rows, code, start_ts, end_ts)


class SinaTransport(QuoteTransport):
    """新浪行情通道：**只有不复权价**，单次最多约 1023 根，作为兜底。

    它存在的理由只有一个：腾讯那条路不通时，至少还能看到真实的价格与成交量。
    代价要写在使用者看得见的地方——不复权价在除权日会有一个真实存在的跳空，
    那不是行情，是分红。
    """

    name = "新浪"

    url = "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData"
    #: 实测：一次最多给 1023 根（`datalen` 再大也只有这些）。
    max_rows = 1023

    def __init__(self, fetch_json: Fetcher | None = None, timeout: float = _DEFAULT_TIMEOUT):
        self._fetch = fetch_json or _http_json
        self._timeout = timeout

    def supports(self, fqt: int) -> bool:
        return int(fqt) == 0

    def fetch(self, code: str, start, end, fqt: int = 1) -> pd.DataFrame:
        if not self.supports(fqt):
            raise DataSourceUnavailable(
                f"{self.name}通道只有**不复权**价（fqt=0），给不了 fqt={fqt}。"
                "要复权请用腾讯通道。"
            )
        symbol = _secid(code)
        start_ts, end_ts = normalize_date(start), normalize_date(end)
        # ★ 接口**没有起止日期**，只认"最近 N 根"——它给的是"到今天为止的最后
        #   N 根"。所以 N 必须按 start 到**今天**来估，不能按 start→end：
        #   实测请求 2024-12-16~2024-12-20 时，按窗口估出 22 根，拿回来的却是
        #   最近的 22 根（2026 年的），裁完一个字都不剩 → 报 NoDataError，
        #   而请求的窗口**明明有数据**。这个 bug 是联网冒烟测试抓出来的，
        #   离线夹具当时给的是固定几行，看不出来。
        today = pd.Timestamp.today().normalize()
        span = max(int((today - start_ts).days * 5 / 7) + 20, 1)
        payload = self._fetch(
            self.url,
            {"symbol": symbol, "scale": 240, "ma": "no",
             "datalen": min(span, self.max_rows)},
            self._timeout,
        )
        if not isinstance(payload, list) or not payload:
            raise NoDataError(f"{self.name}通道在 {start}~{end} 没有 {code} 的行情")

        frame = pd.DataFrame(payload)
        missing = [c for c in ("day", "open", "high", "low", "close", "volume") if c not in frame.columns]
        if missing:
            raise DataError(f"{self.name}通道返回的字段缺少 {missing}，实际为 {list(frame.columns)}")
        frame = frame.rename(columns={"day": "date"})
        frame["date"] = [normalize_date(v) for v in frame["date"]]
        for col in ("open", "high", "low", "close", "volume"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        # 新浪的成交量本来就是**股**，不换算——换算过的和没换算的混在一起，
        # 正是那种"看着都对"的静默错误。
        return _clamp_range(frame[["date", "open", "high", "low", "close", "volume"]],
                            start_ts, end_ts)


# --------------------------------------------------------------------------- 数据源


class HttpQuoteSource(DataSource):
    """把上面的通道拼成一个可用的 `DataSource`，按顺序回退。

    契约与别处一致，但有三条额外约束：

    * **必须给 `start` 与 `end`**。合成数据源能"从上市那天开始"，真实行情没有
      这个边界，无界请求等于把整个历史拉下来。
    * 只支持日线（`freq='d'`）。周线/分钟线的接口行为没有实测过，不写没验证的代码。
    * 通道回退**只回退到下一个通道**，绝不把失败翻译成 `NoDataError`
      ——理由见 `_http_json` 的注释。
    """

    name = "http"

    def __init__(self, transports: Iterable[QuoteTransport] | None = None, *,
                 fetch_json: Fetcher | None = None, timeout: float = _DEFAULT_TIMEOUT):
        #: 顺序即优先级。腾讯在前：它给前复权，而回测要的正是复权价。
        #: ★ 美股指数**必须**排在腾讯后面、新浪前面：它是同站点的另一个接口，
        #:   而腾讯那条对 `us*` 是主动拒绝的（见 `TencentTransport.fetch`），
        #:   所以两家不会互相抢。新浪不认识 `us` 前缀，排最后只是兜个底。
        #: 传 `fetch_json` 时几个通道共用它——测试只需要注入一次。
        if transports is None:
            transports = (
                TencentTransport(fetch_json, timeout),
                TencentUsTransport(fetch_json, timeout),
                SinaTransport(fetch_json, timeout),
            )
        self.transports = tuple(transports)
        if not self.transports:
            raise ValueError("至少要有一个行情通道")
        #: 上一次取数真正用到的通道名，以及需要告诉用户的话（例如"区间被截断了"）。
        self.last_transport: str | None = None
        self.notes: list[str] = []
        #: 留一份给 `list_symbols` —— 那个接口跟行情通道无关（它打的是新浪的
        #: 列表接口，不是腾讯/新浪的 K 线接口），但同样只用标准库，也同样
        #: 需要一个测试注入点。
        self._fetch_json = fetch_json or _http_json
        self._timeout = timeout

    def get_bars(self, code: str, start=None, end=None, freq: str = "d", fqt: int = 1) -> pd.DataFrame:
        if freq != "d":
            raise NotImplementedError(
                f"真实行情源目前只支持日线（freq='d'），收到 {freq!r}。"
                "周线与分钟线的接口行为没有实测过。"
            )
        if start is None or end is None:
            raise DataError(
                "真实行情源必须同时给出 start 与 end——它没有「上市那天」这种自然边界，"
                "无界请求等于把整个历史拉下来。"
            )
        start_ts, end_ts = normalize_date(start), normalize_date(end)
        if start_ts > end_ts:
            raise DataError(f"起始日期 {start_ts:%Y-%m-%d} 晚于结束日期 {end_ts:%Y-%m-%d}。")

        fqt = int(fqt)
        self.last_transport = None
        self.notes = []
        failures: list[tuple[str, Exception]] = []
        for transport in self.transports:
            try:
                raw = transport.fetch(code, start_ts, end_ts, fqt=fqt)
                bars = standardize_bars(raw, code)
            except NoDataError as exc:
                failures.append((transport.name, exc))
                continue
            except (DataSourceUnavailable, DataError) as exc:
                # 通道不通 / 数据坏了：换下一个通道，但**记住**原因，
                # 全都失败时要把这些原因原样报给用户。
                failures.append((transport.name, exc))
                continue

            bars = bars.loc[start_ts:end_ts]
            if len(bars) == 0:
                failures.append((transport.name, NoDataError(f"{transport.name}通道没给出 {start_ts:%Y-%m-%d} 之后的行情")))
                continue

            self.last_transport = transport.name
            if bars.index[0] > start_ts:
                # 通道有能力上限（新浪 1023 根），拿不到更早的数据时**要说出来**：
                # 否则用户以为回测跑了五年，其实只有四年。
                self.notes.append(
                    f"{transport.name}通道只能取到 {bars.index[0]:%Y-%m-%d} 及之后的数据，"
                    f"你请求的起点 {start_ts:%Y-%m-%d} 更早。回测区间被前面截掉了一截。"
                )
            return bars

        _raise_all_failed(code, failures)

    def list_symbols(self, market: str = "沪深A") -> pd.DataFrame:
        """整个市场的 `代码 / 名称`——名称表（`data/names.py`）的数据来源。

        ★ 它跟**行情**是两回事：打的不是 K 线接口，而是新浪的列表接口，
          所以行情通道全挂了它照样好使（反过来也一样）。
        """
        return fetch_listing(market, fetch_json=self._fetch_json, timeout=self._timeout)

    def __repr__(self) -> str:
        return f"HttpQuoteSource({[t.name for t in self.transports]})"


def _raise_all_failed(code: str, failures: Sequence[tuple[str, Exception]]) -> NoReturn:
    """所有通道都失败时，抛**最说明问题的那一个**。见 `base.raise_all_channels_failed`。

    这里留一层薄壳只是为了不改动本文件里已有的调用点；政策本身已经上移到
    `data/base.py`，因为 `FallbackSource` 要按同一条规矩报错。
    """
    raise_all_channels_failed(code, failures)


# ------------------------------------------------------------------ 名字搜索

#: `fetch_text(url, params, timeout) -> 响应文本`。与 `Fetcher` 分开：搜索接口
#: 返回的不是 JSON，而是 `v_hint="..."` 这样一段 JS 赋值。测试注入点同样是它。
TextFetcher = Callable[[str, Mapping[str, Any], float], str]

#: 腾讯 suggest 接口。它返回 `市场~代码~名称~拼音~类型` 五段，条目之间用 `^`。
#:
#: ★ 为什么不用东财的 `searchapi`：实测**两个都通**（2026-09-13），但腾讯这个
#: 与本模块的行情主通道同源——同一家一旦通就一起通、一起不通，运维上只有
#: 一个变量。东财的行情域名在本机是被拒的（见模块顶部那张表），把搜索挂在
#: 它身上会出现"搜索能用、取数不能用"这种更难解释的状态。
_SEARCH_URL = "https://smartbox.gtimg.cn/s3/"

#: 类型代号 → 人话。**认不出来就原样显示代号**，不猜：这张表漏了一个类型，
#: 显示成 `QZ` 只是不好看，而"猜成股票"会让用户按错误的手续费规则去读结果。
_KINDS = {
    "ZS": "指数",
    "ETF": "ETF",
    "LOF": "LOF",
    "GP": "股票",
    "GP-A": "股票",          # 实测：A 股就是 `GP-A`，不是裸的 `GP`
    "GP-B": "股票",
    "ZQ": "债券",
    "QZ": "权证",
    "FJ": "分级",
}


@dataclass(frozen=True)
class SearchHit:
    """一条搜索命中。`code` 已经是**本模块认的代码形式**（见 `_quote_code`）。"""

    code: str
    name: str
    kind: str
    market: str

    @property
    def label(self) -> str:
        """侧栏上那一行。**代码在前**——用户最终要往代码框里填的就是它。"""
        return f"{self.code} · {self.name} · {self.kind}"


def _quote_code(market: str, code: str) -> str:
    """搜索命中 → 取数通道认的代码形式。

    ★ 能裸写就裸写（`510300`），**只在裸写会被读成另一个市场时**加前缀。
    `000001` 裸着是深市平安银行，而上证指数也是 `000001`；`000300` 是沪深300
    指数，深市没有这只股票。判据直接**复用 `_secid`**，不另抄一张前缀表——
    抄一份就会在两处不一致时给出一个"搜索给的代码取不到数"的死结。
    """
    try:
        if _secid(code) == market + code:
            return code
    except DataError:
        pass
    return market + code


def _parse_hits(text: str, limit: int) -> list[SearchHit]:
    """`v_hint="..."` → 命中列表。

    ★ 格式是五段制，**段数不对的条目直接丢**，不去猜缺了哪一段：猜错一段的
    后果是把拼音当成名称显示出来（看着像一串乱码名字，用户会以为通道坏了）。

    ★ 名称要过 `_unescape`：这条通道**有时**把中文回成字面量 `\\uXXXX`，
      不过那一手的后果和上面那句一模一样——一串"乱码名字"，而且**不报错**。
      只还原名称段：拼音和类型段按构造就是 ASCII，`\\u` 出不来。
    """
    prefix = "v_hint="
    start = text.find(prefix)
    if start < 0:
        return []
    body = text[start + len(prefix):].strip().strip(";").strip().strip('"')
    if not body:
        return []

    hits: list[SearchHit] = []
    for entry in body.split("^"):
        parts = entry.split("~")
        if len(parts) < 5:
            continue
        market, code, name, _pinyin, raw_kind = parts[0], parts[1], parts[2], parts[3], parts[4]
        market = market.strip().lower()
        code = code.strip()
        if market not in ("sh", "sz", "bj") or not code:
            continue
        hits.append(SearchHit(
            code=_quote_code(market, code), name=_unescape(name.strip()), market=market,
            kind=_KINDS.get(raw_kind.strip().upper(), raw_kind.strip().upper() or "?"),
        ))
        if len(hits) >= limit:
            break
    return hits


def search_instruments(
    query: str,
    *,
    limit: int = 8,
    fetch_text: TextFetcher | None = None,
    timeout: float = _DEFAULT_TIMEOUT,
) -> list[SearchHit]:
    """按名字/拼音/代码搜标的 → 候选列表。**顺序即接口给的顺序**（相关度）。

    这是"中文简称取不到"那个限制的解药：通道按名字取不了数，但能按名字
    **查到代码**，之后一切照旧。

    ★ 返回**列表**而不是某一个：`'沪深300ETF'` 在沪市和深市各有一只以上，
    挑哪一只是用户的事，不是这里的事。静默取第一个的后果是屏幕上的代码和
    他敲的名字对不上，而数字看着完全正常——正是本模块一直在防的那种失败。

    空列表 = 确实没匹配（正常结果，不是错误）；通道不通 → `DataSourceUnavailable`。
    """
    text = (fetch_text or _http_text)(_SEARCH_URL, {"v": 2, "q": query, "t": "all"}, timeout)
    return _parse_hits(text, limit)


def _http_text(url: str, params: Mapping[str, Any], timeout: float = _DEFAULT_TIMEOUT) -> str:
    """默认搜索实现：同一个 urllib，返回文本（搜索接口不是 JSON）。"""
    return _decode(_http_raw(url, params, timeout))


def fetch_listing(
    market: str = "沪深A",
    *,
    fetch_json: Fetcher | None = None,
    timeout: float = _DEFAULT_TIMEOUT,
    pause: float = _LISTING_PAUSE,
    max_pages: int = _LISTING_MAX_PAGES,
    progress=None,
) -> pd.DataFrame:
    """整个市场的列表 → `code / name / market`（**不带前缀的 6 位代码**）。

    ★ 一页 100 条、沪深 A 股六十来页，所以要限速、要能中途停下来。翻到
      **不足一页**就说明到底了；接口在末尾给空数组也是同一个意思。
    ★ 某几页失败**不放弃整张表**：已经拿到的那些照样有用（名称表是"越全越好"
      而不是"全有或全无"）。但一页都拿不到时抛 `DataSourceUnavailable` ——
      那说明是通道不通，不是"这个市场没有标的"。
    ★ `progress(done, got)` 是给界面用的：六十页要跑几十秒，没有进度条用户
      会以为它卡死了。
    """
    node = _LISTING_NODES.get(market)
    if node is None:
        raise DataError(
            f"没有 {market!r} 这个市场。可选：{'、'.join(_LISTING_NODES)}"
        )
    fetch = fetch_json or _http_json

    rows: list[dict] = []
    failures: list[tuple[str, Exception]] = []
    page = 1
    while page <= max_pages:
        try:
            payload = fetch(_LISTING_URL, {
                "page": page, "num": _LISTING_PAGE,
                "sort": "symbol", "asc": 1, "node": node,
            }, timeout)
        except (DataSourceUnavailable, DataError) as exc:
            failures.append((f"第 {page} 页", exc))
            break
        if not isinstance(payload, list) or not payload:
            break            # 到底了（接口末尾给空数组）
        for item in payload:
            code = str(item.get("code") or "").strip()
            name = str(item.get("name") or "").strip()
            if not code or not name:
                continue
            rows.append({
                "code": code,
                "name": name,
                # `symbol` 是带市场前缀的那个（`sh600000` / `bj920000`），
                # 前缀就是市场——不需要另查一张表。
                "market": str(item.get("symbol") or "")[:2].upper(),
            })
        if progress is not None:
            progress(page, len(rows))
        if len(payload) < _LISTING_PAGE:
            break            # 最后一页
        page += 1
        if pause:
            time.sleep(pause)

    if not rows:
        _raise_all_failed(market, failures or [(market, NoDataError("列表接口返回了空表"))])
    frame = pd.DataFrame(rows)
    return frame.drop_duplicates(subset=["code"]).reset_index(drop=True)
