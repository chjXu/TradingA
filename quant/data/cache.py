"""行情落盘缓存：把取到过的日线存成 CSV，当天内不重复联网。

它是个 **`DataSource` 装饰器**——包住任意上游源，自己不改变接口，所以引擎、
门户、浏览页全都不需要知道它的存在。

为什么需要
----------
真实行情需要网络往返。历史日线默认由 qstock 批量取数；不可用时回退到本地
HTTP 通道。缓存按代码保存结果，让重复运行只请求未命中的标的。所以：

    真实行情 = FallbackSource（qstock → 腾讯 / 新浪） + DiskBarCache

两个设计要点
------------
1. **复权价会被追溯改写。** 前复权价不是"某天的历史事实"，而是"以最新一天为
   基准折算出来的"——每次除权都会把**整条历史**改写一遍。所以缓存判据不能是
   "文件在不在"，必须挂在 `as_of`（当时认定的最近已收盘交易日）上：除权必然发生
   在某个交易日，那天之后 `as_of` 就会前进、缓存自动失效重取。
   ★ 换句话说，**缓存只在同一个自然日内有效**，这正是"临时缓存"该有的样子。

2. **"缓存未命中"绝不能外泄成 `NoDataError`。** `DataPortal` 只吞 `NoDataError`
   （`portal.py:150-160`），那只标的会从回测里静默消失、界面一字不报。所以缓存
   自己的任何问题（文件缺了、CSV 坏了、`_meta.json` 读不动）一律**当未命中、
   回头去问上游**，绝不向上抛 `NoDataError`。

命中判据（两个不等号都要）
--------------------------
    文件存在 且 meta["requested_start"] <= start 且 meta["as_of"] >= end

* `requested_start <= start`：缓存是**更早**要来的，才能用它截出你这次要的窗口
  （截取由 `CsvSource.get_bars` 免费完成）。这样上市晚于 start 的股票也不会
  永远不命中——2015 年要来的文件里，2020 年上市的票第一根就是 2020 年。
* `as_of >= end`：缓存覆盖到了你要的截止日，才敢用。
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pandas as pd

from ..exceptions import NoDataError
from ..utils import normalize_date
from .base import DataSource, empty_bars, standardize_bars
from .calendar import latest_closed_session
from .sources.csv_source import CsvSource

__all__ = ["DiskBarCache", "DEFAULT_CACHE_ROOT"]

#: 默认落盘位置：仓库根下的 `data/cache/bars`。
#: ★ 根目录的 `/data/` 已经被 `.gitignore:12-18` 忽略（那条注释特意警告过不能
#: 写成 `data/`——那是任意层级匹配，会连 `quant/data/` 一起吃进去）。
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_ROOT = _REPO_ROOT / "data" / "cache" / "bars"

_META_NAME = "_meta.json"

#: 落盘 CSV 的格式版本。**改了上游数据的口径就 +1**，不然旧文件里的数字
#: 会继续当命中——2026-12-19 把腾讯前复权从「减法复权」重建成了「标准乘法
#: 复权」（`web_source._adjusted_qfq`），之前落盘的 `d_fqt1` 全是旧口径。
#: 旧条目没有这个字段 → 一律当未命中、回头重取。
_CACHE_FORMAT = 1


class _Frozen(DataSource):
    """把已经取到手的 frame 伪装成一个数据源，供 `CsvSource.dump` 写盘用。

    存在的理由只有一个：`dump` 的签名是"给它一个源、它自己去取"，而这里
    frame 已经在手里了。不这么做就得再调一次上游——真实行情下那是**多一次
    网络往返**，缓存反而让事情变慢。
    """

    name = "frozen"

    def __init__(self, frames: Mapping[str, pd.DataFrame]) -> None:
        self._frames = dict(frames)

    def get_bars(self, code: str, start=None, end=None, freq: str = "d", fqt: int = 1):
        try:
            frame = self._frames[code]
        except KeyError:
            raise NoDataError(f"没有 {code} 的数据") from None
        return frame


class DiskBarCache(DataSource):
    """给任意上游源加一层 CSV 落盘缓存。

    >>> cache = DiskBarCache(HttpQuoteSource())        # doctest: +SKIP
    >>> bars = cache.get_bars("600519", "2024-01-01", "2026-09-11")  # doctest: +SKIP
    >>> cache.describe()                               # doctest: +SKIP
    '缓存 1 只 / 0.1 MB / 截止 2026-09-11'

    `as_of_now` 可注入（测试用它钉住"今天是哪天"），默认就是
    `latest_closed_session()`——最近一个**已收盘**的交易日。
    """

    name = "cache"

    def __init__(
        self,
        upstream: DataSource,
        root: str | Path | None = None,
        *,
        enabled: bool = True,
        as_of_now: Callable[[], Any] | None = None,
    ) -> None:
        self.upstream = upstream
        self.root = Path(root) if root is not None else DEFAULT_CACHE_ROOT
        self.enabled = bool(enabled)
        self._as_of_now = as_of_now or latest_closed_session
        #: 目录 → CsvSource。CsvSource 自己带内存缓存，复用它就省得每次重读盘。
        #: ★ 写盘后必须把这个条目丢掉，否则它会拿内存里的旧 frame 骗我们。
        self._readers: dict[Path, CsvSource] = {}
        #: 命中/未命中计数，供 UI 展示与测试断言。
        self.hits = 0
        self.misses = 0
        self.name = f"cache({getattr(upstream, 'name', '?')})"

    # ------------------------------------------------------------ 路径

    def _dir(self, freq: str, fqt: int) -> Path:
        """同代码不同复权口径/周期分开放——它们的价格根本不是一回事。"""
        return self.root / f"{freq}_fqt{int(fqt)}"

    def _reader(self, directory: Path) -> CsvSource | None:
        if directory not in self._readers:
            if not directory.is_dir():
                return None
            self._readers[directory] = CsvSource(directory)
        return self._readers[directory]

    # ------------------------------------------------------------ 元数据

    def _meta_path(self, directory: Path) -> Path:
        return directory / _META_NAME

    def _meta(self, directory: Path) -> dict[str, Any]:
        """读 `_meta.json`。**读不动就当空的**——它只是个索引，坏了不该中断回测。"""
        try:
            raw = json.loads(self._meta_path(directory).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _write_meta(self, directory: Path, code: str, entry: dict[str, Any]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        meta = self._meta(directory)
        meta[code] = entry
        path = self._meta_path(directory)
        # 先写临时文件再 replace：中途崩掉也不会留下半个 JSON。
        tmp = path.with_name(_META_NAME + ".tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def _forget(self, directory: Path, code: str) -> None:
        """把一只标的从缓存里彻底剔除（文件坏了、或用不上了）。"""
        self._readers.pop(directory, None)
        bar_path = directory / f"{code}.csv"
        try:
            bar_path.unlink()
        except OSError:
            pass
        meta = self._meta(directory)
        if code in meta:
            meta.pop(code)
            path = self._meta_path(directory)
            try:
                path.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                encoding="utf-8")
            except OSError:
                pass

    # ------------------------------------------------------------ 取数

    def get_bars(self, code: str, start=None, end=None,
                 freq: str = "d", fqt: int = 1) -> pd.DataFrame:
        # 没有明确区间就**不缓存**，直接问上游。真实源本来就会因为缺区间而报
        # `DataError`（见 `web_source.HttpQuoteSource.get_bars`），那个错要原样传出去。
        if not self.enabled or start is None or end is None:
            return self.upstream.get_bars(code, start=start, end=end, freq=freq, fqt=fqt)

        lo, hi = normalize_date(start), normalize_date(end)
        directory = self._dir(freq, fqt)

        cached = self._read_cached(directory, code, lo, hi)
        if cached is not None:
            self.hits += 1
            return cached

        self.misses += 1
        # ★ 上游的失败（代码不存在 / 通道不通）一律**原样透传、不落盘**：
        #   把"取不到"缓存下来的话，一次网络抖动会被钉成永久结论。
        frame = self.upstream.get_bars(code, start=start, end=end, freq=freq, fqt=fqt)
        self._store(directory, code, frame, requested_start=lo, requested_end=hi)
        return frame

    def _read_cached(self, directory: Path, code: str, lo, hi) -> pd.DataFrame | None:
        """命中就返回窗口内的 frame，任何不对劲都返回 None（表示"去问上游"）。"""
        meta = self._meta(directory).get(code)
        if not isinstance(meta, dict):
            return None
        if meta.get("format") != _CACHE_FORMAT:
            return None
        try:
            if normalize_date(meta["requested_start"]) > lo:
                return None
            if normalize_date(meta["as_of"]) < hi:
                return None
        except Exception:      # noqa: BLE001  —— 元数据字段缺了/不是日期：当未命中
            return None

        reader = self._reader(directory)
        if reader is None:
            return None
        try:
            return reader.get_bars(code, start=lo, end=hi)
        except Exception:      # noqa: BLE001  —— 见类顶部第 2 条：缓存自己的
            # 毛病一律当成"没有缓存"。CSV 被手动改坏、被截断、区间被截空……
            # 都走这条路。**绝不能**在这里抛 NoDataError 上去。
            self._forget(directory, code)
            return None

    def _store(self, directory: Path, code: str, frame: pd.DataFrame, *,
               requested_start: pd.Timestamp, requested_end: pd.Timestamp) -> None:
        try:
            CsvSource.dump(_Frozen({code: frame}), [code], directory)
        except OSError:
            # 盘写不进去（只读盘、没权限）：不该让回测失败，只是这次没缓存。
            return

        #: 这份数据的覆盖范围止于"上游当时能给的最近已收盘交易日"与"你这次要的
        #: 截止日"里更早的那个。★ 少了这个 min 就会撒谎：你只要到 2024 年底，
        #: 却声称自己有到 2026-09-11 的数据，下一次请求就会拿这份残缺文件当命中。
        vendor_latest = normalize_date(self._as_of_now())
        as_of = min(vendor_latest, requested_end)
        self._readers.pop(directory, None)      # 见 _readers 的注释
        self._write_meta(directory, code, {
            "format": _CACHE_FORMAT,
            "requested_start": requested_start.strftime("%Y-%m-%d"),
            "requested_end": requested_end.strftime("%Y-%m-%d"),
            "as_of": as_of.strftime("%Y-%m-%d"),
            "fetched_at": datetime.now().isoformat(timespec="seconds"),
            "rows": int(len(frame)),
            "source": getattr(self.upstream, "last_transport", None)
                      or getattr(self.upstream, "name", "?"),
        })

    # ------------------------------------------------------------ 批量与转发

    def get_panel(self, codes: Sequence[str], start=None, end=None,
                  freq: str = "d", fqt: int = 1) -> dict[str, pd.DataFrame]:
        """先逐只查缓存，再把未命中的标的一次交给上游批量取数。

        qstock 的 `get_data` 支持一次请求多个代码；保留逐标的缓存后，重复运行
        仍然只会请求真正缺失的代码。无数据标的返回标准空表，不写入缓存。
        """
        codes = list(dict.fromkeys(str(code) for code in codes))
        if not codes:
            return {}
        if not self.enabled or start is None or end is None:
            return self.upstream.get_panel(
                codes, start=start, end=end, freq=freq, fqt=fqt,
            )

        lo, hi = normalize_date(start), normalize_date(end)
        directory = self._dir(freq, fqt)
        panel: dict[str, pd.DataFrame] = {}
        missing: list[str] = []
        for code in codes:
            cached = self._read_cached(directory, code, lo, hi)
            if cached is None:
                missing.append(code)
            else:
                panel[code] = cached
                self.hits += 1

        if not missing:
            return panel

        self.misses += len(missing)
        fetched = self.upstream.get_panel(
            missing, start=start, end=end, freq=freq, fqt=fqt,
        )
        for code in missing:
            frame = fetched.get(code)
            if frame is None or frame.empty:
                panel[code] = empty_bars()
                continue

            bars = standardize_bars(frame, code).loc[lo:hi]
            if bars.empty:
                panel[code] = empty_bars()
                continue
            self._store(
                directory, code, bars,
                requested_start=lo, requested_end=hi,
            )
            panel[code] = bars
        return panel

    # `sessions()` 也**不要**覆写：基类实现通过 `self.get_panel` 取数，而 `self`
    # 就是这里——缓存命中的标的不会再次访问上游，未命中的标的仍可批量取数。

    def list_symbols(self, market: str = "沪深A") -> pd.DataFrame:
        if hasattr(self.upstream, "list_symbols"):
            return self.upstream.list_symbols(market)
        raise NotImplementedError(f"{type(self).__name__} 暂不支持 list_symbols")

    def index_members(self, index: str = "hs300") -> pd.DataFrame:
        if hasattr(self.upstream, "index_members"):
            return self.upstream.index_members(index)
        raise NotImplementedError(f"{type(self).__name__} 暂不支持 index_members")

    # ------------------------------------------------------------ 展示与维护

    def entries(self) -> list[dict[str, Any]]:
        """缓存里实际有什么：每只标的一行（读不出来就跳过）。"""
        rows: list[dict[str, Any]] = []
        if not self.root.is_dir():
            return rows
        for directory in sorted(p for p in self.root.iterdir() if p.is_dir()):
            for code, meta in sorted(self._meta(directory).items()):
                if not isinstance(meta, dict):
                    continue
                rows.append({"code": code, "dir": directory.name, **meta})
        return rows

    def describe(self) -> str:
        """一行摘要，给 UI 显示，也是"这次到底用的缓存还是新取的"的证据。"""
        rows = self.entries()
        if not rows:
            return "缓存为空"
        total = sum(f.stat().st_size for f in self.root.rglob("*.csv") if f.is_file())
        text = f"缓存 {len(rows)} 只 / {total / 1024 / 1024:.1f} MB"
        as_of = max((r.get("as_of", "") for r in rows), default="")
        return f"{text} / 截止 {as_of}" if as_of else text

    def clear(self) -> None:
        """清空整个缓存目录。UI 的「清空行情缓存」按钮走这里。"""
        self._readers.clear()
        self.hits = self.misses = 0
        shutil.rmtree(self.root, ignore_errors=True)

    def __repr__(self) -> str:
        return f"DiskBarCache({self.upstream!r}, root={str(self.root)!r}, enabled={self.enabled})"
