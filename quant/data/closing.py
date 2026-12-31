"""五只场内 ETF 的独立收盘快照。联网更新与离线读取严格分开。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from ..exceptions import DataError
from .base import REQUIRED_COLUMNS, validate_bars
from .calendar import TradingCalendar
from .premium import LAG, premium_features
from .premium_cache import _fetch, fetch_nav
from .sources.web_source import HttpQuoteSource
from .vix import CBOE_URL, align_vix, load_vix, validate_vix


def closing_session(now=None) -> pd.Timestamp:
    """北京时间 16:30 后才尝试使用当日日线，不改变历史回测的截止规则。"""
    stamp = pd.Timestamp.now("Asia/Shanghai") if now is None else pd.Timestamp(now)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("Asia/Shanghai").tz_localize(None)
    day = stamp.normalize()
    if stamp >= day + pd.Timedelta(hours=16, minutes=30):
        day += pd.Timedelta(days=1)
    return TradingCalendar().prev_session(day)


@dataclass(frozen=True)
class ClosingSnapshot:
    day: pd.Timestamp
    key: str
    panel: dict[str, pd.DataFrame]
    sources: dict[str, str]
    fetched: str


def _download(code, day):
    source = HttpQuoteSource(timeout=12)
    bars = source.get_bars(code, day - pd.Timedelta(days=550), day, fqt=0)
    nav = fetch_nav(code)
    if not nav.index.is_unique:
        raise DataError(f"{code} 净值日期重复。")
    return bars[list(REQUIRED_COLUMNS)].join(nav.rename("nav")), source.last_transport


def _read(bundle: ZipFile, key: str, codes) -> ClosingSnapshot:
    info = json.loads(bundle.read("info.json"))
    day = pd.Timestamp(info["date"])
    if not key.startswith(f"{day:%Y-%m-%d}_") or not TradingCalendar().is_session(day):
        raise DataError("收盘快照日期异常。")
    sessions = TradingCalendar().sessions(day - pd.Timedelta(days=180), day)[-81:]
    vix = pd.read_csv(BytesIO(bundle.read("vix.csv")), index_col="date", parse_dates=["date"])
    if (vix.empty or not vix.index.is_unique or not vix.index.is_monotonic_increasing
            or vix.index.hasnans or vix.index[-1] >= day):
        raise DataError("VIX 必须严格早于境内收盘日。")
    # 保留整段可供研究的美股历史。收盘跟踪仍只要求最近一条有效。
    features = align_vix(TradingCalendar().sessions(day - pd.Timedelta(days=550), day),
                         vix["vix_close"])
    validate_vix(features.tail(1), close_only=True)
    panel = {}
    for code in codes:
        frame = pd.read_csv(BytesIO(bundle.read(f"{code}.csv")), index_col="date",
                            parse_dates=["date"], float_precision="round_trip")
        try:
            validate_bars(frame)
        except ValueError as exc:
            raise DataError(f"{code} {exc}") from exc
        if frame.index[-1] != day:
            raise DataError(f"{code} 日线截至 {frame.index[-1]:%Y-%m-%d}，需要 {day:%Y-%m-%d}。")
        if not frame.index[-81:].equals(sessions) or (frame.volume.tail(81) <= 0).any():
            raise DataError(f"{code} 最近 81 个交易日缺少有效成交，暂停生成计划。")
        pairs = frame.loc[frame.volume > 0, ["close", "nav"]].dropna().rename(columns={"close": "raw_close"})
        premium = premium_features(pairs, sessions=frame.index)
        if not np.isfinite(premium.premium_rank.iloc[-1]):
            raise DataError(f"{code} 缺少 {sessions[-1-LAG]:%Y-%m-%d} 的净值或此前 252 对观测。")
        panel[code] = frame.join(premium).join(features)
    return ClosingSnapshot(day, key, panel, info["sources"], info["fetched"])


def available(root: Path) -> list[Path]:
    return sorted((root.parent / "closing").glob("????-??-??_*.zip"), reverse=True)


def load(path: Path, codes) -> ClosingSnapshot:
    with ZipFile(path) as archive:
        return _read(archive, path.stem, codes)


def _publish(path: Path, content: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(tmp.name)
    try:
        with tmp:
            tmp.write(content)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _mirror_raw(root, snapshot):
    # 手动模拟沿用原来的 CSV 接口。保留既有的更早历史，不把陈旧快照写回新行情。
    updates = {}
    for code, frame in snapshot.panel.items():
        path = root / "d_fqt0" / f"{code}.csv"
        raw = frame[list(REQUIRED_COLUMNS)]
        if path.is_file():
            old = pd.read_csv(path, index_col="date", parse_dates=["date"])
            validate_bars(old)
            if old.index[-1] > snapshot.day:
                continue
            raw = pd.concat([old.loc[~old.index.isin(raw.index)], raw]).sort_index()
        updates[path] = raw.to_csv(index_label="date").encode()
    for path, content in updates.items():
        _publish(path, content)


def refresh(root: Path, codes, *, now=None) -> ClosingSnapshot:
    """所有标的通过日线、净值和 VIX 检查后，才一次性发布完整快照。"""
    day = closing_session(now)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = {c: pool.submit(_download, c, day) for c in codes}
        vix_text = _fetch(CBOE_URL)
        frames, sources = {}, {}
        for code, task in tasks.items():
            try:
                frames[code], sources[code] = task.result()
            except (ValueError, OSError, KeyError, DataError, AttributeError, IndexError) as exc:
                raise DataError(f"{code} 更新失败。{exc}") from exc
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "vix.csv"
        path.write_text(vix_text, encoding="utf-8")
        vix = load_vix(path)
    stamp = pd.Timestamp.now("Asia/Shanghai")
    key = f"{day:%Y-%m-%d}_{stamp:%Y%m%d%H%M%S%f}"
    info = dict(date=str(day.date()), fetched=stamp.isoformat(timespec="seconds"), sources=sources)
    buf = BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("info.json", json.dumps(info, ensure_ascii=False))
        archive.writestr("vix.csv", vix.loc[vix.index < day].tail(400).to_csv(index_label="date"))
        for code, bars in frames.items():
            archive.writestr(f"{code}.csv", bars.to_csv(index_label="date"))
    with ZipFile(buf) as archive:
        snapshot = _read(archive, key, codes)
    _mirror_raw(root, snapshot)
    _publish(root.parent / "closing" / f"{key}.zip", buf.getvalue())
    return snapshot
