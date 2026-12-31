"""独立的跨市场收盘快照。网络入口只有 refresh，查看和复算只读取本地文件。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from ..exceptions import DataError
from . import closing
from .vix import CBOE_URL, load_vix


@dataclass(frozen=True)
class Indicator:
    name: str
    unit: str
    ticker: str = ""


MARKETS = {
    "us2": Indicator("美债 2 年", "%"), "us10": Indicator("美债 10 年", "%"),
    "dxy": Indicator("美元指数", "点", "DX-Y.NYB"), "cny": Indicator("美元兑人民币", "元", "CNY=X"),
    "gold": Indicator("黄金期货", "美元/盎司", "GC=F"), "oil": Indicator("WTI 原油期货", "美元/桶", "CL=F"),
    "sp": Indicator("标普 500", "点", "^GSPC"), "nas": Indicator("纳斯达克综合", "点", "^IXIC"),
    "hsi": Indicator("恒生指数", "点", "^HSI"), "n225": Indicator("日经 225", "点", "^N225"),
    "euro": Indicator("欧洲斯托克 50", "点", "^STOXX50E"), "vix": Indicator("VIX", "点"),
}
CONTEXT = {"effr": "有效联邦基金利率", "cpi": "美国 CPI 同比（未季调）", "jobs": "美国失业率（季调）"}
NAMES = {**{k: v.name for k, v in MARKETS.items()}, **CONTEXT}
BLS = {"cpi": "CUUR0000SA0", "jobs": "LNS14000000"}
TREASURY = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
EFFR = "https://markets.newyorkfed.org/api/rates/unsecured/effr/last/500.json"
BLS_URL = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
CHART = "https://query1.finance.yahoo.com/v8/finance/chart/"


@dataclass
class Snapshot:
    day: pd.Timestamp
    fetched: str
    series: dict[str, pd.Series]
    updated: dict[str, str]
    errors: dict[str, str]


def _get(url):
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=15) as page:
        raw = page.read(8_000_001)
    if len(raw) > 8_000_000:
        raise DataError("单个数据文件过大。")
    return raw.decode("utf-8-sig")


def _clean(key, data, day):
    s = data.astype(float).sort_index()
    if key == "effr":
        # 美联储隔日发布，仅作背景。预留发布和时区差。
        s = s.loc[s.index < day-pd.Timedelta(days=1)]
    else:
        s = s.loc[s.index < day]
    if (s.empty or s.index.hasnans or not s.index.is_unique or not s.index.equals(s.index.normalize())
            or not np.isfinite(s).all() or (key in MARKETS and key not in ("us2", "us10") and s.min() <= 0)):
        raise DataError(f"{NAMES[key]} 缺失、日期重复或数值无效。")
    if key in MARKETS and len(s) < 21:
        raise DataError(f"{NAMES[key]} 不足 21 个收盘观测。")
    return s.rename(key)


def _chart(ticker):
    raw = _get(CHART + quote(ticker, safe="") + "?interval=1d&range=5y")
    result = json.loads(raw)["chart"]["result"][0]
    meta = result["meta"]
    if meta["symbol"] != ticker:
        raise DataError("行情代码不匹配。")
    stamps = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    dates = stamps.tz_convert(meta["exchangeTimezoneName"]).tz_localize(None).normalize()
    data = pd.Series(result["indicators"]["quote"][0]["close"], index=dates, dtype=float)
    # 连续合约可能把下一交易日的盘中报价附在前一晚，保留原日线。
    if len(data) > 1 and dates[-1] == dates[-2]:
        data = data.iloc[:-1]
    return data.dropna()


def _curve(day):
    series = []
    for year in range(day.year-2, day.year+1):
        if year == day.year and day.dayofyear <= 2:
            continue
        url = (TREASURY+f"daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
               f"&field_tdr_date_value={year}&page&_format=csv")
        frame = pd.read_csv(StringIO(_get(url)), usecols=["Date", "2 Yr", "10 Yr"])
        frame.index = pd.to_datetime(frame.pop("Date"), format="%m/%d/%Y")
        if not (frame.index.year == year).all():
            raise DataError("美债文件年份不符。")
        series.append(frame)
    merged = pd.concat(series).dropna()
    return {"us2": merged["2 Yr"], "us10": merged["10 Yr"]}


def _bls(key):
    response = json.loads(_get(BLS_URL+BLS[key]))
    if response["status"] != "REQUEST_SUCCEEDED":
        raise DataError("BLS 未返回有效数据。")
    series = response["Results"]["series"][0]
    if series["seriesID"] != BLS[key]:
        raise DataError("BLS 序列代码不一致。")
    rows = [(pd.Timestamp(int(r["year"]), int(r["period"][1:]), 1), float(r["value"]))
            for r in series["data"] if r["period"] != "M13" and r["value"] not in ("-", "")]
    s = pd.Series([v for d, v in rows], index=[d for d, v in rows]).sort_index()
    if key == "cpi":
        year_ago = s.reindex(s.index - pd.DateOffset(years=1))
        s = ((s/year_ago.to_numpy()-1)*100).dropna()
    return s


def _download(key, day):
    if key == "us2":
        return _curve(day)
    if key == "vix":
        frame = pd.read_csv(StringIO(_get(CBOE_URL)), usecols=["DATE", "CLOSE"])
        vals = pd.Series(frame.CLOSE.to_numpy(), index=pd.to_datetime(frame.DATE, format="%m/%d/%Y"))
    elif key == "effr":
        rows = [r for r in json.loads(_get(EFFR))["refRates"] if r["type"] == "EFFR"]
        vals = pd.Series([r["percentRate"] for r in rows], index=pd.to_datetime([r["effectiveDate"] for r in rows]))
    elif key in BLS:
        vals = _bls(key)
    else:
        vals = _chart(MARKETS[key].ticker)
    return {key: vals}


def pack(snap):
    meta = dict(version=1, day=str(snap.day.date()), fetched=snap.fetched,
                updated=snap.updated, errors=snap.errors, files={})
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        for key, values in snap.series.items():
            content = values.rename("value").to_csv(index_label="date").encode()
            z.writestr(key+".csv", content)
            meta["files"][key] = sha256(content).hexdigest()
        z.writestr("meta.json", json.dumps(meta, ensure_ascii=False))
    return buf.getvalue()


def unpack(content):
    with ZipFile(BytesIO(content)) as z:
        meta = json.loads(z.read("meta.json"))
        day = pd.Timestamp(meta["day"])
        if (meta["version"] != 1 or not meta["files"] or not set(meta["files"]) <= NAMES.keys()
                or not set(meta["errors"]) <= NAMES.keys() or set(meta["files"]) != set(meta["updated"])
                or closing.closing_session(meta["fetched"]) != day):
            raise DataError("宏观快照版本、时点或指标清单异常。")
        series = {}
        for key, expected in meta["files"].items():
            raw = z.read(key+".csv")
            if sha256(raw).hexdigest() != expected:
                raise DataError(f"{NAMES[key]} 快照内容与清单不符。")
            frame = pd.read_csv(BytesIO(raw), index_col="date", parse_dates=["date"], float_precision="round_trip")
            series[key] = _clean(key, frame.value, day)
            if len(series[key]) != len(frame):
                raise DataError(f"{NAMES[key]} 快照包含晚于观察时点的数据。")
    return Snapshot(day, meta["fetched"], series, meta["updated"], meta["errors"])


def available(root: Path):
    return sorted((root.parent/"macro").glob("????-??-??_*.zip"), reverse=True)


def latest(root: Path, day=None):
    prefix = str(pd.Timestamp(day).date()) if day is not None else "????-??-??"
    return max((root.parent/"macro").glob(prefix+"_*.zip"), default=None)


def refresh(root: Path, *, now=None):
    stamp = pd.Timestamp.now("Asia/Shanghai") if now is None else pd.Timestamp(now)
    stamp = stamp.tz_localize("Asia/Shanghai") if stamp.tzinfo is None else stamp.tz_convert("Asia/Shanghai")
    day = closing.closing_session(stamp)
    fetched = stamp.isoformat(timespec="seconds")
    path = latest(root)
    old = None
    if path:
        try:
            old = unpack(path.read_bytes())
        except (OSError, ValueError, KeyError, TypeError, AttributeError, BadZipFile, DataError):
            pass
    series, updated, errors = {}, {}, {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        work = {k: pool.submit(_download, k, day) for k in NAMES if k != "us10"}
        for key, job in work.items():
            group = ("us2", "us10") if key == "us2" else (key,)
            try:
                raw = job.result()
                valid = {k: _clean(k, raw[k], day) for k in group}
                if old and any(k in old.series and valid[k].index[-1] < old.series[k].index[-1] for k in group):
                    raise DataError("新数据的末日早于原缓存。")
                series.update(valid)
                updated.update(dict.fromkeys(group, fetched))
            except Exception as exc:
                # 单一外部源出错只影响对应指标。保留原采集时间，禁止把旧值标为新数据。
                for k in group:
                    errors[k] = f"{type(exc).__name__} · {exc}"[:180]
                    if old and old.day <= day and k in old.series:
                        series[k], updated[k] = old.series[k], old.updated[k]
    vix_file = root.parent/"VIX_History.csv"
    if "vix" not in series and vix_file.is_file():
        try:
            series["vix"] = _clean("vix", load_vix(vix_file), day)
            updated["vix"] = pd.Timestamp(vix_file.stat().st_mtime, unit="s", tz="Asia/Shanghai").isoformat()
        except (OSError, DataError):
            pass
    if not any(k in MARKETS and k not in errors for k in series):
        raise DataError("全部市场来源更新失败，保留原快照。"+next(iter(errors.values()), ""))
    content = pack(Snapshot(day, fetched, series, updated, errors))
    unpack(content)
    dest = root.parent/"macro"/f"{day:%Y-%m-%d}_{stamp:%Y%m%d%H%M%S%f}.zip"
    closing._publish(dest, content)
    return dest
