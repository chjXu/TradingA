"""显式下载五只 ETF 的历史单位净值和不复权收盘价。回测本身不下载。"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from .cache import DEFAULT_CACHE_ROOT
from .premium import premium_features

ROOT = DEFAULT_CACHE_ROOT.parent / "premium"
START, END = "2023-01-01", "2026-12-15"


def _fetch(url: str) -> str:
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=12) as page:
                return page.read().decode("utf-8-sig")
        except OSError:
            if attempt == 2:
                raise


def parse_nav(text: str, code: str) -> pd.Series:
    # 只解析两个数据字段，不执行远程脚本。时间戳为北京时间零点。
    identity = re.search(r'\bfS_code\s*=\s*["\x27](\d+)["\x27]', text)
    trend = re.search(r"\bData_netWorthTrend\s*=\s*(\[.*?\])\s*;", text, re.S)
    if not identity or identity[1] != code or not trend:
        raise ValueError(f"{code} 天天基金代码或净值序列缺失。")
    rows = pd.DataFrame(json.loads(trend[1]))
    dates = pd.to_datetime(rows.x, unit="ms", utc=True).dt.tz_convert("Asia/Shanghai")
    return pd.Series(rows.y.to_numpy(dtype=float), index=dates.dt.tz_localize(None).dt.normalize(),
                     name="nav").sort_index()


def fetch_nav(code: str) -> pd.Series:
    return parse_nav(_fetch(f"https://fund.eastmoney.com/pingzhongdata/{code}.js"), code)


def fetch_history(code: str) -> pd.DataFrame:
    nav = fetch_nav(code)
    rows = []
    for year in range(int(START[:4]), int(END[:4]) + 1):
        start = max(START, f"{year}-01-01")
        end = min(END, f"{year}-12-31")
        if nav.index[0] > pd.Timestamp(end):
            continue
        url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
        data = json.loads(_fetch(f"{url}?param=sz{code},day,{start},{end},420,"))
        for date, _, close, _, _, volume, *_ in data["data"][f"sz{code}"]["day"]:
            if start <= date <= end and float(volume) > 0:
                rows.append((pd.Timestamp(date), float(close)))
    prices = pd.DataFrame(rows, columns=["date", "raw_close"]).set_index("date")
    if not nav.index.is_unique or not prices.index.is_unique:
        raise ValueError(f"{code} 重复日期。")
    # 不以复权价、累计净值或填充后的价格代替缺失的配对。
    return prices.join(nav, how="inner").sort_index()


def download(code: str, root: Path = ROOT) -> None:
    history = fetch_history(code)
    if len(history) < 300 or (pd.Timestamp(END) - history.index[-1]).days > 8:
        raise ValueError(f"{code} 历史覆盖不足，共 {len(history)} 行。")
    premium_features(history)  # 写入之前验证配对价格，防止异常源数据覆盖有效缓存。
    root.mkdir(parents=True, exist_ok=True)
    temp = root / f"{code}.csv.tmp"
    history.to_csv(temp, index_label="date")
    temp.replace(root / f"{code}.csv")
    print(code, len(history), history.index[0].date(), history.index[-1].date(), flush=True)


if __name__ == "__main__":
    from ..ui.presets import ASSET_DEFAULT_CODES

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, ASSET_DEFAULT_CODES["ETF"]))
