"""三组共用的日线封存输入。显式更新时联网，回放完全使用封存副本。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd

from ..analytics.environment import observe
from ..exceptions import DataError
from ..closing import can_freeze
from ..optimization import Sample
from ..research import RawDaily
from . import closing, treasury
from .calendar import TradingCalendar
from .optimization import extend_history
from .premium_cache import _fetch
from .snapshot import DailySnapshot, Sample as DailySample
from .sources.web_source import HttpQuoteSource

DIVIDEND_URL = "https://fundf10.eastmoney.com/fhsp_511260.html"


def check_events(html: str, start, end):
    """网页只核对除息日和金额。场内发放日另取已核实的公告表。"""
    match = re.search(r"权益登记日.*?除息日.*?每10份分红.*?<tbody>(.*?)</tbody>", html, re.S)
    if "511260" not in html or not match:
        raise DataError("无法辨认国债分红记录。")
    observed = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", match[1], re.S):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
        amount = re.fullmatch(r"每10份派现金([\d.]+)元", cells[3]) if len(cells) == 5 else None
        if not amount or not re.fullmatch(r"\d{4}-\d\d-\d\d", cells[2]) or cells[2] in observed:
            raise DataError("国债分红页面格式异常，暂停更新。")
        observed[cells[2]] = float(amount[1]) / 10
    known = {day: cash for day, _, cash in treasury.DISTRIBUTIONS}
    dates = {d for d in set(known) | set(observed) if start <= pd.Timestamp(d) <= end}
    if not dates or not any(d in known for d in dates):
        raise DataError("国债分红没有可核对的重叠观测。")
    for d in sorted(dates):
        if d not in observed or d not in known or not math.isclose(observed[d], known[d]):
            raise DataError(f"{d} 国债分红未核实，请依据场内公告核对除息、金额和发放日。")
    return sorted(dates)


def pack(snapshot, bond, events):
    meta = dict(day=str(snapshot.day.date()), key=snapshot.key, fetched=snapshot.fetched,
                codes=list(snapshot.panel), sources=snapshot.sources, events=events,
                distributions=treasury.DISTRIBUTIONS)
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        z.writestr("info.json", json.dumps(meta, ensure_ascii=False))
        for code, frame in {**snapshot.panel, treasury.CODE: bond}.items():
            z.writestr(f"{code}.csv", frame.to_csv(index_label="date"))
    return buf.getvalue()


def unpack(content: bytes, codes):
    """同时返回可复算的样本、市场状态和来源，三者来自同一份快照。"""
    with ZipFile(BytesIO(content)) as z:
        meta = json.loads(z.read("info.json"))
        if meta["codes"] != list(codes):
            raise DataError("前向快照标的发生变化。")
        frames = {c: pd.read_csv(z.open(f"{c}.csv"), index_col="date", parse_dates=["date"],
                                 float_precision="round_trip") for c in (*codes, treasury.CODE)}
    day = pd.Timestamp(meta["day"])
    if not meta["key"].startswith(f"{day:%Y-%m-%d}_") or not can_freeze(day, meta["fetched"]):
        raise DataError("前向快照采集时间不在当日封存时段内。")
    panel = {c: frames[c] for c in codes}
    if any(f.index[-1] != day for f in frames.values()):
        raise DataError("六只 ETF 截止日不一致。")
    snapshot = closing.ClosingSnapshot(day, meta["key"], panel, meta["sources"], meta["fetched"])
    env = observe(snapshot)
    source = RawDaily(frames)
    sessions = TradingCalendar().sessions(min(f.index[0] for f in panel.values()), day)
    treasury.validate_treasury(DailySample(DailySnapshot(source, frames), sessions, ()))
    bond = frames[treasury.CODE]
    expected = {d: (pay, cash) for d, pay, cash in meta["distributions"]
                if sessions[0] <= pd.Timestamp(d) <= day}
    actual = {str(d.date()): (r.dividend_pay_date, r.cash_dividend)
              for d, r in bond.loc[bond.cash_dividend > 0].iterrows()}
    if not expected or sorted(expected) != meta["events"] or actual != expected:
        raise DataError("快照中的场内派息、除息核对记录和国债日线不一致。")
    sample = Sample(snapshot.key, tuple(codes), env.daily.index, source, True, (env.note,))
    return sample, env, meta


def read(content: bytes, codes) -> Sample:
    return unpack(content, codes)[0]


def _bond(day):
    raw = HttpQuoteSource(timeout=15).get_bars(
        treasury.CODE, day-pd.Timedelta(days=550), day, fqt=0)
    events = check_events(_fetch(DIVIDEND_URL), raw.index[0], day)
    return treasury.attach_distributions(raw), events


def refresh(root: Path, codes):
    # 使用临时目录隔离五只基金的同步副本，六只标的及分红都通过才发布。
    day = closing.closing_session()
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(_bond, day)
        snapshot = closing.refresh(Path(tmp) / "bars", codes)
        bond, events = task.result()
    snapshot, _ = extend_history(snapshot, root)
    content = pack(snapshot, bond, events)
    read(content, codes)
    path = root.parent / "forward" / f"{snapshot.key}.zip"
    closing._publish(path, content)
    return path


def latest(root):
    return max((root.parent / "forward").glob("????-??-??_*.zip"), default=None)
