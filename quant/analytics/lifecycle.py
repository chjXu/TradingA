"""仅用已封存的前向区间跟踪三组策略。阶段变化按当时已知的数据逐期计算。"""
from __future__ import annotations

from hashlib import sha256
import json
import math

from .. import forward
from ..data.calendar import TradingCalendar
from ..exceptions import DataError

VERSION = 1
WINDOW, PERSIST = 20, 5
UNDERPERFORM, LOSS, DRAWDOWN, SEVERE = .02, .02, .05, .10
BUILD, NORMAL, WATCH, REVISIT = "积累样本", "继续跟踪", "重点观察", "重新研究"
EPS = 1e-12


def checkpoints(records):
    """依次生成截至每次封存的凭证指纹，可在账本续期后校对早期人工复核。"""
    digest = sha256()
    for row in records:
        digest.update(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False).encode())
        yield row["date"], digest.hexdigest()


def fingerprint(records):
    *_, last = checkpoints(records)
    return last[1]


def _classify(account, clean, one_day, drawdown, lags, missed):
    urgent, watch = [], []
    if account["guard"] == 0:
        urgent.append("已触发回撤熔断")
    if drawdown <= -SEVERE + EPS:
        urgent.append(f"回撤 {drawdown:.2%}")
    elif drawdown <= -DRAWDOWN + EPS:
        watch.append(f"回撤 {drawdown:.2%}")
    if one_day is not None and one_day <= -LOSS + EPS:
        watch.append(f"当日收益 {one_day:+.2%}")
    for item in lags:
        n = item["streak"]
        if n:
            dest = urgent if n >= PERSIST else watch
            dest.append(f"近 {WINDOW} 日落后{item['control']} {-100*item['gap']:.2f} 个百分点，连续 {n} 期")
    if missed:
        watch.append(f"本期漏封 {missed} 日，比较窗口重新计数")
    if urgent or watch:
        return REVISIT if urgent else WATCH, "。".join(urgent + watch)
    if clean < WINDOW:
        return BUILD, f"还需 {WINDOW-clean} 个连续封存区间才能评估近期表现"
    return NORMAL, "当前未触发风险或相对落后条件" if lags else "基准组仅检查自身亏损与回撤"


def assess(records):
    """一个区间需要前后两次封存。漏封日有估值，但不得增加连续样本或延续落后计数。"""
    if not records:
        raise DataError("没有可评估的封存记录。")
    paths = {name: [] for name in forward.GROUPS}
    changes, streaks, latest = [], {}, {}
    clean = missed = 0
    calendar = TradingCalendar()
    previous = None
    for row in records:
        day = row["date"]
        if row["parent"] != previous or (previous and day <= previous):
            raise DataError("前向封存顺序不一致。")
        dates = calendar.sessions(previous or day, day).strftime("%Y-%m-%d").tolist()
        if previous:
            dates = dates[1:]
        if not dates or dates[-1] != day or row["missed"] != len(dates)-1:
            raise DataError(f"{day} 交易日或漏封计数不一致。")
        missed += row["missed"]
        clean = clean + 1 if previous and not row["missed"] else 0
        for i, name in enumerate(forward.GROUPS):
            a = row["accounts"][name]
            series = a["daily"]
            if ([d["date"] for d in series] != dates or
                    any(d["decision"] != (d["date"] == day) or not math.isfinite(d["equity"])
                        or d["equity"] <= 0 or not math.isfinite(d["drawdown"]) for d in series)):
                raise DataError(f"{day} {name} 估值序列无效。")
            path = paths[name]
            path.extend(series)
            end = path[-1]
            value = end["equity"]
            change = value/path[-2]["equity"]-1 if len(path) > 1 else None
            recent = value/path[-WINDOW-1]["equity"]-1 if clean >= WINDOW else None
            lags = []
            for control in forward.GROUPS[:i]:
                gap = recent-latest[control]["recent"] if recent is not None else None
                pair = name, control
                behind = gap is not None and gap <= -UNDERPERFORM + EPS
                streaks[pair] = streaks.get(pair, 0) + 1 if behind else 0
                lags.append(dict(control=control, gap=gap, streak=streaks[pair]))
            phase, reason = _classify(a, clean, change, end["drawdown"], lags, row["missed"])
            prior = latest.get(name, {})
            if prior.get("phase") != phase:
                changes.append(dict(date=day, name=name, before=prior.get("phase"), phase=phase, reason=reason))
                since = day
            else:
                since = prior["since"]
            latest[name] = dict(phase=phase, since=since, reason=reason, recent=recent,
                                drawdown=end["drawdown"], lags=lags)
        previous = day
    for name, path in paths.items():
        latest[name].update(worst=min(d["drawdown"] for d in path), cost=sum(d["cost"] for d in path))
    return dict(version=VERSION, chain=fingerprint(records), origin=fingerprint(records[:1]),
                clean=clean, missed=missed, groups=latest, changes=changes,
                same_parameters=records[-1]["accounts"][forward.DEFENCE]["parameter"] ==
                                records[-1]["accounts"][forward.GROUPS[-1]]["parameter"])
