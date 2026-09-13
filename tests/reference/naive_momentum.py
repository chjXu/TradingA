"""动量选股的"显然正确"参照实现。

**二十行，一个 for 循环，没有一处 pandas 技巧。** 这不是风格选择，是功能要求：
它的结论必须能靠肉眼验证。任何用 `rolling`、`shift`、`argmax`、广播写出来的
参照实现，虽然更短，但"它算得对不对"又变成了一个需要审查的问题——
那就等于用第二个未知去校验第一个未知。

它**不**碰成本、整手、T+1、涨跌停、资金约束，也**不**碰调仓日历。
那些各有专门的测试。这里只回答一个问题：

    给定截至当天的收盘价，动量最强且为正的是哪一只？

旧实现在这个问题上答错了（选了迭代顺序里最后一只，而不是最强的一只），
所以这个参照实现的首要任务就是把"哪一只是对的"钉死。
"""

from __future__ import annotations

from typing import Mapping

import pandas as pd


def naive_targets(closes: pd.DataFrame, days: int) -> dict[pd.Timestamp, str | None]:
    """逐日算出手动实现会持有的标的；没有正动量则为 `None`（空仓）。

    `closes` 是宽表（索引为日期，列为标的）。当天只允许看**截至当天**的行——
    参照实现也必须守前视纪律，否则它自己就成了偏差的来源。

    >>> import pandas as pd
    >>> frame = pd.DataFrame(
    ...     {"A": [10.0, 11.0, 12.0], "B": [10.0, 10.5, 11.0]},
    ...     index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
    ... )
    >>> naive_targets(frame, days=2) == {
    ...     pd.Timestamp("2024-01-02"): None,
    ...     pd.Timestamp("2024-01-03"): "A",
    ...     pd.Timestamp("2024-01-04"): "A",
    ... }
    True
    """
    if days < 2:
        raise ValueError(f"days 至少要 2（收到 {days}）")

    targets: dict[pd.Timestamp, str | None] = {}
    for position, date in enumerate(closes.index):
        best_code: str | None = None
        best_score = 0.0                       # 必须**严格大于 0** 才会入选

        for code in closes.columns:
            series = closes[code].iloc[: position + 1]      # 只看当天及之前
            if len(series) < days:
                continue                                    # 历史不够，跳过
            past = series.iloc[-days]
            now = series.iloc[-1]
            if pd.isna(past) or pd.isna(now) or past <= 0:
                continue
            score = now / past - 1.0
            if score > best_score:
                best_code, best_score = code, score

        targets[date] = best_code

    return targets


def naive_holdings(
    closes: pd.DataFrame, days: int, *, lag: int = 1
) -> dict[pd.Timestamp, str | None]:
    """把目标平移 `lag` 天，得到"当天实际持仓"。

    `lag=1` 对应引擎的 `fill='next_open'`：T 日收盘决策，T+1 开盘成交，
    所以 T+1 那天的持仓才是 T 日选出来的标的。这个平移**不是**为了迁就实现，
    它正是"信号不会被当天执行"的含义——如果引擎在 T 日就持有了 T 日选出的
    标的，这份参照会立刻发现。
    """
    targets = naive_targets(closes, days)
    dates = list(targets)
    out: dict[pd.Timestamp, str | None] = {}
    for position, date in enumerate(dates):
        source = position - lag
        out[date] = targets[dates[source]] if source >= 0 else None
    return out


def naive_scores(closes: pd.DataFrame, days: int) -> Mapping[str, float]:
    """最后一天的动量分数，供逐点核对使用。"""
    scores: dict[str, float] = {}
    for code in closes.columns:
        series = closes[code]
        if len(series) < days:
            continue
        past = series.iloc[-days]
        if pd.isna(past) or past <= 0:
            continue
        scores[code] = float(series.iloc[-1]) / float(past) - 1.0
    return scores
