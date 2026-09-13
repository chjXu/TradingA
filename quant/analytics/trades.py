"""成交明细 → 平仓配对 → 交易层面的统计。

`metrics.py` 算的是**净值层面**的指标，回答"这条曲线好不好"。
这里算的是**交易层面**的指标，回答"钱是怎么赚到的"——两者经常给出
相反的印象：一个高胜率策略可能因为少数几笔巨亏而净值难看，
一个低胜率策略可能靠三笔大赚撑起全部收益。只看净值看不到这层。

## 配对口径（写下来，否则和别处的数字永远对不上）

采用 **FIFO（先进先出）**：卖出时按买入的时间顺序逐笔冲销。
同一只标的可以同时持有多个"批次"，一笔卖出可能部分冲销多个批次，
因此**一笔成交可能产生多个 `RoundTrip`**，这不奇怪。

## 成本怎么算进单笔盈亏

**滑点不重复扣。** `Fill.price` 已经含滑点（买入抬高、卖出压低），
`Fill.cost.slippage` 只是把"价格里有多少是滑点"单独记了一份，用于
解释成本拖累。如果在配对时再减一次滑点，每笔交易的成本会被算两遍。

只有**显性费用**（佣金、印花税、过户费）按股数摊到每一笔配对上。

## 未平仓的持仓不算进胜率

区间结束时还拿着的仓位没有"盈亏"可言——它只有浮盈。把浮盈算进胜率
会让"买入持有"这种策略的胜率虚高。这些批次单独由 `open_lots()` 返回，
报告里应当和已平仓的分开呈现。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import pandas as pd

__all__ = [
    "RoundTrip",
    "OpenLot",
    "round_trips",
    "open_lots",
    "win_rate",
    "profit_factor",
    "payoff_ratio",
    "expectancy",
    "trade_summary",
]

TRIP_COLUMNS = ["code", "entry_date", "exit_date", "shares", "entry_price",
                "exit_price", "gross_pnl", "costs", "pnl", "return_pct",
                "holding_days", "entry_reason", "exit_reason"]


@dataclass(frozen=True)
class RoundTrip:
    """一次买 + 一次卖组成的完整交易。"""

    code: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    shares: int
    entry_price: float
    exit_price: float
    #: 未扣成本的价差盈亏 = (卖价 − 买价) × 股数。
    gross_pnl: float
    #: 分摊到这一笔的显性费用（买卖两侧的佣金/印花税/过户费）。
    costs: float
    #: 净盈亏 = `gross_pnl − costs`。
    pnl: float
    #: 净收益率 = `pnl ÷ 买入成本`。
    return_pct: float
    #: 持有**自然日**数。要换成交易日需要日历，这里不猜。
    holding_days: int
    entry_reason: str = ""
    exit_reason: str = ""

    @property
    def is_win(self) -> bool:
        return self.pnl > 0

    def __repr__(self) -> str:
        return (f"RoundTrip({self.code} {self.entry_date:%Y-%m-%d}→"
                f"{self.exit_date:%Y-%m-%d} {self.shares}股 "
                f"净 {self.pnl:+,.2f} ({self.return_pct:+.2%}))")


@dataclass(frozen=True)
class OpenLot:
    """区间结束时仍未平仓的批次。"""

    code: str
    entry_date: pd.Timestamp
    shares: int
    entry_price: float
    entry_cost: float
    entry_reason: str = ""


# --------------------------------------------------------------------- 配对

def _as_frame(fills) -> pd.DataFrame:
    """接受 `BacktestResult.fills` 或 `Fill` 列表，统一成 DataFrame。"""
    if isinstance(fills, pd.DataFrame):
        if fills.empty:
            return fills
        frame = fills.copy()
    else:
        frame = pd.DataFrame([{
            "date": f.date, "code": f.code, "side": f.side.value,
            "shares": f.shares, "price": f.price, "reason": f.reason,
            "commission": f.cost.commission,
            "stamp_duty": f.cost.stamp_duty,
            "transfer_fee": f.cost.transfer_fee,
        } for f in fills])
    if frame.empty:
        return frame
    if "reason" not in frame.columns:
        frame["reason"] = ""
    return frame.sort_values("date", kind="stable").reset_index(drop=True)


def _explicit_cost(row) -> float:
    return float(row.get("commission", 0.0) or 0.0) \
        + float(row.get("stamp_duty", 0.0) or 0.0) \
        + float(row.get("transfer_fee", 0.0) or 0.0)


def _match(fills) -> tuple[list[RoundTrip], list[OpenLot]]:
    """FIFO 配对，返回 (已平仓交易, 未平仓批次)。"""
    frame = _as_frame(fills)
    trips: list[RoundTrip] = []
    books: dict[str, deque] = {}

    for row in frame.itertuples(index=False):
        code = row.code
        shares = int(row.shares)
        if shares <= 0:
            continue
        price = float(row.price)
        per_share_cost = _explicit_cost(row._asdict()) / shares
        book = books.setdefault(code, deque())

        if str(row.side).lower() in ("buy", "买入"):
            book.append({
                "date": row.date, "shares": shares, "price": price,
                "cost_ps": per_share_cost, "reason": getattr(row, "reason", "") or "",
            })
            continue

        remaining = shares
        while remaining > 0 and book:
            lot = book[0]
            matched = min(remaining, lot["shares"])
            buy_basis = matched * (lot["price"] + lot["cost_ps"])
            sell_net = matched * (price - per_share_cost)
            pnl = sell_net - buy_basis
            trips.append(RoundTrip(
                code=code,
                entry_date=lot["date"],
                exit_date=row.date,
                shares=matched,
                entry_price=lot["price"],
                exit_price=price,
                gross_pnl=(price - lot["price"]) * matched,
                costs=matched * (lot["cost_ps"] + per_share_cost),
                pnl=pnl,
                return_pct=pnl / buy_basis if buy_basis > 0 else float("nan"),
                holding_days=int((row.date - lot["date"]).days),
                entry_reason=lot["reason"],
                exit_reason=getattr(row, "reason", "") or "",
            ))
            lot["shares"] -= matched
            remaining -= matched
            if lot["shares"] <= 0:
                book.popleft()

    opens = [
        OpenLot(code=code, entry_date=lot["date"], shares=lot["shares"],
                entry_price=lot["price"],
                entry_cost=lot["shares"] * lot["cost_ps"],
                entry_reason=lot["reason"])
        for code, book in books.items() for lot in book if lot["shares"] > 0
    ]
    return trips, opens


def round_trips(fills) -> pd.DataFrame:
    """把所有成交按 FIFO 配成完整交易，返回明细表。

    >>> import pandas as pd
    >>> fills = pd.DataFrame([
    ...     {"date": pd.Timestamp("2024-01-02"), "code": "A", "side": "buy",
    ...      "shares": 100, "price": 10.0, "commission": 5.0,
    ...      "stamp_duty": 0.0, "transfer_fee": 0.0, "reason": "建仓"},
    ...     {"date": pd.Timestamp("2024-01-10"), "code": "A", "side": "sell",
    ...      "shares": 100, "price": 11.0, "commission": 5.0,
    ...      "stamp_duty": 0.55, "transfer_fee": 0.01, "reason": "换股"},
    ... ])
    >>> trips = round_trips(fills)
    >>> len(trips)
    1
    >>> round(float(trips.loc[0, "pnl"]), 2)          # 100×(11−10) − 10.56 成本
    89.44
    >>> round(float(trips.loc[0, "return_pct"]), 4)   # ÷ 买入成本 1005
    0.089
    """
    trips, _ = _match(fills)
    if not trips:
        return pd.DataFrame(columns=TRIP_COLUMNS)
    return pd.DataFrame([{
        "code": t.code, "entry_date": t.entry_date, "exit_date": t.exit_date,
        "shares": t.shares, "entry_price": t.entry_price, "exit_price": t.exit_price,
        "gross_pnl": t.gross_pnl, "costs": t.costs, "pnl": t.pnl,
        "return_pct": t.return_pct, "holding_days": t.holding_days,
        "entry_reason": t.entry_reason, "exit_reason": t.exit_reason,
    } for t in trips], columns=TRIP_COLUMNS)


def open_lots(fills) -> pd.DataFrame:
    """区间结束时仍未平仓的批次。"""
    _, opens = _match(fills)
    if not opens:
        return pd.DataFrame(columns=["code", "entry_date", "shares",
                                     "entry_price", "entry_cost", "entry_reason"])
    return pd.DataFrame([{
        "code": o.code, "entry_date": o.entry_date, "shares": o.shares,
        "entry_price": o.entry_price, "entry_cost": o.entry_cost,
        "entry_reason": o.entry_reason,
    } for o in opens])


# --------------------------------------------------------------------- 统计

def _pnl_column(trips) -> pd.Series:
    if isinstance(trips, pd.DataFrame):
        if trips.empty:
            return pd.Series(dtype=float)
        return trips["pnl"].astype(float)
    return pd.Series([t.pnl for t in trips], dtype=float)


def win_rate(trips) -> float:
    """平仓胜率 = 盈利笔数 ÷ 总笔数（分母只含**已平仓**交易）。"""
    pnl = _pnl_column(trips)
    if len(pnl) == 0:
        return float("nan")
    return float((pnl > 0).sum() / len(pnl))


def profit_factor(trips) -> float:
    """盈亏比（总盈利 ÷ 总亏损）。无亏损交易时为 `inf`。

    `inf` 是**真实且有用**的信号（一笔没亏过），不该被替换成一个大数字——
    那会让两个本质不同的策略在排序里混在一起。调用方应当显式处理它。
    """
    pnl = _pnl_column(trips)
    if len(pnl) == 0:
        return float("nan")
    gains = float(pnl[pnl > 0].sum())
    losses = float(-pnl[pnl < 0].sum())
    if losses <= 0:
        return float("inf") if gains > 0 else float("nan")
    return gains / losses


def payoff_ratio(trips) -> float:
    """平均盈利 ÷ 平均亏损（只看幅度，不看笔数）。"""
    pnl = _pnl_column(trips)
    if len(pnl) == 0:
        return float("nan")
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    if len(wins) == 0 or len(losses) == 0:
        return float("nan")
    return float(wins.mean() / abs(losses.mean()))


def expectancy(trips) -> float:
    """单笔期望盈亏 = 胜率×平均盈利 − 败率×平均亏损。

    等价于 `pnl.mean()`，但用胜率与盈亏比的组合表达出来——它能回答
    "胜率再降 5 个百分点还赚不赚钱"，而平均值做不到。
    """
    pnl = _pnl_column(trips)
    if len(pnl) == 0:
        return float("nan")
    return float(pnl.mean())


def trade_summary(fills) -> dict:
    """交易层面的完整摘要，直接进报告表格。"""
    trips = round_trips(fills)
    opens = open_lots(fills)
    pnl = _pnl_column(trips)

    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    holding = (trips["holding_days"] if not trips.empty
               else pd.Series(dtype=float))

    return {
        "n_trades": len(trips),
        "n_wins": int(len(wins)),
        "n_losses": int(len(losses)),
        "win_rate": win_rate(trips),
        "profit_factor": profit_factor(trips),
        "payoff_ratio": payoff_ratio(trips),
        "expectancy": expectancy(trips),
        "total_pnl": float(pnl.sum()) if len(pnl) else 0.0,
        "gross_profit": float(wins.sum()) if len(wins) else 0.0,
        "gross_loss": float(losses.sum()) if len(losses) else 0.0,
        "largest_win": float(wins.max()) if len(wins) else float("nan"),
        "largest_loss": float(losses.min()) if len(losses) else float("nan"),
        "avg_holding_days": float(holding.mean()) if len(holding) else float("nan"),
        "total_costs": float(trips["costs"].sum()) if not trips.empty else 0.0,
        # 未平仓单独报，避免和已平仓的胜率混在一起谈。
        "n_open_lots": int(len(opens)),
        "open_shares": int(opens["shares"].sum()) if not opens.empty else 0,
    }
