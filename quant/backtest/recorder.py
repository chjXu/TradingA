"""逐日记录与回测结果。

两件事在这里定下来：

1. **两条净值序列**。`equity` 只含交易日，是绩效计算的唯一合法输入——
   把非交易日 ffill 出来的点丢进夏普比率会稀释波动率，年化数字随之失真。
   `equity_natural` 是补满自然日的版本，只用于绘图和与基准对齐。
   旧代码只有后者，用它算指标，而且根本没算指标。

2. **成交与拒单逐条落地**。旧代码把每个分支的失败都 `continue` 掉了，
   所以"某个调仓规则两年没生效"这种事可以一直没人发现。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import pandas as pd

from ..utils import natural_days
from .manifest import RunManifest
from .order import Fill, Rejection

__all__ = ["BacktestResult", "Recorder"]

# 成交表与拒单表的列顺序，落盘成 CSV 时保持一致。
FILL_COLUMNS = ["date", "code", "side", "shares", "price", "ref_price",
                "gross", "commission", "stamp_duty", "transfer_fee",
                "slippage", "reason"]
REJECTION_COLUMNS = ["date", "code", "side", "shares", "reason"]


@dataclass(frozen=True)
class BacktestResult:
    """一次回测的全部产出。"""

    initial_cash: float
    strategy_name: str
    start: pd.Timestamp
    end: pd.Timestamp

    #: 交易日净值序列。**绩效计算只用它。**
    equity: pd.Series
    #: 补满自然日的净值序列（`ffill`）。仅供绘图与基准对齐。
    equity_natural: pd.Series
    cash: pd.Series
    market_value: pd.Series
    #: 每日换手（成交额 ÷ 当日净值），用于成本拖累的合理性检查。
    turnover: pd.Series
    #: 每日显性费用（佣金 + 印花税 + 过户费），有现金流出。
    fees: pd.Series
    #: 每日滑点成本，无现金流出但同样侵蚀收益。
    slippage: pd.Series
    #: 每日各标的权重（宽表，列为标的）。
    weights: pd.DataFrame

    fills: pd.DataFrame = field(default_factory=pd.DataFrame)
    rejections: pd.DataFrame = field(default_factory=pd.DataFrame)

    #: 基准净值（起点归一为 1），已对齐到 `equity_natural` 的日期网格。
    benchmark: pd.Series | None = None

    #: 绩效指标，P5 填充。
    metrics: dict = field(default_factory=dict)
    #: 回测期间的自检信息（交易日数、成本拖累、被拒订单数等）。
    diagnostics: dict = field(default_factory=dict)
    #: 配置、行情和代码的可复现凭证。
    manifest: RunManifest | None = None
    orders: pd.DataFrame = field(default_factory=pd.DataFrame)
    risk_events: pd.DataFrame = field(default_factory=pd.DataFrame)
    dividends: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def receivable(self) -> pd.Series:
        """除息日到发放日前一日的应收红利，含期末尚未发放的款项。"""
        balance = pd.Series(0., index=self.equity.index)
        for event in self.dividends.itertuples():
            balance.loc[(balance.index >= event.ex_date) & (balance.index < event.pay_date)] += event.amount
        return balance

    # ------------------------------------------------------------ 便捷访问

    def __len__(self) -> int:
        return len(self.equity)

    @property
    def nav(self) -> pd.Series:
        """归一化净值，起点为 1。"""
        return self.equity / self.initial_cash

    @property
    def returns(self) -> pd.Series:
        """日收益率（交易日序列）。"""
        return self.equity.pct_change().dropna()

    @property
    def final_equity(self) -> float:
        return float(self.equity.iloc[-1]) if len(self.equity) else self.initial_cash

    @property
    def total_return(self) -> float:
        return self.final_equity / self.initial_cash - 1.0

    @property
    def total_fees(self) -> float:
        """累计显性费用（有现金流出的那部分）。"""
        return float(self.fees.sum())

    @property
    def total_slippage(self) -> float:
        return float(self.slippage.sum())

    @property
    def total_costs(self) -> float:
        """累计总成本 = 显性费用 + 滑点。解释收益拖累时用这个。"""
        return self.total_fees + self.total_slippage

    @property
    def total_turnover(self) -> float:
        return float(self.turnover.sum())

    @property
    def n_fills(self) -> int:
        return len(self.fills)

    @property
    def n_rejections(self) -> int:
        return len(self.rejections)

    def rejected_codes(self) -> dict[str, int]:
        """按标的统计拒单次数——拒单集中在某一只时通常是标的识别出了问题。"""
        if self.rejections.empty:
            return {}
        return self.rejections["code"].value_counts().to_dict()

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy_name,
            "start": str(self.start.date()),
            "end": str(self.end.date()),
            "initial_cash": self.initial_cash,
            "final_equity": self.final_equity,
            "total_return": self.total_return,
            "total_fees": self.total_fees,
            "n_fills": self.n_fills,
            "n_rejections": self.n_rejections,
            **self.metrics,
            "run_id": self.manifest.run_id if self.manifest else None,
            "data_sha256": self.manifest.data_sha256 if self.manifest else None,
        }

    def __repr__(self) -> str:
        return (f"BacktestResult({self.strategy_name}, "
                f"{self.start:%Y-%m-%d}→{self.end:%Y-%m-%d}, "
                f"{len(self.equity)} 个交易日, "
                f"净值 {self.final_equity:,.0f} ({self.total_return:+.2%}))")


class Recorder:
    """逐日快照。由引擎驱动，每个交易日调用一次 `snapshot()`。"""

    def __init__(self, initial_cash: float) -> None:
        self.initial_cash = float(initial_cash)
        self._rows: list[dict] = []
        self._weights: list[dict] = []
        self._fills: list[Fill] = []
        self._rejections: list[Rejection] = []

    # ------------------------------------------------------------ 记录

    def record_fills(self, fills: Sequence[Fill], rejections: Sequence[Rejection] = ()) -> None:
        self._fills.extend(fills)
        self._rejections.extend(rejections)

    def snapshot(self, date: pd.Timestamp, portfolio, day_fills: Sequence[Fill] = ()) -> None:
        """记录当日收盘状态。"""
        equity = portfolio.equity
        gross = sum(f.gross for f in day_fills)
        # 显性费用有现金流出，滑点没有（它体现在成交价里）。
        # 两者都记：前者用于核对现金流，后者用于解释成本拖累。
        fees = sum(f.cost.explicit_total for f in day_fills)
        slippage = sum(f.cost.slippage for f in day_fills)

        self._rows.append({
            "date": date,
            "equity": equity,
            "cash": portfolio.cash,
            "market_value": portfolio.market_value,
            "turnover": gross / equity if equity > 0 else 0.0,
            "fees": fees,
            "slippage": slippage,
        })
        self._weights.append({
            "date": date,
            **{code: pos.market_value / equity if equity > 0 else 0.0
               for code, pos in portfolio.positions.items() if not pos.is_empty},
        })

    # ------------------------------------------------------------ 汇总

    def finish(self, *, strategy_name: str, start: pd.Timestamp,
               end: pd.Timestamp, diagnostics: Mapping | None = None,
               manifest: RunManifest | None = None) -> BacktestResult:
        """结算成 `BacktestResult`，并生成自然日对齐的净值序列。"""
        frame = pd.DataFrame(self._rows).set_index("date") if self._rows else _empty_frame()
        equity = frame["equity"] if len(frame) else pd.Series(dtype=float)

        return BacktestResult(
            initial_cash=self.initial_cash,
            strategy_name=strategy_name,
            start=start,
            end=end,
            equity=equity,
            equity_natural=_carry_forward(equity, start, end),
            cash=frame["cash"] if len(frame) else pd.Series(dtype=float),
            market_value=frame["market_value"] if len(frame) else pd.Series(dtype=float),
            turnover=frame["turnover"] if len(frame) else pd.Series(dtype=float),
            fees=frame["fees"] if len(frame) else pd.Series(dtype=float),
            slippage=frame["slippage"] if len(frame) else pd.Series(dtype=float),
            weights=_weights_frame(self._weights),
            fills=_fills_frame(self._fills),
            rejections=_rejections_frame(self._rejections),
            diagnostics=dict(diagnostics or {}),
            manifest=manifest,
        )


# ----------------------------------------------------------------- 内部

def _carry_forward(equity: pd.Series, start, end) -> pd.Series:
    """把交易日净值补到自然日网格上，非交易日沿用前一日。

    CLAUDE.md 明确要求保留这个行为：它保证策略曲线与基准曲线落在同一个
    日期网格上。数学上与旧代码"逐自然日推进"等价，但主循环因此不必空转。
    """
    if len(equity) == 0:
        return pd.Series(dtype=float, index=natural_days(start, end))
    grid = natural_days(start, end)
    out = equity.reindex(grid.union(equity.index)).ffill().reindex(grid)
    # 起点之前的缺口没有前值可填（`start` 早于第一个快照时才会出现），
    # 用**第一个已知净值**向前补。实际回测走不到这条分支——`start` 就是
    # 首个交易日——但漏掉它会让区间开头整段变成 NaN，而 NaN 在图上看起来
    # 像绘图问题，不像数据问题。
    return out.bfill().ffill()


def _weights_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("date").fillna(0.0).sort_index(axis=1)


def _fills_frame(fills: Sequence[Fill]) -> pd.DataFrame:
    if not fills:
        return pd.DataFrame(columns=FILL_COLUMNS)
    return pd.DataFrame([{
        "date": f.date,
        "code": f.code,
        "side": f.side.value,
        "shares": f.shares,
        "price": f.price,
        "ref_price": f.ref_price,
        "gross": f.gross,
        "commission": f.cost.commission,
        "stamp_duty": f.cost.stamp_duty,
        "transfer_fee": f.cost.transfer_fee,
        "slippage": f.cost.slippage,
        "reason": f.reason,
    } for f in fills], columns=FILL_COLUMNS)


def _rejections_frame(rejections: Sequence[Rejection]) -> pd.DataFrame:
    if not rejections:
        return pd.DataFrame(columns=REJECTION_COLUMNS)
    return pd.DataFrame([{
        "date": r.date,
        "code": r.code,
        "side": r.side.value if r.side else "",
        "shares": r.shares,
        "reason": r.reason,
    } for r in rejections], columns=REJECTION_COLUMNS)


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["equity", "cash", "market_value", "turnover", "fees"],
        index=pd.DatetimeIndex([]),
    )
