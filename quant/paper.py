"""本地模拟交易账户。

模拟盘复用回测中的组合、成本模型与 Broker 规则，行情采用最近已收盘
bar 的收盘价撮合。账户状态及订单流水保存在仓库 data/paper 下，不进入版本库。
这不是券商实盘接口，也不代表真实成交保证。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import pandas as pd

from .backtest.broker import Broker, TradingRules
from .backtest.order import Order, Side
from .data.instrument import Instrument
from .portfolio.cost import CostModel
from .portfolio.portfolio import Portfolio
from .portfolio.position import Position
from .utils import normalize_date

__all__ = ["DEFAULT_ACCOUNT_PATH", "PaperAccount"]

_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ACCOUNT_PATH = _ROOT / "data" / "paper" / "account.json"
_SCHEMA_VERSION = 1


class PaperAccount:
    """有本地 JSON 持久化的单用户模拟账户。"""

    def __init__(self, path: str | Path | None = None, *, initial_cash: float = 1_000_000):
        self.path = Path(path) if path is not None else DEFAULT_ACCOUNT_PATH
        self.initial_cash = float(initial_cash)
        self.portfolio = Portfolio(initial_cash=self.initial_cash)
        self.last_session: pd.Timestamp | None = None
        self.history: list[dict] = []
        self.initialized = False
        if self.path.is_file():
            self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if payload.get("version") != _SCHEMA_VERSION:
                raise ValueError("模拟账户文件版本不兼容，请备份后检查文件")
            self.initial_cash = float(payload["initial_cash"])
            self.portfolio = Portfolio(initial_cash=self.initial_cash)
            self.portfolio.cash = float(payload["cash"])
            self.portfolio.net_cash_flow = float(payload["net_cash_flow"])
            self.portfolio.realized_pnl = float(payload.get("realized_pnl", 0.0))
            self.portfolio.total_fees = float(payload.get("total_fees", 0.0))
            for code, item in payload.get("positions", {}).items():
                self.portfolio.positions[code] = Position(
                    code=code,
                    shares=int(item["shares"]),
                    cost_basis=float(item["cost_basis"]),
                    last_price=float(item["last_price"]),
                    frozen_shares=int(item.get("frozen_shares", 0)),
                )
            session = payload.get("last_session")
            self.last_session = normalize_date(session) if session else None
            self.history = list(payload.get("history", []))
            self.portfolio.check_invariant()
            self.initialized = True
        except (OSError, KeyError, TypeError, AttributeError,
                AssertionError, json.JSONDecodeError) as exc:
            raise ValueError(f"模拟账户文件无法读取：{exc}") from exc

    def initialize(self, initial_cash: float) -> None:
        """创建账户；仅可在第一次使用时调用。"""
        if self.initialized or self.path.exists():
            raise ValueError("模拟账户已经创建")
        amount = float(initial_cash)
        if not amount > 0:
            raise ValueError("初始资金必须大于 0")
        self.initial_cash = amount
        self.portfolio = Portfolio(initial_cash=amount)
        self.initialized = True
        self._save()

    def mark(self, session, prices: Mapping[str, float]) -> None:
        """更新持仓估值，并在进入新交易日时解冻上一交易日买入的股份。"""
        day = normalize_date(session)
        self._prepare_session(day)
        self.portfolio.mark(prices)

    def submit(self, code: str, side: Side, shares: int, *, date,
               bar: Mapping[str, float], prev_close: float | None = None):
        """按该日收盘价撮合一笔模拟订单，返回 Broker 的成交 / 拒单报告。"""
        if not self.initialized:
            raise ValueError("请先创建模拟账户")
        code = _validate_ticker(code)
        day = normalize_date(date)
        self._prepare_session(day)
        close = float(bar.get("close", 0.0))
        if close > 0:
            self.portfolio.mark({code: close})

        order = Order.buy(code, shares, reason="模拟盘·最近已收盘价") if side.is_buy \
            else Order.sell(code, shares, reason="模拟盘·最近已收盘价")
        broker = Broker(
            self.portfolio,
            cost=CostModel(),
            rules=TradingRules(),
            fill_field="close",
            instrument_of=_instrument_from_quote_code,
        )
        broker.submit([order], day, {code: close})
        report = broker.execute_pending(
            day, {code: dict(bar)}, prev_closes={code: prev_close} if prev_close else {},
        )

        if report.fills:
            fill = report.fills[0]
            self.history.append({
                "date": fill.date.strftime("%Y-%m-%d"), "code": fill.code,
                "side": fill.side.label, "shares": fill.shares,
                "price": fill.price, "ref_price": fill.ref_price,
                "gross": fill.gross, "fees": fill.cost.explicit_total,
                "slippage": fill.cost.slippage, "status": "成交", "reason": "",
            })
        else:
            rejection = report.rejections[0] if report.rejections else None
            self.history.append({
                "date": day.strftime("%Y-%m-%d"), "code": code,
                "side": side.label, "shares": int(shares), "price": close,
                "ref_price": close, "gross": 0.0, "fees": 0.0,
                "slippage": 0.0, "status": "拒单",
                "reason": rejection.reason if rejection else "订单未成交",
            })

        self.last_session = day
        self.portfolio.check_invariant()
        self._save()
        return report

    def _prepare_session(self, day: pd.Timestamp) -> None:
        if self.last_session is not None and day < self.last_session:
            raise ValueError(
                f"行情日期 {day.date()} 早于账户最近交易日 {self.last_session.date()}，"
                "请刷新行情后再操作"
            )
        if self.last_session is not None and day > self.last_session:
            self.portfolio.settle()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        positions = {
            code: {
                "shares": pos.shares,
                "cost_basis": pos.cost_basis,
                "last_price": pos.last_price,
                "frozen_shares": pos.frozen_shares,
            }
            for code, pos in self.portfolio.positions.items()
        }
        payload = {
            "version": _SCHEMA_VERSION,
            "initial_cash": self.initial_cash,
            "cash": self.portfolio.cash,
            "net_cash_flow": self.portfolio.net_cash_flow,
            "realized_pnl": self.portfolio.realized_pnl,
            "total_fees": self.portfolio.total_fees,
            "last_session": self.last_session.strftime("%Y-%m-%d")
            if self.last_session is not None else None,
            "positions": positions,
            "history": self.history[-2000:],
        }
        temp = self.path.with_name(self.path.name + ".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(self.path)


def _instrument_from_quote_code(code: str) -> Instrument:
    """Instrument 的规则表以六位数字为键；行情适配器还接受 sh/sz/bj 前缀。"""
    text = str(code)
    if text[:2].lower() in {"sh", "sz", "bj"}:
        text = text[2:]
    return Instrument.from_code(text)


def _validate_ticker(code: str) -> str:
    text = str(code).strip()
    lowered = text.lower()
    if len(text) == 6 and text.isdigit():
        return text
    if (len(text) == 8 and lowered[:2] in {"sh", "sz", "bj"}
            and text[2:].isdigit()):
        if lowered.startswith("sh000") or lowered.startswith("sz399"):
            raise ValueError("指数没有可交易份额，不能提交模拟订单")
        return text[2:]
    raise ValueError("模拟盘仅接受沪深北交易所的 6 位证券代码")
