"""工作台的账户来源、演示持仓和离线明细导出。"""
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from .. import assets
from ..analytics.assets import Statement
from ..data.calendar import TradingCalendar
from . import archive, presets


PERSONAL = "个人账本"
TRACKING = "收盘跟踪"
DEMO = "示例组合"
KINDS = {"buy": "买入", "sell": "卖出", "dividend": "现金分红", "deposit": "入金", "withdraw": "出金"}
NAMES = presets.ASSET_DEFAULT_NAMES


def database():
    return archive.ROOT.parent / "assets" / "personal.sqlite3"


def dates(prices):
    """只允许从最近连续交易日段内选取起点。"""
    days = TradingCalendar().sessions(prices.index[0], prices.index[-1])
    gaps = days.difference(prices.dropna().index)
    if len(gaps):
        days = days[days > gaps[-1]]
    return list(days.strftime("%Y-%m-%d"))


def demo(prices):
    day = dates(prices)[-61]
    levels = prices.loc[day]
    shares = {code: int(100_000 * presets.ASSET_DEFAULT_WEIGHTS[code] / price / 100) * 100
              for code, price in levels.items()}
    cash = 100_000 - sum(shares[c] * p for c, p in levels.items())
    return assets.Book(opening=dict(date=day, shares=shares, cash=cash))


def positions(report):
    fields = {"shares": "份额", "cost": "单位成本", "close": "收盘价", "value": "市值",
              "floating": "持仓浮盈", "weight": "账户权重"}
    return _named(report.holdings.sort_values("value", ascending=False), fields)


def attribution(report):
    fields = {"realized": "卖出已实现", "float_change": "浮盈变化", "dividend": "分红",
              "fee": "显性费用", "slippage": "模拟滑点", "gross": "成本前损益", "net": "净贡献"}
    return _named(report.attribution.sort_values("net", ascending=False), fields)


def _named(table, fields):
    out = table[list(fields)].rename(columns=fields).copy()
    out.insert(0, "基金", out.index.map(NAMES))
    return out.rename_axis("代码").reset_index()


def transactions(report):
    if report.transactions.empty:
        return pd.DataFrame()
    data = report.transactions.copy()
    if "execution" in data:
        data["date"] = data.execution
    data["kind"] = data.kind.map(KINDS)
    data["基金"] = data.code.map(NAMES) if "code" in data else None
    fields = {"date": "发生日", "kind": "类型", "基金": "基金", "shares": "份额", "price": "成交价",
              "fee": "显性费用", "slippage": "模拟滑点", "cash": "现金变动", "balance": "现金余额"}
    return data.reindex(columns=fields).rename(columns=fields)


def export(report: Statement, source: str):
    daily = report.daily.rename_axis("日期").reset_index().rename(columns={
        "equity": "权益", "cash": "现金", "market": "持仓市值", "deposits": "入金",
        "withdrawals": "出金", "pnl": "区间损益", "change": "区间收益率", "nav": "净值",
        "drawdown": "回撤", "hold": "期初持仓不动净值"})
    buf = BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as archive_file:
        for title, frame in [("估值", daily), ("持仓", positions(report)), ("损益归因", attribution(report)),
                             ("资金流水", transactions(report))]:
            if not frame.empty:
                archive_file.writestr(f"{source}-{title}.csv", frame.to_csv(index=False).encode("utf-8-sig"))
    return buf.getvalue()
