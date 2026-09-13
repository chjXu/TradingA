"""框架异常体系。

旧代码把 `Exception` 一网打尽后 `print` + `sleep(30)`（见 test/test.py:156），
异常被吞掉且不退出，导致"静默无输出"成了常态。这里给每类错误一个明确类型，
让调用方能区分"数据没有"（可降级）和"订单非法"（是 bug，必须炸）。
"""

from __future__ import annotations


class QuantError(Exception):
    """框架内所有异常的基类。"""


# ---------------------------------------------------------------- 数据层

class DataError(QuantError):
    """数据获取或形态不合法。"""


class DateFormatError(DataError):
    """日期字符串无法解析。"""


class NoDataError(DataError):
    """请求的区间内没有任何 bar（例如标的尚未上市）。"""


class DataSourceUnavailable(DataError):
    """可选数据源未安装或不可用，例如没装 qstock。"""


# ---------------------------------------------------------------- 回测层

class LookaheadError(QuantError):
    """策略试图读取当前时刻之后的数据。

    这是框架主动拦截前视偏差的方式：`GuardedPortal` 在 `dt` 时刻拒绝任何
    超出 `dt` 的窗口访问。旧实现里"用当日收盘价算信号、又假设当日开盘价成交"
    就是这一类错误，但没有任何机制能发现它。
    """


class OrderError(QuantError):
    """订单本身不合法，属于调用方的 bug。"""


class OrderRejected(OrderError):
    """订单被市场规则拒绝：涨跌停一字板、停牌、零成交量、T+1 未解禁。

    与 `OrderError` 的区别：这是**正常**的市场行为，策略应当容忍，
    调用方通常只需记录而不是中断回测。
    """


class InsufficientCash(OrderRejected):
    """可用资金不足以完成买入。"""


# ---------------------------------------------------------------- 配置层

class ConfigError(QuantError):
    """配置文件缺字段、类型错误或取值越界。"""
