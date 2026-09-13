"""具体的数据源实现。

qstock 适配器在这里是被**延迟导入**的：没装 qstock 时
`from quant.data.sources import MemorySource` 依然可用，只有真的去
实例化 `QstockSource` 才会报缺依赖。这样框架核心与全部离线测试
都不受行情 SDK 的安装状况影响。
"""

from .csv_source import CsvSource
from .memory import MemorySource

__all__ = ["MemorySource", "CsvSource", "QstockSource"]


def __getattr__(name: str):
    if name == "QstockSource":
        from .qstock_source import QstockSource

        globals()[name] = QstockSource
        return QstockSource
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
