"""具体的数据源实现。

qstock 适配器在这里是被**延迟导入**的：没装 qstock 时
`from quant.data.sources import MemorySource` 依然可用，只有真的去
实例化 `QstockSource` 才会报缺依赖。这样框架核心与全部离线测试
都不受行情 SDK 的安装状况影响。

`HttpQuoteSource` 与它不同，是**直接导入**的：它只用标准库（urllib + json），
没有 SDK 要躲。★ 而 qstock 那层"延迟"在本机还有第二个理由——`import qstock`
自己就会联网（见 `qstock_source.py` 顶部实测），所以它连"装了就能导入"都不成立。
"""

from .csv_source import CsvSource
from .memory import MemorySource
from .web_source import HttpQuoteSource, QuoteTransport, SinaTransport, TencentTransport

__all__ = [
    "MemorySource",
    "CsvSource",
    "HttpQuoteSource",
    "QuoteTransport",
    "TencentTransport",
    "SinaTransport",
    "QstockSource",
]


def __getattr__(name: str):
    if name == "QstockSource":
        from .qstock_source import QstockSource

        globals()[name] = QstockSource
        return QstockSource
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
