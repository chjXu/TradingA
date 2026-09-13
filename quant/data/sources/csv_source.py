"""CSV 数据源：落盘与读回。

两个用途：

1. **离线复现**。把合成数据（或真实行情）导出成 CSV，之后所有测试与演示
   都读同一份文件，不依赖网络、不依赖 qstock，结果可复现。
2. **人工核对**。可以用 Excel 打开看一眼，确认引擎拿到的数字和你想的一致。

目录结构约定为 `<root>/<code>.csv`，每个文件是标准的 OHLCV 表，
第一列是日期（`date` 或索引列）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from ...exceptions import NoDataError
from ...utils import normalize_date
from ..base import DataSource, standardize_bars

__all__ = ["CsvSource"]


class CsvSource(DataSource):
    """从目录读取行情 CSV。

    >>> src = CsvSource("data/synthetic")            # doctest: +SKIP
    >>> src.get_bars("黄金ETF基金").tail()            # doctest: +SKIP
    """

    name = "csv"

    def __init__(
        self,
        root: str | Path,
        pattern: str = "{code}.csv",
        encoding: str = "utf-8-sig",
        name_map: dict[str, str] | None = None,
    ) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise NoDataError(f"CSV 目录不存在：{self.root}")
        self.pattern = pattern
        self.encoding = encoding
        self.name_map = dict(name_map or {})
        self._cache: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------ 读

    def _path(self, code: str) -> Path:
        return self.root / self.pattern.format(code=code)

    def available_codes(self) -> list[str]:
        """目录里实际有哪些标的。"""
        prefix, _, suffix = self.pattern.partition("{code}")
        codes = []
        for path in sorted(self.root.glob(f"*{suffix or '.csv'}")):
            name = path.name
            if prefix and not name.startswith(prefix):
                continue
            code = name[len(prefix): len(name) - len(suffix)] if suffix else name[len(prefix):]
            codes.append(code)
        return codes

    def get_bars(self, code: str, start=None, end=None, freq: str = "d", fqt: int = 1):
        if code not in self._cache:
            path = self._path(code)
            if not path.is_file():
                raise NoDataError(f"找不到 {code} 的行情文件：{path}")
            # float_precision="round_trip" 必须有：pandas 3 的默认浮点解析
            # 不是无损的，实测能把 101.10681984648953 读成 ...951，差 1 个 ULP。
            # 数据层不该悄悄扰动价格——这种误差会顺着净值曲线一路放大。
            raw = pd.read_csv(path, encoding=self.encoding, float_precision="round_trip")
            # 优先用显式的 date 列；否则用第一列。
            date_col = next(
                (c for c in raw.columns if str(c).strip().lower() in ("date", "日期", "时间")),
                raw.columns[0],
            )
            self._cache[code] = standardize_bars(raw.set_index(date_col), code)

        frame = self._cache[code]
        if start is not None:
            frame = frame[frame.index >= normalize_date(start)]
        if end is not None:
            frame = frame[frame.index <= normalize_date(end)]
        if len(frame) == 0:
            raise NoDataError(f"{code} 在 {start} ~ {end} 区间内没有数据")
        return frame.copy()

    def list_symbols(self, market: str = "沪深A") -> pd.DataFrame:
        codes = self.available_codes()
        return pd.DataFrame({
            "code": codes,
            "name": [self.name_map.get(c, c) for c in codes],
        })

    # ------------------------------------------------------------ 写

    @staticmethod
    def dump(
        source: DataSource,
        codes: Sequence[str],
        root: str | Path,
        start=None,
        end=None,
        encoding: str = "utf-8-sig",
        **kwargs,
    ) -> list[Path]:
        """把任意数据源的行情导出成 CSV，返回写出的文件列表。

        >>> from quant.data.synthetic import SyntheticSource      # doctest: +SKIP
        >>> src = SyntheticSource(["A"], "2024-01-01", "2024-06-30")  # doctest: +SKIP
        >>> CsvSource.dump(src, ["A"], "data/synth")              # doctest: +SKIP
        [PosixPath('data/synth/A.csv')]
        """
        out_dir = Path(root)
        out_dir.mkdir(parents=True, exist_ok=True)

        written: list[Path] = []
        for code in codes:
            try:
                frame = source.get_bars(code, start=start, end=end, **kwargs)
            except NoDataError:
                # 该标的在区间内没有数据（例如尚未上市），跳过而不是中断导出。
                continue
            path = out_dir / f"{code}.csv"
            export = frame.copy()
            export.index.name = "date"
            export.index = export.index.strftime("%Y-%m-%d")
            export.to_csv(path, encoding=encoding)
            written.append(path)
        return written
