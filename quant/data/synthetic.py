"""合成数据源。

存在的理由：qstock 在本机装不起来（会拖 `py-mini-racer`/`func-timeout`/`pywencai`），
但引擎、成本模型、绩效分析、参数扫描的正确性必须能被**实际运行**验证，
而不是靠读代码。这个模块提供确定性的合成行情，让整套框架可以离线跑通。

关键设计：**故意制造现实中的麻烦**。一条干净的随机游走测不出任何东西——
它既不会有停牌缺口，也不会有涨跌停一字板，更不会有标的比别人晚两年上市。
这里把旧代码里真实遇到过的坑全部复现出来：

* **上市日错位** —— 复现"纳斯达克ETF要从2023-09-18才有数据"（旧代码注释里
  明确提到的现象），用来测数据不足时策略是否正确跳过。
* **停牌缺口** —— 连续若干日没有 bar，用来测 carry-forward 与停牌拒单。
* **涨跌停 / 一字板** —— 测 `reject_on_limit`；一字板当天 high==low，
  买不进也卖不出。
* **零成交量** —— 测 `reject_zero_volume`。

全部由 `seed` 驱动，同种子必然同结果，可直接进 CI。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from ..exceptions import NoDataError
from ..utils import normalize_date
from .base import DataSource, standardize_bars
from .calendar import TradingCalendar

__all__ = ["SyntheticConfig", "SyntheticSource"]


@dataclass
class SyntheticConfig:
    """合成数据的"麻烦"开关。默认全开，因为默认就该测最坏情况。"""

    seed: int = 42
    s0: float = 100.0            # 起始价格
    mu: float = 0.06             # 年化漂移
    sigma: float = 0.28          # 年化波动率
    listing_jitter: bool = True  # 标的错位上市（0~250 个交易日）
    max_listing_delay: int = 250
    with_gaps: bool = True       # 停牌缺口
    with_limits: bool = True     # 涨跌停
    with_zero_volume: bool = True
    limit_pct: float = 0.10      # 制造涨跌停时使用的幅度
    names: dict[str, str] = field(default_factory=dict)


class SyntheticSource(DataSource):
    """确定性合成行情源。

    >>> src = SyntheticSource(["A", "B"], "2020-01-01", "2021-12-31", seed=7)
    >>> bars = src.get_bars("A")
    >>> list(bars.columns)
    ['open', 'high', 'low', 'close', 'volume']
    """

    name = "synthetic"

    def __init__(
        self,
        codes: Sequence[str],
        start,
        end,
        config: SyntheticConfig | None = None,
        *,
        seed: int | None = None,
        **overrides,
    ) -> None:
        if not codes:
            raise ValueError("codes 不能为空")

        self.codes = list(codes)
        self.start = normalize_date(start)
        self.end = normalize_date(end)

        cfg = config or SyntheticConfig()
        if seed is not None:
            cfg = SyntheticConfig(**{**cfg.__dict__, "seed": seed})
        for key, value in overrides.items():
            if not hasattr(cfg, key):
                raise TypeError(f"SyntheticConfig 没有字段 {key!r}")
            setattr(cfg, key, value)
        self.config = cfg

        self._sessions = TradingCalendar().sessions(self.start, self.end)
        if len(self._sessions) == 0:
            raise NoDataError(f"{self.start.date()} ~ {self.end.date()} 之间没有交易日")

        self._frames: dict[str, pd.DataFrame] = self._generate()
        # 日历取实际生成出来的交易日并集 —— 与真实回测用 union 模式的语义一致。
        all_idx = self._frames[self.codes[0]].index
        for code in self.codes[1:]:
            all_idx = all_idx.union(self._frames[code].index)
        self.calendar = TradingCalendar.from_sessions(all_idx, name="synthetic")

    # ------------------------------------------------------------ 生成

    def _generate(self) -> dict[str, pd.DataFrame]:
        frames: dict[str, pd.DataFrame] = {}
        for offset, code in enumerate(self.codes):
            # 每个 code 用独立的 rng，这样增删标的不会影响其余标的的序列，
            # 参数扫描时改股票池不会让已有结果整体漂移。
            rng = np.random.default_rng(self.config.seed + 1000 * (offset + 1))
            frames[code] = self._generate_one(code, rng)
        return frames

    def _generate_one(self, code: str, rng: np.random.Generator) -> pd.DataFrame:
        cfg = self.config
        sessions = self._sessions

        # ---- 上市日错位
        delay = int(rng.integers(0, cfg.max_listing_delay + 1)) if cfg.listing_jitter else 0
        delay = min(delay, max(0, len(sessions) - 30))    # 保证至少留下 30 个交易日
        live = sessions[delay:]
        n = len(live)

        # ---- 几何布朗运动收盘价
        dt = 1.0 / 252.0
        drift = (cfg.mu - 0.5 * cfg.sigma**2) * dt
        shocks = rng.standard_normal(n) * cfg.sigma * np.sqrt(dt)
        closes = cfg.s0 * np.exp(np.cumsum(drift + shocks))

        # ---- 开盘价：昨收加一个小的隔夜跳空
        prev_close = np.concatenate([[cfg.s0], closes[:-1]])
        gap = rng.normal(0.0, 0.004, n)
        opens = prev_close * (1.0 + gap)

        # ---- 最高/最低：包住开收盘，再加一点影线
        hi_pad = np.abs(rng.normal(0.0, 0.006, n))
        lo_pad = np.abs(rng.normal(0.0, 0.006, n))
        highs = np.maximum(opens, closes) * (1.0 + hi_pad)
        lows = np.minimum(opens, closes) * (1.0 - lo_pad)
        volumes = rng.lognormal(mean=13.0, sigma=0.5, size=n).round()

        frame = pd.DataFrame(
            {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
            index=live,
        )

        # ---- 涨跌停 + 一字板
        if cfg.with_limits:
            frame = self._apply_limits(frame, rng)

        # ---- 零成交量
        if cfg.with_zero_volume:
            k = max(1, n // 40)
            zero_days = rng.choice(n, size=min(k, n), replace=False)
            frame.iloc[zero_days, frame.columns.get_loc("volume")] = 0.0

        # ---- 停牌缺口：整段删掉 bar
        if cfg.with_gaps:
            frame = self._carve_gaps(frame, rng)

        frame = frame.sort_index()
        frame["volume"] = frame["volume"].astype("float64")
        return frame

    def _apply_limits(self, frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        """制造涨跌停日，其中一部分是一字板（high == low）。"""
        cfg = self.config
        n = len(frame)
        # 每月 1~2 天
        months = frame.index.to_period("M")
        unique_months = months.unique()
        hit_positions: list[int] = []
        for period in unique_months:
            count = int(rng.integers(1, 3))
            positions = np.flatnonzero(months == period)
            if len(positions) == 0:
                continue
            hit_positions.extend(rng.choice(positions, size=min(count, len(positions)),
                                            replace=False).tolist())
        if not hit_positions:
            return frame

        result = frame.copy()
        for pos in sorted(set(hit_positions)):
            if pos == 0:
                continue
            prev_close = result.iloc[pos - 1]["close"]
            direction = 1.0 if rng.random() < 0.5 else -1.0
            limit_price = prev_close * (1.0 + direction * cfg.limit_pct)
            one_word = rng.random() < 0.4        # 40% 是一字板
            if one_word:
                result.iloc[pos, result.columns.get_loc("open")] = limit_price
                result.iloc[pos, result.columns.get_loc("high")] = limit_price
                result.iloc[pos, result.columns.get_loc("low")] = limit_price
                result.iloc[pos, result.columns.get_loc("close")] = limit_price
            else:
                result.iloc[pos, result.columns.get_loc("open")] = limit_price
                # 收盘略微回封，让它不是严格一字
                result.iloc[pos, result.columns.get_loc("close")] = limit_price * (
                    1.0 - direction * 0.002
                )
        # 保证 high >= max(open, close) >= min(open, close) >= low
        result["high"] = result[["high", "open", "close"]].max(axis=1)
        result["low"] = result[["low", "open", "close"]].min(axis=1)
        return result

    def _carve_gaps(self, frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        """随机挖掉 1~3 段连续 bar，模拟停牌。"""
        n = len(frame)
        if n < 60:
            return frame
        drop: set[int] = set()
        segments = int(rng.integers(1, 4))
        for _ in range(segments):
            length = int(rng.integers(3, 16))
            # 留出首尾各 20 天，避免把上市日或最后一天挖掉。
            start = int(rng.integers(20, max(21, n - 20 - length)))
            drop.update(range(start, min(start + length, n)))
        keep = [i for i in range(n) if i not in drop]
        return frame.iloc[keep]

    # ------------------------------------------------------------ DataSource

    def get_bars(self, code: str, start=None, end=None, freq: str = "d", fqt: int = 1):
        if code not in self._frames:
            raise NoDataError(f"合成数据源没有标的 {code!r}，现有：{self.codes}")
        frame = self._frames[code]
        if start is not None:
            frame = frame[frame.index >= normalize_date(start)]
        if end is not None:
            frame = frame[frame.index <= normalize_date(end)]
        if len(frame) == 0:
            raise NoDataError(
                f"{code} 在 {start} ~ {end} 区间内没有数据"
                f"（该标的实际上市于 {self._frames[code].index[0].date()}）"
            )
        return standardize_bars(frame, code)

    def list_symbols(self, market: str = "沪深A") -> pd.DataFrame:
        return pd.DataFrame({
            "code": self.codes,
            "name": [self.config.names.get(c, c) for c in self.codes],
        })

    # ------------------------------------------------------------ 测试辅助

    def poison_after(self, cut) -> "SyntheticSource":
        """把 `cut` 之后的所有 bar 乘以 100，返回一个新数据源。

        用于前视偏差探测：如果策略在 `cut` 之前就"看到"了未来的极值，
        那么 `cut` 之前的净值曲线也会跟着变。正确的实现必须逐点不变。
        """
        cut_ts = normalize_date(cut)
        clone = object.__new__(SyntheticSource)
        clone.__dict__.update(self.__dict__)
        clone._frames = {}
        for code, frame in self._frames.items():
            mutated = frame.copy()
            mask = mutated.index > cut_ts
            mutated.loc[mask, ["open", "high", "low", "close"]] *= 100.0
            clone._frames[code] = mutated
        return clone
