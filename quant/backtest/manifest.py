"""可复现回测的配置与运行凭证。

运行编号由四个稳定输入生成：回测配置、实际读入行情、策略与引擎代码。
时间戳和机器环境只写入清单，避免同一份研究重跑时得到不同编号。
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..data.fingerprint import fingerprint_frames

__all__ = ["BacktestSpec", "RunManifest", "canonical_json", "fingerprint_frames"]

MANIFEST_SCHEMA_VERSION = 2


def _normalize(value: Any) -> Any:
    """将配置值变成稳定、可 JSON 序列化的基本类型。"""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            raise ValueError("运行配置不能包含 NaN 或无穷值")
        return number
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Enum):
        return _normalize(value.value)
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _normalize(value.to_dict())
    if hasattr(value, "__dataclass_fields__"):
        return _normalize(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _normalize(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (tuple, list, set, frozenset)):
        items = [_normalize(item) for item in value]
        return sorted(items, key=repr) if isinstance(value, (set, frozenset)) else items
    raise TypeError(f"运行配置含有无法规范化的值：{type(value).__name__}")


def canonical_json(value: Any) -> str:
    """返回稳定 JSON；拒绝非有限数，避免不同错误配置共用运行编号。"""
    return json.dumps(
        _normalize(value), sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False,
    )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class BacktestSpec:
    """单次回测的核心配置快照，与 UI 表单对象解耦。"""

    strategy: str
    codes: tuple[str, ...]
    start: str
    end: str
    initial_cash: float
    benchmark: str | None
    risk_free_rate: float
    fill: str
    warmup: int | str
    calendar_mode: str
    strategy_parameters_json: str
    cost_model_json: str
    trading_rules_json: str
    risk_limits_json: str = "{}"
    schema_version: int = MANIFEST_SCHEMA_VERSION

    @classmethod
    def capture(cls, *, strategy: Any, start, end, initial_cash: float,
                benchmark: str | None, risk_free_rate: float, fill: str, warmup: Any,
                calendar_mode: str, cost_model: Any, trading_rules: Any,
                risk_limits: Any = None) -> "BacktestSpec":
        params = getattr(strategy, "params", {})
        normalized_warmup = (
            int(warmup) if isinstance(warmup, (int, np.integer))
            else pd.Timestamp(warmup).date().isoformat() if warmup
            else 0
        )
        return cls(
            strategy=f"{type(strategy).__module__}.{type(strategy).__qualname__}",
            codes=tuple(str(code) for code in strategy.codes),
            start=pd.Timestamp(start).date().isoformat(),
            end=pd.Timestamp(end).date().isoformat(),
            initial_cash=float(initial_cash),
            benchmark=benchmark,
            risk_free_rate=float(risk_free_rate),
            fill=str(fill),
            warmup=normalized_warmup,
            calendar_mode=str(calendar_mode),
            strategy_parameters_json=canonical_json(params),
            cost_model_json=canonical_json(cost_model),
            trading_rules_json=canonical_json(trading_rules),
            risk_limits_json=canonical_json(risk_limits or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "strategy": self.strategy,
            "codes": list(self.codes),
            "start": self.start,
            "end": self.end,
            "initial_cash": self.initial_cash,
            "benchmark": self.benchmark,
            "risk_free_rate": self.risk_free_rate,
            "fill": self.fill,
            "warmup": self.warmup,
            "calendar_mode": self.calendar_mode,
            "strategy_parameters": json.loads(self.strategy_parameters_json),
            "cost_model": json.loads(self.cost_model_json),
            "trading_rules": json.loads(self.trading_rules_json),
            "risk_limits": json.loads(self.risk_limits_json),
        }


@dataclass(frozen=True)
class RunManifest:
    """一次回测的可追溯凭证；可以随结果序列化或落盘。"""

    run_id: str
    created_at_utc: str
    config_sha256: str
    data_sha256: str
    calendar_sha256: str
    code_sha256: str
    spec: Mapping[str, Any]
    source: tuple[Mapping[str, Any], ...]
    price_basis: str
    data_coverage: tuple[Mapping[str, Any], ...]
    environment: Mapping[str, Any]

    @classmethod
    def create(cls, *, spec: BacktestSpec, portal, source: Any,
               strategy: Any) -> "RunManifest":
        spec_payload = spec.to_dict()
        config_hash = _sha256(canonical_json(spec_payload).encode("utf-8"))
        data_hash = portal.data_fingerprint()
        calendar_hash = _sha256(canonical_json([
            pd.Timestamp(session).date().isoformat() for session in portal.sessions
        ]).encode("utf-8"))
        code_files = _code_files(strategy)
        code_digest = hashlib.sha256()
        for name, content_hash in sorted(code_files.items()):
            code_digest.update(name.encode("utf-8"))
            code_digest.update(content_hash.encode("ascii"))
        code_hash = code_digest.hexdigest()
        source_rows = _source_descriptors(source)
        run_payload = canonical_json({
            "schema": MANIFEST_SCHEMA_VERSION,
            "config": config_hash,
            "data": data_hash,
            "calendar": calendar_hash,
            "code": code_hash,
        })
        run_id = _sha256(run_payload.encode("utf-8"))[:20]
        return cls(
            run_id=run_id,
            created_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            config_sha256=config_hash,
            data_sha256=data_hash,
            calendar_sha256=calendar_hash,
            code_sha256=code_hash,
            spec=spec_payload,
            source=tuple(source_rows),
            price_basis=_price_basis(source_rows),
            data_coverage=tuple(portal.data_coverage()),
            environment={
                "python": platform.python_version(),
                "implementation": platform.python_implementation(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "quant": _package_version("quant"),
                "qstock": _package_version("qstock"),
                "platform": sys.platform,
                "code_files": code_files,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return _normalize({
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "run_id": self.run_id,
            "created_at_utc": self.created_at_utc,
            "config_sha256": self.config_sha256,
            "data_sha256": self.data_sha256,
            "calendar_sha256": self.calendar_sha256,
            "code_sha256": self.code_sha256,
            "spec": self.spec,
            "source": self.source,
            "price_basis": self.price_basis,
            "data_coverage": self.data_coverage,
            "environment": self.environment,
        })


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _source_descriptors(source: Any) -> list[dict[str, Any]]:
    """记录装饰器与回退链的源、周期、复权口径。"""
    found: list[dict[str, Any]] = []
    visited: set[int] = set()

    def visit(node: Any) -> None:
        if node is None or id(node) in visited:
            return
        visited.add(id(node))
        item = {
            "name": str(getattr(node, "name", type(node).__name__)),
            "class": f"{type(node).__module__}.{type(node).__qualname__}",
        }
        for field in ("freq", "fqt", "last_source", "last_transport"):
            value = getattr(node, field, None)
            if value is not None:
                item[field] = _normalize(value)
        found.append(item)
        visit(getattr(node, "upstream", None))
        for child in (getattr(node, "sources", ()) or ()):
            visit(child)

    visit(source)
    return found


def _price_basis(source_rows: list[dict[str, Any]]) -> str:
    raw_values = [row["fqt"] for row in source_rows if "fqt" in row]
    if any(not isinstance(value, (int, np.integer)) for value in raw_values):
        return "数据源自定义或混合口径"
    requested = {int(value) for value in raw_values}
    if len(requested) != 1:
        return "数据源自定义或混合口径"
    return {
        0: "不复权 (fqt=0)",
        1: "前复权 (fqt=1)",
        2: "后复权 (fqt=2)",
    }.get(requested.pop(), "未知复权口径")


def _code_files(strategy: Any) -> dict[str, str]:
    """指纹覆盖策略模块与影响撮合、记账、数据切片的核心源码。"""
    package_root = Path(__file__).resolve().parents[1]
    candidates = [
        package_root / "backtest" / name
        for name in ("engine.py", "broker.py", "order.py", "sizer.py", "recorder.py", "risk.py",
                     "manifest.py")
    ] + [
        package_root / "portfolio" / name
        for name in ("cost.py", "portfolio.py", "position.py")
    ] + [
        package_root / "analytics" / name
        for name in ("benchmark.py", "metrics.py", "returns.py", "summary.py", "trades.py")
    ] + [
        package_root / "data" / "portal.py",
        package_root / "data" / "base.py",
        package_root / "data" / "calendar.py",
        package_root / "data" / "instrument.py",
        package_root / "data" / "snapshot.py",
        package_root / "data" / "fingerprint.py",
        package_root / "analytics" / "research.py",
        package_root / "backtest" / "validation.py",
        package_root / "utils.py",
        package_root / "strategy" / "base.py",
        package_root / "strategy" / "periodic_rebalance.py",
    ]
    try:
        strategy_path = Path(inspect.getsourcefile(type(strategy)) or "").resolve()
        if strategy_path.is_file():
            candidates.append(strategy_path)
    except (OSError, TypeError):
        pass

    files: dict[str, str] = {}
    for path in candidates:
        if not path.is_file():
            continue
        try:
            name = path.relative_to(package_root.parent).as_posix()
        except ValueError:
            name = path.name
        files[name] = _sha256(path.read_bytes())
    return dict(sorted(files.items()))
