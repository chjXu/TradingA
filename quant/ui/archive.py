"""本机实验档案。仅使用 JSON 和 CSV，不反序列化可执行对象。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

import pandas as pd

from ..analytics.metrics import all_metrics
from ..analytics.research import attribution, cash_ledger, daily_report
from ..analytics.trades import round_trips
from ..backtest.manifest import canonical_json
from ..backtest.validation import WalkForward
from ..data import names
from ..data.snapshot import DailySnapshot, Sample, prepare_sample
from ..exceptions import ConfigError, QuantError
from . import presets, sweep
from .runner import RunOutcome, RunSpec, _preflight, run
from .schema import CYCLE_CHOICES

ROOT = Path(__file__).resolve().parents[2] / "outputs" / "research"


@dataclass(frozen=True)
class Record:
    path: Path
    info: dict

    def nav(self) -> pd.Series:
        return self._read_nav("daily.csv")

    def control_nav(self) -> pd.Series:
        return self._read_nav("control.csv")

    def _read_nav(self, table: str) -> pd.Series:
        with ZipFile(self.path) as archive:
            data = pd.read_csv(BytesIO(archive.read(table)), index_col="date",
                               parse_dates=["date"], usecols=["date", "nav"], float_precision="round_trip")
        nav = pd.to_numeric(data["nav"], errors="raise")
        if (not isinstance(data.index, pd.DatetimeIndex) or not data.index.is_unique
                or data.index.hasnans or nav.isna().any() or not nav.between(0, float("inf"), inclusive="neither").all()):
            raise ConfigError(f"{self.path.name} 的交易日或净值无效。")
        return nav


def _names(spec: RunSpec) -> dict[str, str]:
    table = names.default_table()
    return {code: label for code in spec.trading_codes
            if (label := table.name_of(code) or presets.ASSET_DEFAULT_NAMES.get(code))}


def bundle(outcome: RunOutcome) -> tuple[str, bytes]:
    result = outcome.result
    if result is None or result.manifest is None:
        raise ConfigError("只有完成的回测才能归档。")
    manifest = result.manifest
    request = {"spec": outcome.spec.to_payload(),
               "plan": asdict(outcome.plan) if outcome.plan else None}
    info = {**request, "run_id": manifest.run_id, "created": manifest.created_at_utc,
            "names": _names(outcome.spec),
            "start": str(result.start.date()), "end": str(result.end.date()),
            "return": result.total_return, "drawdown": result.metrics.get("max_drawdown"),
            "fills": result.n_fills, "costs": result.total_costs,
            "checks_failed": [c.name for c in outcome.checks if c.ok is False]}
    tables = {
        "daily": daily_report(result).reset_index(),
        "weights": result.weights.rename_axis("date").reset_index(),
        "orders": result.orders, "fills": result.fills, "rejections": result.rejections,
        "risk": result.risk_events, "cash": cash_ledger(result).rename_axis("date").reset_index(),
        "attribution": attribution(result).rename_axis("code").reset_index(),
        "trades": round_trips(result.fills),
        "checks": pd.DataFrame([asdict(c) for c in outcome.checks]),
    }
    if not result.dividends.empty:
        tables["dividends"] = result.dividends
    if outcome.validation:
        tables.update(folds=outcome.validation.folds, trials=outcome.validation.trials)
        if outcome.validation.control is not None:
            control = outcome.validation.control
            tables["control"] = daily_report(control).reset_index()
            info["control_run_id"] = control.manifest.run_id
    if outcome.sample is not None:
        codes = _universe(outcome.spec)
        panel = outcome.sample.source.get_panel(codes)
        info["inputs"] = []
        for i, code in enumerate(codes):
            bars = panel[code]
            info["inputs"].append({col: str(dtype) for col, dtype in bars.dtypes.items()})
            tables[f"inputs/{i}"] = bars.rename_axis("date").reset_index()
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("experiment.json", canonical_json(info))
        archive.writestr("manifest.json", canonical_json(manifest.to_dict()))
        archive.writestr("metrics.json", pd.Series(outcome.metrics, dtype=object).to_json(
            force_ascii=False, date_format="iso", double_precision=15))
        for name, table in tables.items():
            archive.writestr(f"{name}.csv", table.to_csv(index=False).encode("utf-8-sig"))
    suffix = sha256(canonical_json(request).encode()).hexdigest()[:8]
    return f"{manifest.run_id}-{suffix}.zip", buffer.getvalue()


def _universe(spec: RunSpec) -> list[str]:
    return [*spec.trading_codes, *([spec.benchmark] if spec.benchmark else [])]


def replay(record: Record, *, progress=None) -> RunOutcome:
    """仅从原始档案读取输入，按当前引擎重算，不覆盖原实验。"""
    spec = RunSpec.from_payload(record.info["spec"])
    plan = WalkForward(**record.info["plan"]) if record.info["plan"] else None
    return run(spec, sample=original_sample(record, spec), plan=plan, progress=progress)


def can_reuse(record: Record, spec: RunSpec) -> bool:
    """只有行情请求一致时，才允许用原快照修改参数。"""
    original = RunSpec.from_payload(record.info["spec"])
    return ("inputs" in record.info and original.trading_codes == spec.trading_codes
            and bool(original.params.get("premium_filter")) == bool(spec.params.get("premium_filter"))
            and (original.strategy in presets.VIX_STRATEGIES) == (spec.strategy in presets.VIX_STRATEGIES)
            and original.benchmark == spec.benchmark and original.start == spec.start
            and original.end == spec.end and original.warmup == spec.warmup
            and original.common_start == spec.common_start and original.offline == spec.offline)


def original_sample(record: Record, spec: RunSpec) -> Sample:
    if not can_reuse(record, spec):
        raise ConfigError("行情请求已改变，无法沿用原记录的快照。")
    frames = {}
    with ZipFile(record.path) as source:
        meta = json.loads(source.read("experiment.json"))
        if (meta["run_id"] != record.info["run_id"]
                or RunSpec.from_payload(meta["spec"]) != RunSpec.from_payload(record.info["spec"])):
            raise ConfigError("原档案已变化，请重新选择历史记录。")
        for i, code in enumerate(_universe(spec)):
            types = record.info["inputs"][i]
            dtypes = {key: dtype for key, dtype in types.items()
                      if dtype in ("float64", "int64", "str", "object", "string")}
            frames[code] = pd.read_csv(
                BytesIO(source.read(f"inputs/{i}.csv")), index_col="date",
                parse_dates=["date"], float_precision="round_trip", dtype=dtypes,
            )
    # 国债模式保留原回测的实际边界和两只标的交易日并集，不随本地行情延长而改动。
    start, end = spec.start, spec.end
    if spec.params.get("idle_bond"):
        start, end = record.info["start"], record.info["end"]
    sample = prepare_sample(DailySnapshot(None, frames), spec.trading_codes, spec.benchmark,
                            start, end, warmup=spec.warmup, common_start=spec.common_start)
    return Sample(sample.source, sample.sessions, (*sample.notes, "使用历史记录中保存的行情快照。"))


def save(filename: str, content: bytes, root: Path | None = None) -> Path:
    root = root if root is not None else ROOT
    root.mkdir(parents=True, exist_ok=True)
    target = root / Path(filename).name
    tmp = NamedTemporaryFile(dir=root, delete=False)
    temp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(content)
        temp_path.replace(target)
    finally:
        temp_path.unlink(missing_ok=True)
    return target


@dataclass(frozen=True)
class ScanRecord:
    path: Path
    info: dict
    result: sweep.SweepResult


def save_scan(result: sweep.SweepResult, metric: str, root: Path | None = None) -> Path:
    """每次扫描只保存一张网格。非有限指标在 JSON 中以缺失值表示。"""
    cells = []
    for cell in result.cells:
        row = asdict(cell.outcome)
        row["metrics"] = {key: value for key, value in row["metrics"].items()
                          if value is not None and math.isfinite(value)}
        cells.append(row)
    payload = {
        "version": 1, "spec": result.base.to_payload(),
        "axes": [{"key": axis.key, "values": list(axis.values)} for axis in result.axes],
        "cells": cells,
    }
    digest = sha256(canonical_json(payload).encode()).hexdigest()[:24]
    payload.update(created=datetime.now(timezone.utc).isoformat(), metric=metric,
                   names=_names(result.base))
    return save(f"{digest}.json", canonical_json(payload).encode(), (root or ROOT) / "scans")


def _read_scan(path: Path) -> ScanRecord:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["version"] != 1 or data["metric"] not in {m.key for m in sweep.HEAT_METRICS}:
        raise ConfigError("扫描版本或指标不兼容。")
    base = RunSpec.from_payload(data["spec"])
    _preflight(base)
    options = {item.key: item for item in sweep.axis_specs(base.strategy)}
    axes = []
    for item in data["axes"]:
        option = options[item["key"]]
        values = item["values"]
        if not isinstance(values, list) or not 1 <= len(values) <= sweep.MAX_CELLS:
            raise ConfigError("扫描轴取值数量异常。")
        raw = ", ".join(map(str, values)) if option.numeric else values
        axis, error = sweep.axis_from_input(option, raw)
        if error or axis is None or axis.values != tuple(values) or (
            not option.numeric and any(v not in option.choices for v in values)
        ):
            raise ConfigError("扫描轴已不兼容。")
        axes.append(axis)
    specs = sweep.expand(base, axes)
    outcomes = data.pop("cells")
    cells = []
    for i, (spec, raw) in enumerate(zip(specs, outcomes, strict=True)):
        outcome = sweep.CellOutcome(**raw)
        if not isinstance(outcome.ok, bool) or not all(
            math.isfinite(v) for v in outcome.metrics.values()
        ):
            raise ConfigError("扫描单元数据异常。")
        row, col = divmod(i, len(axes[1].values))
        cells.append(sweep.Cell(row, col, spec, outcome))
    return ScanRecord(path, data, sweep.SweepResult(base, tuple(axes), tuple(cells)))


def _read_experiment(path: Path) -> Record:
    with ZipFile(path) as archive:
        info = json.loads(archive.read("experiment.json"))
        if not isinstance(info, dict) or not all(key in info for key in (
            "spec", "plan", "run_id", "created", "start", "end", "return",
            "drawdown", "costs", "fills", "checks_failed"
        )):
            raise ValueError("缺少实验信息")
        spec = RunSpec.from_payload(info["spec"])
        _preflight(spec)
        archive.getinfo("daily.csv")
        if not isinstance(info["run_id"], str):
            raise ValueError("缺少实验标识")
        if not isinstance(info["checks_failed"], list) or not all(
            isinstance(name, str) for name in info["checks_failed"]
        ):
            raise ValueError("无效的检查记录")
        if info["plan"] is not None:
            WalkForward(**info["plan"])
            if spec.strategy not in presets.VALIDATION_STRATEGIES or spec.fill != "next_open":
                raise ValueError("不支持的验证配置")
            if spec.params["cycle"] not in ("daily", "weekly", "monthly"):
                raise ValueError("无效的验证周期")
            if spec.strategy != "momentum":
                if (type(spec.params["target_vol_pct"]) is not int or
                        not 1 <= spec.params["target_vol_pct"] <= 100 or
                        not isinstance(spec.params["market_filter"], bool)):
                    raise ValueError("动态仓位配置无效")
            elif not isinstance(spec.params["hold_cash_when_negative"], bool):
                raise ValueError("缺少验证参数")
        info["spec"] = spec.to_payload()
        for field in ("return", "drawdown", "costs"):
            info[field] = float(info[field])
        if "inputs" in info and len(info["inputs"]) != len(_universe(spec)):
            raise ValueError("行情份数与配置不一致")
    return Record(path, info)


@lru_cache(maxsize=512)
def _read_entry(path: Path, mtime_ns: int, size: int) -> Record | ScanRecord:
    """文件变动时重新解析。只缓存目录元数据和小型网格，不读取日线与成交明细。"""
    entry = _read_scan(path) if path.suffix == ".json" else _read_experiment(path)
    info = entry.info
    datetime.fromisoformat(info["created"]).astimezone()
    if not isinstance(info.get("names", {}), dict) or not all(
        isinstance(name, str) for name in info.get("names", {}).values()
    ):
        raise ValueError("标的名称无效")
    spec = info["spec"]
    if (spec["strategy"] not in presets.STRATEGY_LABELS or spec["strategy"] == presets.ALLOCATION_STRATEGY
            or not isinstance(spec["params"], dict)):
        raise ValueError("策略配置无效")
    params = spec["params"]
    if spec["strategy"] == "managed_momentum":
        cap = params.get("weak_cap_pct", 0)
        if type(cap) is not int or not 0 <= cap <= 75:
            raise ValueError("弱市仓位上限无效")
    if "cycle" in params and params["cycle"] not in CYCLE_CHOICES.values():
        raise ValueError("调仓周期无效")
    weights = params.get("weights")
    if weights is not None and (
        not isinstance(weights, (list, dict)) or len(weights) != len(spec["codes"])
        or isinstance(weights, dict) and set(weights) != set(spec["codes"])
    ):
        raise ValueError("配置与标的数量不一致")
    return entry


def history(root: Path | None = None, *, include_scans: bool = False
            ) -> tuple[list[Record | ScanRecord], int]:
    """实验对比只接受有净值的 ZIP，侧栏另列出保存的参数扫描。"""
    root = root if root is not None else ROOT
    paths = list(root.glob("*.zip"))
    if include_scans:
        paths.extend((root / "scans").glob("*.json"))
    records, skipped = [], 0
    for path in paths:
        try:
            stat = path.stat()
            records.append(_read_entry(path, stat.st_mtime_ns, stat.st_size))
        except (BadZipFile, KeyError, TypeError, ValueError, OSError, AttributeError,
                OverflowError, QuantError):
            skipped += 1
    return sorted(records, key=lambda r: r.info["created"], reverse=True), skipped


def compare(records: list[Record]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """只在共同交易日重新定基，起点为共同首日收盘。"""
    if not records:
        raise ConfigError("请选择需要比较的实验。")
    navs = pd.concat([r.nav().rename(r.path.stem) for r in records], axis=1,
                     join="inner").dropna().sort_index()
    if len(navs) < 2:
        raise ConfigError("所选实验没有足够的共同交易日。")
    curves = navs / navs.iloc[0]
    stats = {}
    for record in records:
        name = record.path.stem
        stats[name] = all_metrics(curves[name], rf=record.info["spec"]["rf"])
    return curves, pd.DataFrame.from_dict(stats, orient="index")
