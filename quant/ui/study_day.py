"""收盘研究批处理。默认离线打印，指定 --save 才创建文件。"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime

from .. import research
from ..data import treasury
from ..exceptions import DataError
from ..report.environment import brief, bundle
from . import archive, close_day, presets, runner


def local_study(snapshot, root, *, cash, end, length):
    try:
        bond = treasury.local_bars(root)
    except close_day.ERRORS as exc:
        study = research.study(snapshot, presets.ASSET_DEFAULT_WEIGHTS, cash=cash,
                               end=end, length=length)
        return replace(study, defence_note=f"国债行情不可用。{exc}")
    return research.study(snapshot, presets.ASSET_DEFAULT_WEIGHTS, cash=cash,
                          end=end, length=length, bond=bond)


def run(*, cash=100_000., end=None, length=None, save=False):
    snapshot = close_day.latest()
    if snapshot is None:
        raise DataError("没有本地收盘快照，请在总览更新收盘数据。")
    study = local_study(snapshot, runner.DEFAULT_CACHE_ROOT, cash=cash, end=end, length=length)
    report = brief(study)
    print(report)
    if save:
        package = bundle(study)
        day = study.environment.daily.index[-1]
        folder = archive.ROOT.parent / "environment" / f"{day:%Y-%m-%d}_{datetime.now():%Y%m%d%H%M%S%f}"
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "研究简报.md").write_text(report, encoding="utf-8")
        (folder / "研究包.zip").write_bytes(package)
        print(f"已保存至 {folder}")
        return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="读取最新收盘快照，离线比较策略与防御资产。")
    parser.add_argument("--cash", type=float, default=100_000., help="每组期初现金（元）")
    parser.add_argument("--end", help="观察截止交易日 YYYY-MM-DD")
    parser.add_argument("--length", type=int, help="连续交易日数，默认使用全部可用窗口")
    parser.add_argument("--save", action="store_true", help="将简报和研究包另存到 outputs/environment")
    try:
        run(**vars(parser.parse_args()))
    except close_day.ERRORS as exc:
        parser.exit(1, f"研究未完成。{exc}\n")
