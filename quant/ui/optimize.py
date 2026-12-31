"""命令行离线滚动验证。默认只打印，--save 单独保存研究包。"""
from __future__ import annotations

import argparse
from datetime import datetime

from .. import optimization as opt
from ..data import treasury
from ..data.optimization import extend_history
from ..exceptions import DataError
from ..report.optimization import brief, bundle
from . import archive, close_day, runner


def run(*, train=120, test=30, cash=100_000., end=None, cash_only=False, save=False):
    settings = opt.Settings(train, test, cash)
    snapshot = close_day.latest()
    if snapshot is None:
        raise DataError("请在工作台总览更新收盘快照。")
    root = runner.DEFAULT_CACHE_ROOT
    snapshot, note = extend_history(snapshot, root)
    bond = None if cash_only else treasury.local_bars(root)
    sample = opt.prepare(snapshot, bond=bond, end=end, notes=[note])
    result = opt.validate(sample, settings)
    report = brief(result)
    print(report)
    if save:
        package = bundle(result)
        folder = archive.ROOT.parent / "optimization" / (
            f"{sample.days[-1]:%Y-%m-%d}_{datetime.now():%Y%m%d%H%M%S%f}")
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "验证简报.md").write_text(report, encoding="utf-8")
        (folder / "验证包.zip").write_bytes(package)
        print(f"已保存至 {folder}")
        return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="五只 ETF 溢价与闲置现金配置的滚动验证。")
    parser.add_argument("--train", type=int, default=120, help="训练期交易日数")
    parser.add_argument("--test", type=int, default=30, help="每个验证窗的交易日数")
    parser.add_argument("--cash", type=float, default=100_000., help="每组期初现金（元）")
    parser.add_argument("--end", help="研究截止交易日 YYYY-MM-DD")
    parser.add_argument("--cash-only", action="store_true", help="仅检验溢价规则，不使用国债")
    parser.add_argument("--save", action="store_true", help="新建简报和研究包")
    try:
        run(**vars(parser.parse_args()))
    except close_day.ERRORS as exc:
        parser.exit(1, f"滚动验证未完成。{exc}\n")
