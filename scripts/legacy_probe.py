"""勘察旧实现的**实际**行为，把静态分析的结论换成可复现的实验。

为什么需要这个脚本：方案里对旧代码的缺陷判断，有一部分是**读代码读出来的**。
读出来的结论必须能被跑出来的事实检验——否则"新旧不一致"到底是"我们修好了"
还是"我们把别的地方改坏了"，就永远说不清。这个脚本只做一件事：
在不修改 `lib/` 的前提下，用一个确定性的假 API 把旧策略跑起来，看它到底做了什么。

它同时是 `docs/semantics.md` 里那些断言的**证据来源**——文档里的每一句
"旧实现是 X"，都能在这里找到对应的打印。

用法：

    python scripts/legacy_probe.py

本脚本**不导入 `quant`**，只观察 `lib/`。缺的第三方依赖一律用空壳顶上，
因为这里要的不是真数据，而是旧代码在数据确定时的行为。
"""

from __future__ import annotations

import contextlib
import io
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# --------------------------------------------------------------------- 空壳依赖

def _stub(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    sys.modules.setdefault(name, module)
    return sys.modules[name]


def install_stubs() -> None:
    """为旧代码补齐它需要、但本机不装也不影响行为观察的依赖。"""
    for name in ("requests", "qstock", "tenacity"):
        _stub(name)
    tenacity = sys.modules["tenacity"]
    tenacity.retry = lambda *a, **k: (lambda fn: fn)
    tenacity.stop_after_attempt = lambda *a, **k: None
    tenacity.wait_fixed = lambda *a, **k: None
    # qstock 只在 API.__init__ 里被引用，任何属性都返回空操作即可。
    sys.modules["qstock"].__getattr__ = lambda _name: (lambda *a, **k: None)

    # matplotlib 会探测 IPython 来猜是不是在 notebook 里，接口要凑齐。
    ipython = types.ModuleType("IPython")
    ipython.get_ipython = lambda: None
    ipython.version_info = (8, 0, 0)
    ipython.embed = lambda *a, **k: None
    sys.modules["IPython"] = ipython

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.savefig = lambda *a, **k: None       # 不落盘：这里只要数字，不要产物


# --------------------------------------------------------------------- 假数据

SESSIONS = pd.bdate_range("2020-01-01", periods=250)


def _prices(seed: int, base: float, mu: float = 0.0006, sigma: float = 0.01) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return base * np.exp(np.cumsum(rng.normal(mu, sigma, len(SESSIONS))))


SERIES = {
    "沪深300ETF": _prices(11, 4.0),
    "纳指科技ETF": _prices(12, 1.5),
    "黄金ETF基金": _prices(13, 6.0),
}


def make_api():
    """确定性假 API。只实现旧代码真正调用到的 `get_data`。

    开盘价取"昨收加一个隔夜跳空"，不能让它等于收盘价：旧代码有两个分支用
    `get_yield(open, close)` 算当日收益，开收盘相等会把收益恒算成 0，
    于是观察到的"策略从不赚钱"会是我的假数据的锅，而不是旧代码的。
    """

    class FakeAPI:
        def get_data(self, code=None, start=None, end=None, **kwargs):
            key = code[0] if isinstance(code, (list, tuple)) else code
            close = SERIES.get(key)
            if close is None:
                raise KeyError(f"假 API 没有 {key!r}，现有：{list(SERIES)}")
            prev = np.concatenate([[close[0]], close[:-1]])
            rng = np.random.default_rng(abs(hash(key)) % 2**31)
            open_ = prev * (1.0 + rng.normal(0.0, 0.004, len(close)))
            return pd.DataFrame(
                {"open": open_, "high": np.maximum(open_, close),
                 "low": np.minimum(open_, close), "close": close,
                 "volume": 1000.0},
                index=SESSIONS,
            )

    return FakeAPI()


def capture(fn, *args, **kwargs) -> tuple[str, BaseException | None]:
    """跑一段会疯狂 print 的旧代码，把输出和异常一起收回来。"""
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            fn(*args, **kwargs)
    except BaseException as exc:                 # noqa: BLE001 — 就是要抓全部
        return buffer.getvalue(), exc
    return buffer.getvalue(), None


# --------------------------------------------------------------------- 勘察项

def probe_diversification() -> None:
    from lib.core.diversification import Diversification

    print("=" * 72)
    print("旧 Diversification.run：六种 cycle 的实际总收益率")
    print("=" * 72)
    for label, series in SERIES.items():
        move = series[-1] / series[0] - 1
        print(f"  {label:<14} 区间内标的自身涨幅 {move:+8.2%}")
    print()

    codes = ["沪深300ETF", "纳指科技ETF", "黄金ETF基金"]
    results: dict[str, str] = {}
    print(f"  {'cycle':<14}{'旧实现报出的总收益率':>22}")
    for cycle in (None, "daily", "weekly", "monthly", "half-yearly", "yearly"):
        strategy = Diversification(
            init_money=1_000_000, code_list=codes,
            percent_list=[0.4, 0.3, 0.3], cycle=cycle, api=make_api(),
        )
        out, exc = capture(strategy.run, "2020-01-01", str(SESSIONS[-1].date()))
        if exc is not None:
            results[str(cycle)] = f"抛异常 {type(exc).__name__}: {exc}"
        else:
            line = next((l for l in out.splitlines() if "总收益率" in l), "")
            results[str(cycle)] = line.split(":")[-1].strip()
        print(f"  {str(cycle):<14}{results[str(cycle)]:>22}")

    print()
    print("  读法：")
    print("    * 'daily' 恒为 0.00% —— 每天调仓时 code_money 被重置成 total*pct，")
    print("      收益分支永远走不到，仓位价值从不随价格变动。")
    print("    * 'yearly' 与 None 完全一致 —— 1 月 1 日必然休市，调仓从未触发，")
    print("      退化成买入持有。这正是方案里的缺陷 ③。")
    print("    * 其余周期的数字没有策略含义，只反映'1 号/周一恰好开市'的概率。")
    print()


HOLDING_RE = __import__("re").compile(
    r"^(\d{4}-\d{2}-\d{2}) holding (.+?), today yield: ([\-\d.]+)%"
)


def _parse_holdings(out: str) -> dict[str, str]:
    """从旧代码的逐日打印里抠出"当天持有哪只"。

    同一天会按 `for code, df in data.items()` 打印多行，**最后一行**才是
    那一天结束时 `current_code` 的值。
    """
    held: dict[str, str] = {}
    for line in out.splitlines():
        match = HOLDING_RE.match(line)
        if match:
            held[match.group(1)] = match.group(2)
    return held


def _true_momentum_leader(days: int) -> dict[str, str | None]:
    """正确语义下的动量第一名，逐日手算。一天一个 for 循环，故意写得很笨。"""
    leaders: dict[str, str | None] = {}
    for position, day in enumerate(SESSIONS):
        if position < days:
            leaders[day.strftime("%Y-%m-%d")] = None
            continue
        scores = {
            code: close[position] / close[position - days] - 1.0
            for code, close in SERIES.items()
        }
        best = max(scores, key=lambda k: scores[k])
        leaders[day.strftime("%Y-%m-%d")] = best if scores[best] > 0 else None
    return leaders


def probe_momentum_backtest() -> None:
    from lib.core.momentum_strategy import MomentumStrategy

    print("=" * 72)
    print("旧 MomentumStrategy.backtest")
    print("=" * 72)

    codes = ["沪深300ETF", "纳指科技ETF", "黄金ETF基金"]
    days = 20
    strategy = MomentumStrategy(codes, days, make_api())
    out, exc = capture(strategy.backtest, 1_000_000.0,
                       "2020-01-01", str(SESSIONS[-1].date()))

    if exc is not None:
        print(f"  能否跑完：抛异常 {type(exc).__name__}: {exc}")
        print()
        return

    accum = [l for l in out.splitlines() if "Monmentum accum yield" in l]
    print(f"  能否跑完：跑完了，末行 -> {accum[-1] if accum else '（无）'}")

    held = _parse_holdings(out)
    truth = _true_momentum_leader(days)
    comparable = [d for d in held if truth.get(d) is not None]
    agree = [d for d in comparable if held[d] == truth[d]]

    print()
    print("  缺陷 ②：选出来的到底是不是动量第一名？")
    print(f"    可比交易日数（正确语义下确实有正动量标的）：{len(comparable)}")
    print(f"    旧实现与正确的动量第一名一致：{len(agree)} "
          f"({len(agree) / len(comparable):.1%})" if comparable else "    无可比日")
    print(f"    code_list 里排在最后的是 {codes[-1]!r}")
    last_code_hits = sum(1 for d in comparable if held[d] == codes[-1])
    print(f"    旧实现选中 {codes[-1]!r} 的交易日：{last_code_hits} "
          f"({last_code_hits / len(comparable):.1%})" if comparable else "")
    print()
    print("  读法：`monmentum_rates = {}` 写在 `for code, df in data.items()`")
    print("  **循环体内**，每只标的都清空一次，于是排序字典里永远只有一个元素——")
    print("  `sorted(...)[0]` 就是当前遍历到的那只。selected_code 因此退化为")
    print("  '迭代顺序里最后一只动量为正的标的'，与'选动量第一名'无关。")
    print()

    # 缺陷 ① 的静态判断是"'2020-01-02' not in df.index 恒为 True"。
    # 这条与本机 pandas 的实际行为不符，单独验一下，免得把它写进文档。
    frame = pd.DataFrame({"close": SERIES["沪深300ETF"]}, index=SESSIONS)
    probe = SESSIONS[3].strftime("%Y-%m-%d")
    print("  附：方案里缺陷 ① 的依据（字符串 in DatetimeIndex）在本机的实测")
    print(f"    pandas {pd.__version__}：{probe!r} in df.index -> {probe in frame.index}")
    print("    也就是说，本机 pandas 会把字符串解析后正确比对，")
    print("    '恒为 True 于是 NameError' 这一条**在本环境复现不出来**。")
    print()


def main() -> int:
    install_stubs()
    probe_diversification()
    probe_momentum_backtest()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
