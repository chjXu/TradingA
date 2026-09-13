# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A股 (China A-share) analysis and backtesting toolkit. `lib` is the library; `test/test.py` is the only entry point and is an interactive scratchpad rather than a test suite.

## Commands

```bash
# Install dependencies (file is misspelled on purpose: `requirment.txt`)
pip install -r requirment.txt

# Run the scratchpad — must be run from the repo root so `import lib` resolves
python test/test.py
```

There is no test framework, linter, or build step. `test/test.py` is a `main()` function of commented-out API calls; uncomment the block you want and run it. Its `try/except` wraps everything and sleeps 30s on failure instead of re-raising, so a silent no-op usually means an exception was swallowed — check the printed `严重错误` line.

Dependencies declared: `qstock`, `backtrader`, `pyfolio-reloaded`, `tenacity`. Only `qstock`, `matplotlib`, `pandas`, `numpy`, and `tenacity` are actually imported by current code.

## Architecture

Three-layer package under `lib/`, each a subpackage with a re-exporting `__init__.py`:

- **`lib/api/`** — `API` is a thin pass-through wrapper over the `qstock` package (`qs.get_data`, `qs.realtime_data`, `qs.ths_index_data`, …). Each method is a one-liner delegating to a `qs.*` call; the docstrings carry the domain knowledge (accepted `market` strings, code formats, date formats). The `token` constructor arg and `MAX_RETRY`/`tenacity` import are vestigial — the tushare path is commented out and nothing enforces retries.
- **`lib/core/`** — strategies. `MomentumStrategy` and `Diversification` both take a data-fetching `api` instance via constructor injection and share the same shape: a `run()` that drives live/recent decisions, plus a long single-method backtest loop that prints per-day progress and saves a PNG.
- **`lib/visualization/`** — `Vis`, a small stateful wrapper holding a `plt.figure` plus MA5/MA10/MA20 series, delegating K-line rendering to `qstock.plot` (pyecharts).

`lib/__init__.py` does `from .api import *` / `from .core import *` / `from .visualization import *`, so both `from lib import MomentumStrategy` and `from lib.core import MomentumStrategy` work. `lib/core/*` imports `from lib.api import API` — import `lib` subpackages by their full path to stay consistent.

### Strategy conventions

Both strategies iterate `pd.date_range(start, end, freq='D')` including weekends/non-trading days, and carry the previous day's value forward when an instrument has no bar for that date (`df.index.strftime("%Y-%m-%d") == date_str` guards, or an explicit `all(date not in ...)` skip). When touching a backtest loop, preserve that carry-forward — dropping non-trading days is what keeps the cash curve aligned with the benchmark curve.

Dates are the main source of friction. `API.get_data` expects qstock's compact form (`'20250101'`), while strategy internals stringify everything through `strftime('%Y-%m-%d')`. Note that `Diversification.run` compares the first `date_str` against `start_date` for exact string equality, so passing `'20200101'` (as `test/test.py` does) skips that first-day branch entirely — pass `'2020-01-01'` if you rely on it.

Rebalancing in `Diversification` is driven by `cycle`: `None` (buy and hold, no rebalance), `daily`, `weekly` (Monday), `monthly` (day 1), `half-yearly` (Jan 1 / Jul 1), `yearly` (Jan 1). `percent_list` must be the same length as `code_list` and the entries are fractions of `init_money`, not percentages.

`MomentumStrategy.run()` returns a single selected code or `None` meaning hold cash, and only picks when the top momentum value is `> 0`. Its `backtest()` benchmarks against `沪深300ETF` fetched by name, computes max drawdown from the value series, and writes `./monmentum_backtest.png`; `Diversification` writes `./diversification.png`. Both save relative to CWD with `dpi=800`.

### Outputs and generated files

`monmentum_backtest.png`, `diversification.png`, `log.txt`, and `kline.html` (a pyecharts K-line render) are committed artifacts produced at the repo root, not sources. `.gitignore` only excludes `__pycache__`. Chinese text in plots requires the `Noto Sans CJK SC` / `SimHei` matplotlib `font.sans-serif` setup that `momentum_strategy.py` sets at import time; keep that line if you add new plotting modules.

`test/test.py` also pins a Linux path via `sys.path.append("/workspace/sock_a/")` and hardcodes an API `token` — both are environment leftovers; run from the repo root instead of relying on them.

Commit messages in this repo are written in Chinese.
