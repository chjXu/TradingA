"""代码 ↔ 名称 映射表：本机自用的一张 CSV，让界面能**按名字**选标的。

## 为什么要有它

真实行情**取数**只认 6 位代码，而代码记不住——"600519 是贵州茅台"这件事
没人记得住五千个。腾讯的 suggest 接口本身就能按名字查
（`sources/web_source.search_instruments`，本机实测可用），所以"名字 → 代码"
不依赖这张表也能做。表解决的是另外两件事：

1. **不必每次联网**。suggest 是一次网络往返；而"我这几只标的分别叫什么"
   是**每次渲染都要问**的问题，每渲染一次就联网一次是不能接受的。
2. **断网也能显示名称**。浏览页标题、代码框旁边那行小字，不该因为断网
   而退成一串数字。

## 数据从哪来

`HttpQuoteSource.list_symbols()`（新浪的整市场列表接口，本机实测可用）
一次拉全市场，见界面上的「刷新名称表」。表里每一行都是这么来的，**不是猜的**：
查不到就查不到，不拿拼音或缩写凑一个像名字的东西上去——那正是本项目一路在防的
"把猜测写成事实"。

## 表长什么样

UTF-8 **带 BOM**（`utf-8-sig`）。这份表是给人看的，用户会拿 Excel 打开它；
不带 BOM 时中文在 Excel 里是一片乱码。首行是注释，记"表建到哪一天"——
**这件事必须落在文件里，不能靠 mtime**：复制、解压、checkout 都会改 mtime，
而"表是哪天的"决定它有多可信（改名 / ST / 新股 / 退市都会漂）。

## 失效

表**只增不删**：`add()` 用新名字覆盖旧名字（改名了就该覆盖），但没有任何
自动过期机制。所以它**可能陈旧**，界面上必须把 `as_of` 显示出来，而不是
假装它是权威。
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ..exceptions import QuantError
from .cache import DEFAULT_CACHE_ROOT
from .sources.web_source import is_quote_code

__all__ = [
    "DEFAULT_NAMES_PATH",
    "NameRow",
    "NameTable",
    "Resolution",
    "default_table",
    "reload_table",
    "resolve",
]

#: 表落在缓存目录的**上一层**：`data/cache/bars` 是行情，`data/cache/names.csv`
#: 是名称。放一起是因为两者的失效逻辑相同（都只在本机有效、都不进版本控制），
#: 而 `data/` 被 `.gitignore` 的 `/data/` 挡住，所以这份 CSV 不会进仓库。
DEFAULT_NAMES_PATH = DEFAULT_CACHE_ROOT.parent / "names.csv"

#: 一句话召回多少条候选就停。名字搜索是给人挑的，超过这个数再列也没人看。
DEFAULT_LIMIT = 8

#: 首行注释的前缀。用它记 `as_of`——CSV 没有别的地方能放"整表的元数据"，
#: 而多一个 `.meta.json` 就多一份可能对不上的东西。
_AS_OF_PREFIX = "# as_of="

_HEADER = ("code", "name", "market")


@dataclass(frozen=True)
class NameRow:
    """表里的一行。`market` 是 `SH` / `SZ` / `BJ`，只用来显示。"""

    code: str
    name: str
    market: str = ""

    @property
    def label(self) -> str:
        """界面上那一行。**代码在前**——用户最终要填的就是它。"""
        return f"{self.code} · {self.name}"


class NameTable:
    """代码 → 名称的映射，带盘上持久化。

    ★ 查找顺序是**精确在前、模糊在后**（`codes_for`），因为两种输入要的东西
    不一样：敲 `600519` 的人要的是"就是它"，敲 `茅台` 的人要的是"哪几只有
    茅台两个字"。把模糊匹配排前面会让精确输入也返回一堆候选。
    """

    def __init__(self, rows=(), *, path: Path | str | None = None,
                 as_of: str | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_NAMES_PATH
        #: 表建到哪一天（`YYYY-MM-DD`）。空表 / 手写的表可以是 `None`。
        self.as_of = as_of
        self._by_code: dict[str, NameRow] = {}
        self._by_name: dict[str, list[str]] = {}
        for row in rows:
            self._put(row)

    # ------------------------------------------------------------ 读

    @classmethod
    def load(cls, path: Path | str | None = None) -> "NameTable":
        """从盘上读。**读不动就当空表**——和 `DiskBarCache` 一个政策。

        这张表是**加速用的**，不是唯一副本：丢一张空表只会让下一次查询
        多走一次 suggest，不该让界面崩掉。所以文件缺了、坏了、编码不对，
        一律退回空表，而不是抛。
        """
        target = Path(path) if path is not None else DEFAULT_NAMES_PATH
        if not target.is_file():
            return cls(path=target)
        try:
            text = target.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            return cls(path=target)

        as_of: str | None = None
        lines = text.splitlines()
        if lines and lines[0].startswith(_AS_OF_PREFIX):
            as_of = lines[0][len(_AS_OF_PREFIX):].strip() or None
            lines = lines[1:]

        rows = []
        try:
            for raw in csv.DictReader(io.StringIO("\n".join(lines))):
                code = (raw.get("code") or "").strip()
                name = (raw.get("name") or "").strip()
                if code and name:
                    rows.append(NameRow(code, name, (raw.get("market") or "").strip()))
        except (csv.Error, TypeError, AttributeError):
            return cls(path=target)
        # ★ `as_of` 只在**真的读到了行**时才算数：一个只剩注释的残缺文件
        #   声称"表建到 2026-09-13"，比空表更坏——空表会被当成"没有表"，
        #   而它会让人以为有。
        return cls(rows, path=target, as_of=as_of if rows else None)

    # ------------------------------------------------------------ 写

    def save(self) -> None:
        """落盘。**写不进去也不抛**——理由同 `_store`：只读盘、没权限不该
        让一次按名字选标的的操作失败，代价只是这次没记住。"""
        buffer = io.StringIO()
        stamp = self.as_of or date.today().isoformat()
        buffer.write(f"{_AS_OF_PREFIX}{stamp}\n")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(_HEADER)
        for row in sorted(self._by_code.values(), key=lambda r: r.code):
            writer.writerow([row.code, row.name, row.market])
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # ★ `utf-8-sig` 而不是 `utf-8`：Excel 不认没有 BOM 的 UTF-8，
            #   打开会是一片乱码——而这份表就是给人在 Excel 里看的。
            self.path.write_text(buffer.getvalue(), encoding="utf-8-sig")
        except OSError:
            return
        self.as_of = stamp

    def update(self, rows) -> int:
        """并入一批行，返回**真正新增/改动**的条数。`as_of` 跟着拨到今天。"""
        changed = 0
        for row in rows:
            if self._put(row):
                changed += 1
        if changed:
            self.as_of = date.today().isoformat()
        return changed

    def _put(self, row: NameRow) -> bool:
        if not row.code or not row.name:
            return False
        old = self._by_code.get(row.code)
        if old == row:
            return False
        if old is not None and old.name != row.name:
            # 改名了（ST / 更名 / 简称调整）：旧名字要从反查表里摘掉，
            # 否则 `codes_for("老名字")` 会一直命中一个已经不叫这个名字的代码。
            self._unindex(old)
        self._by_code[row.code] = row
        codes = self._by_name.setdefault(row.name, [])
        if row.code not in codes:
            codes.append(row.code)
        return True

    def _unindex(self, row: NameRow) -> None:
        codes = self._by_name.get(row.name)
        if not codes:
            return
        if row.code in codes:
            codes.remove(row.code)
        if not codes:
            del self._by_name[row.name]

    # ------------------------------------------------------------ 查

    def __len__(self) -> int:
        return len(self._by_code)

    def symbols(self) -> tuple[NameRow, ...]:
        """返回名称表中稳定排序的标的，用于构造分类下拉选项。"""
        return tuple(sorted(
            self._by_code.values(),
            key=lambda row: (row.name, row.market, row.code),
        ))

    def __contains__(self, code: object) -> bool:
        return str(code) in self._by_code

    def name_of(self, code: str) -> str | None:
        row = self._by_code.get(str(code))
        return row.name if row else None

    def label(self, code: str) -> str:
        """`600519 贵州茅台`；表里没有就只给代码（**不编名字**）。"""
        name = self.name_of(code)
        return f"{code} {name}" if name else str(code)

    def codes_for(self, query: str, *, limit: int = DEFAULT_LIMIT) -> list[NameRow]:
        """按代码或名字查，精确在前、模糊在后。"""
        q = query.strip()
        if not q:
            return []
        out: dict[str, NameRow] = {}
        exact = self._by_code.get(q)
        if exact is not None:
            out[q] = exact
        for code in self._by_name.get(q, ()):          # 名字一模一样
            out.setdefault(code, self._by_code[code])
        if len(out) < limit:
            for code, row in self._by_code.items():
                if code in out:
                    continue
                if q in row.name or code.startswith(q):
                    out[code] = row
                if len(out) >= limit:
                    break
        return list(out.values())[:limit]


@dataclass(frozen=True)
class Resolution:
    """一次「用户敲的东西 → 代码」的结果。

    `kind` 三态，缺一不可：

    * `"code"`——唯一确定，`code` 是那个代码；
    * `"candidates"`——**有多个**，`hits` 是候选。绝不替用户挑（`沪深300ETF`
      对应四只：510300 / 510310 / 159919 / 510330）；
    * `"miss"`——没有。`note` 里可能有原因（比如搜索通道不通），也可能没有
      （就是没这只）。
    """

    query: str
    kind: str
    code: str | None = None
    hits: tuple[NameRow, ...] = ()
    note: str | None = None


def resolve(query: str, *, table: NameTable | None = None,
            search=None, limit: int = DEFAULT_LIMIT) -> Resolution:
    """用户敲的一项 → 代码 / 候选 / 没有。

    ★ 顺序是**先表后网**，两层理由：表是离线且瞬时的；而且表里的名字是
    上一次联网学到的，比再问一次更省事。表里没有才走 suggest。

    ★ 走 suggest 命中**唯一**一只时，顺手写回表里——这张表就是这么越用越全的。
    写回是尽力而为（`save()` 自己吞 OSError），失败不影响这次解析。
    """
    q = query.strip()
    if not q:
        return Resolution(q, "miss")
    if is_quote_code(q):
        # 已经是代码了：不查、不联网。★ 这里**不**顺手补名字——那会让
        # "填了一个代码"变成一次网络往返，而用户此刻要的是回测，不是名称。
        return Resolution(q, "code", code=q)

    table = default_table() if table is None else table
    rows = table.codes_for(q, limit=limit)
    if len(rows) == 1:
        return Resolution(q, "code", code=rows[0].code)
    if len(rows) > 1:
        return Resolution(q, "candidates", hits=tuple(rows))

    note: str | None = None
    if search is None:
        # ★ 延迟 import：`search_instruments` 是**联网**那条路，而本模块的
        #   大半功能（读表、查名、显示）都该在断网时照常工作。
        from .sources.web_source import search_instruments
        search = search_instruments
    try:
        found = list(search(q))
    except QuantError as exc:
        return Resolution(q, "miss", note=f"搜索通道不通（{exc}）")
    except Exception as exc:                      # noqa: BLE001 —— 通道千奇百怪
        return Resolution(q, "miss", note=f"搜索失败（{type(exc).__name__}: {exc}）")

    hits = tuple(NameRow(h.code, h.name, h.market) for h in found[:limit])
    if not hits:
        return Resolution(q, "miss")
    if len(found) > 1:
        # 多只：先把**都**记进表（这是白捡的名字），但让用户挑。
        _remember(table, found)
        return Resolution(q, "candidates", hits=hits)
    _remember(table, found)
    return Resolution(q, "code", code=hits[0].code)


def _remember(table: NameTable, hits) -> None:
    """把搜索命中的名字记进表。失败无所谓——下次再搜一遍就是了。"""
    rows = [h if isinstance(h, NameRow) else NameRow(h.code, h.name, h.market)
            for h in hits]
    if table.update(rows):
        table.save()


_TABLE: NameTable | None = None


def default_table() -> NameTable:
    """进程内共用的一份表（界面每次重跑都会来问它，不能每次重读盘）。"""
    global _TABLE
    if _TABLE is None:
        _TABLE = NameTable.load()
    return _TABLE


def reload_table() -> NameTable:
    """丢掉缓存的那份，重新从盘上读。刷新完名称表之后要用它。"""
    global _TABLE
    _TABLE = NameTable.load()
    return _TABLE
