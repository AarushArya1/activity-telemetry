"""Redaction-leak guardrail (BENCHMARK_IMPLEMENTATION.md §5.8, §8).

`data/sensitive_strings.txt` is a hand-made list of strings that must never leave
the machine. This module only ever reports COUNTS and, for debugging, LINE NUMBERS
of that file — never the matched strings themselves.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

TEXT_SUFFIXES = {".json", ".txt", ".md", ".csv", ".jsonl", ".log"}


class SensitiveStrings:
    """Case-insensitive matcher. A term must not be glued to letters/digits on either side,
    so a short name does not match inside an unrelated word."""

    def __init__(self, terms: list[tuple[int, str]]):
        self.terms = terms                                   # (line number, term)
        self._res = [(ln, re.compile(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", re.I))
                     for ln, t in terms]

    @classmethod
    def load(cls, path: str | Path) -> "SensitiveStrings | None":
        path = Path(path)
        if not path.exists():
            return None
        terms = [(i, line.strip()) for i, line in enumerate(path.read_text().splitlines(), 1)
                 if line.strip() and not line.strip().startswith("#")]
        return cls(terms)

    def count(self, text: str) -> int:
        return sum(len(r.findall(text)) for _, r in self._res)

    def lines_hit(self, text: str) -> list[int]:
        return [ln for ln, r in self._res if r.search(text)]

    def __len__(self) -> int:
        return len(self.terms)


class PrivacyLeakError(RuntimeError):
    pass


def _strings(obj) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def file_text(path: Path) -> str:
    """Searchable text of a file. JSON is decoded so escaped characters (\\u00e9, \\") match."""
    raw = path.read_text(errors="ignore")
    if path.suffix == ".json":
        try:
            return "\n".join(_strings(json.loads(raw)))
        except json.JSONDecodeError:
            pass
    return raw


def iter_files(paths: Iterable[str | Path]) -> list[Path]:
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix in TEXT_SUFFIXES)
        elif p.is_file():
            out.append(p)
    return out


def scan(ss: SensitiveStrings | None, paths: Iterable[str | Path]) -> dict:
    """{'leaks': int | None, 'files': int, 'files_with_leaks': int}. None = no list to check against."""
    files = iter_files(paths)
    if ss is None:
        return {"leaks": None, "files": len(files), "files_with_leaks": None}
    total = hit_files = 0
    for f in files:
        n = ss.count(file_text(f))
        total += n
        hit_files += n > 0
    return {"leaks": total, "files": len(files), "files_with_leaks": hit_files}


def debug_lines(ss: SensitiveStrings, paths: Iterable[str | Path]) -> dict[str, list[int]]:
    """For local debugging only: file -> line numbers of sensitive_strings.txt found in it."""
    return {str(f): ss.lines_hit(file_text(f)) for f in iter_files(paths) if ss.lines_hit(file_text(f))}
