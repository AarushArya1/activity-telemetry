"""Parse and validate the task log (BENCHMARK_IMPLEMENTATION.md §3.3–3.4).

Ground truth for scoring only. Fails loudly: every problem found is collected and
raised together as one TaskLogError, so the spreadsheet can be fixed in one pass.

Nothing returned here may contain raw text in shareable outputs; step text is
used only for the (redacted) judge input and local debug files.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import pandas as pd

from workflow_recon.labels import LABEL_NAMES

_COLS = {
    "task id": "task_id", "id": "task_id", "date": "date", "label": "label",
    "start": "start", "end": "end", "minutes": "minutes", "steps": "steps",
    "apps / sites": "apps_sites", "apps/sites": "apps_sites",
    "repeat of (task id)": "repeat_of", "repeat of": "repeat_of",
    "interrupted?": "interrupted", "interrupted": "interrupted",
    "notes": "notes", "later correction": "later_correction",
}
_ID_RE = re.compile(r"\b([A-Z]+\d+)\b")
_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?\s*([ap])?\.?\s*m?\.?$", re.I)
_CORR_KEY_RE = re.compile(r"(?:^|[;\n])\s*(date|start|end|label|repeat of)\s*[:=]\s*", re.I)
_STEP_NUM_RE = re.compile(r"(?:^|(?<=\s))(\d{1,2})[.)]\s+")


class TaskLogError(ValueError):
    pass


@dataclass
class TrueTask:
    task_id: str
    set: str                       # "dev" | "test"
    label: str
    start: pd.Timestamp            # tz-aware UTC
    end: pd.Timestamp
    steps: list[str] = field(default_factory=list)
    repeat_of: str | None = None
    notes: str = ""
    corrected: bool = False

    @property
    def minutes(self) -> float:
        return (self.end - self.start).total_seconds() / 60


@dataclass
class FullBlock:
    start: pd.Timestamp
    end: pd.Timestamp
    task_ids: list[str]

    @property
    def hours(self) -> float:
        return (self.end - self.start).total_seconds() / 3600


@dataclass
class Workflow:
    root: str                      # first instance
    name: str
    members: list[str]             # ordered by start


@dataclass
class TaskLog:
    tasks: dict[str, TrueTask]
    blocks: list[FullBlock]
    workflows: list[Workflow]
    true_pairs: set[frozenset]
    continuation_pairs: set[frozenset]
    log: list[str]                 # what was corrected / dropped (IDs only)

    def ids(self, which: str = "all") -> list[str]:
        return [t for t, x in self.tasks.items() if which == "all" or x.set == which]


# ------------------------------------------------------------------ field parsers

def parse_date(s: str, default_year: int) -> pd.Timestamp:
    s = re.sub(r"^[A-Za-z]{3,9},?\s+(?=\d)", "", str(s).strip())   # "Wed 11/18" -> "11/18"
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?", s)
    if m:
        y = int(m.group(3)) if m.group(3) else default_year
        y = y + 2000 if y < 100 else y
        return pd.Timestamp(year=y, month=int(m.group(1)), day=int(m.group(2)))
    ts = pd.to_datetime(s, errors="raise")
    if ts.year == 1900:
        ts = ts.replace(year=default_year)
    return pd.Timestamp(ts).normalize()


def parse_time(s: str) -> pd.Timedelta:
    m = _TIME_RE.match(str(s).strip())
    if not m:
        raise ValueError(f"unparseable time {s!r}")
    h, mi, sec, ap = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0), (m.group(4) or "").lower()
    if ap:
        if not 1 <= h <= 12:
            raise ValueError(f"bad 12-hour time {s!r}")
        h = h % 12 + (12 if ap == "p" else 0)
    if h > 23 or mi > 59 or sec > 59:
        raise ValueError(f"time out of range {s!r}")
    return pd.Timedelta(hours=h, minutes=mi, seconds=sec)


def parse_steps(text: str) -> list[str]:
    """Split numbered steps ("1. ...\\n2. ..." or inline "1. ... 2. ...") into a clean list."""
    text = html.unescape(str(text or "")).replace("\r", "\n")
    if not text.strip():
        return []
    # accept only a run of numbers 1, 2, 3, ... so "v2. " or "5B." inside a step is not a split
    cuts, want = [], 1
    for m in _STEP_NUM_RE.finditer(text):
        if int(m.group(1)) == want:
            cuts.append((m.start(), m.end()))
            want += 1
    if not cuts:
        parts = [text]
    else:
        parts = [text[cuts[i][1]:(cuts[i + 1][0] if i + 1 < len(cuts) else len(text))] for i in range(len(cuts))]
    return [s for s in (_clean_md(p) for p in parts) if s]


def _clean_md(s: str) -> str:
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)              # [text](url) -> text
    s = re.sub(r"(\*\*|__|`)", "", s)
    s = re.sub(r"(?m)^\s*[-*•]\s+", "", s)                        # bullets
    s = re.sub(r"(?<!\w)[*_](\S.*?\S|\S)[*_](?!\w)", r"\1", s)    # *em* / _em_
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def parse_correction(text: str) -> dict[str, str]:
    """Structured correction, e.g. "End: 21:40; Label: Other". Free text is rejected."""
    text = str(text or "").strip()
    if not text:
        return {}
    keys = list(_CORR_KEY_RE.finditer(text))
    if not keys or text[:keys[0].start()].strip(" ;\n"):
        raise ValueError("Later correction must be 'Field: value' pairs separated by ';' "
                         "(fields: Date, Start, End, Label, Repeat of)")
    out = {}
    for i, m in enumerate(keys):
        val = text[m.end():(keys[i + 1].start() if i + 1 < len(keys) else len(text))]
        out[m.group(1).lower()] = val.strip(" ;\n")
    return out


def _first_id(s: str) -> str | None:
    m = _ID_RE.search(str(s or "").upper())
    return m.group(1) if m else None


def _norm_marker(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().upper()


# ------------------------------------------------------------------ main

def read_task_log_csv(path: str | Path) -> pd.DataFrame:
    return normalize_columns(pd.read_csv(path, dtype=str, keep_default_na=False))


def normalize_columns(raw: pd.DataFrame) -> pd.DataFrame:
    if "task_id" in raw.columns:
        return raw
    raw = raw.copy()
    raw.columns = [_COLS.get(c.strip().lower(), c.strip().lower().replace(" ", "_")) for c in raw.columns]
    missing = {"task_id", "date", "label", "start", "end"} - set(raw.columns)
    if missing:
        raise TaskLogError(f"task log is missing columns: {sorted(missing)}")
    for c in ("steps", "repeat_of", "notes", "later_correction"):
        if c not in raw.columns:
            raw[c] = ""
    return raw


def load_and_validate(path: str | Path, bcfg: dict) -> TaskLog:
    return validate(read_task_log_csv(path), bcfg)


def validate(raw: pd.DataFrame, bcfg: dict) -> TaskLog:
    raw = normalize_columns(raw)
    tz = bcfg["timezone"]
    dev, test = set(bcfg["dev_ids"]), set(bcfg["test_ids"])
    errors: list[str] = []
    log: list[str] = []
    tasks: dict[str, TrueTask] = {}
    raw_repeat: dict[str, str] = {}

    for i, r in raw.iterrows():
        tid = str(r["task_id"]).strip()
        if not tid:
            continue  # blank spreadsheet rows
        row = f"row {i + 2} ({tid})"
        if tid in tasks:
            errors.append(f"{row}: duplicate task id")
            continue
        if tid not in dev and tid not in test:
            errors.append(f"{row}: id is in neither dev_ids nor test_ids")
            continue
        fields = {"date": r["date"], "start": r["start"], "end": r["end"],
                  "label": r["label"], "repeat of": r["repeat_of"]}
        corrected = False
        try:
            corr = parse_correction(r["later_correction"])
        except ValueError as e:
            errors.append(f"{row}: {e}")
            corr = {}
        if corr:
            fields.update(corr)
            corrected = True
            log.append(f"{tid}: applied Later correction to {sorted(corr)}")
        try:
            day = parse_date(fields["date"], bcfg.get("default_year", 2026))
            s_local = (day + parse_time(fields["start"])).tz_localize(tz)
            e_local = (day + parse_time(fields["end"])).tz_localize(tz)
        except (ValueError, TypeError) as e:
            errors.append(f"{row}: {e}")
            continue
        if e_local < s_local:                      # crosses local midnight
            e_local = (day + pd.Timedelta(days=1) + parse_time(fields["end"])).tz_localize(tz)
        if e_local <= s_local:
            errors.append(f"{row}: End is not after Start")
            continue
        label = str(fields["label"]).strip()
        if label not in LABEL_NAMES:
            errors.append(f"{row}: unknown label {label!r}")
            continue
        tasks[tid] = TrueTask(task_id=tid, set="dev" if tid in dev else "test", label=label,
                              start=s_local.tz_convert("UTC"), end=e_local.tz_convert("UTC"),
                              steps=parse_steps(r["steps"]), notes=str(r["notes"] or ""),
                              corrected=corrected)
        rep = str(fields["repeat of"] or "").strip()
        if rep:
            rid = _first_id(rep)
            if rid is None:
                errors.append(f"{row}: unparseable Repeat of")
            else:
                raw_repeat[tid] = rid

    # repeat links: must point to an existing, earlier task
    excl = set(bcfg.get("exclude_repeat_labels", []))
    for tid, rid in raw_repeat.items():
        if rid not in tasks:
            errors.append(f"{tid}: Repeat of {rid} does not exist")
        elif tasks[rid].start >= tasks[tid].start:
            errors.append(f"{tid}: Repeat of {rid} is not an earlier task")
        elif tasks[tid].label in excl or tasks[rid].label in excl:
            log.append(f"{tid}: dropped Repeat of {rid} (label {tasks[tid].label!r} never forms repeats)")
        else:
            tasks[tid].repeat_of = rid

    # overlaps
    max_ov = bcfg.get("max_task_overlap_min", 1) * 60
    ordered = sorted(tasks.values(), key=lambda t: (t.start, t.task_id))
    for a, b in combinations(ordered, 2):
        ov = (min(a.end, b.end) - max(a.start, b.start)).total_seconds()
        if ov > max_ov:
            errors.append(f"{a.task_id} and {b.task_id} overlap by {ov / 60:.0f} min")

    blocks = _full_blocks(ordered, bcfg, errors)

    for pair in bcfg.get("continuations", []):
        for t in pair:
            if t not in tasks and tasks:
                log.append(f"continuation {pair}: {t} not in task log (ignored)")

    if errors:
        raise TaskLogError("task log failed validation:\n  " + "\n  ".join(errors))

    workflows, true_pairs = _workflows(tasks, bcfg, log)
    cont = {frozenset(p) for p in bcfg.get("continuations", []) if len(p) == 2}
    removed = true_pairs & cont
    if removed:
        log.append(f"removed {len(removed)} continuation pair(s) from true repeat pairs")
    return TaskLog(tasks=dict(sorted(tasks.items(), key=lambda kv: kv[1].start)), blocks=blocks,
                   workflows=workflows, true_pairs=true_pairs - cont, continuation_pairs=cont, log=log)


def _full_blocks(ordered: list[TrueTask], bcfg: dict, errors: list[str]) -> list[FullBlock]:
    blocks: list[FullBlock] = []
    open_start: TrueTask | None = None
    for t in ordered:
        note = _norm_marker(t.notes)
        if "FULL BLOCK START" in note:
            if open_start is not None:
                errors.append(f"{t.task_id}: FULL BLOCK START while block from {open_start.task_id} is open")
            open_start = t
        if "FULL BLOCK END" in note:
            if open_start is None:
                errors.append(f"{t.task_id}: FULL BLOCK END without a START")
            else:
                blocks.append(FullBlock(open_start.start, t.end, []))
                open_start = None
    if open_start is not None:
        errors.append(f"{open_start.task_id}: FULL BLOCK START without an END")

    max_gap = bcfg.get("max_block_gap_min", 2) * 60
    for b in blocks:
        inside = [t for t in ordered if t.start < b.end and t.end > b.start]
        b.task_ids = [t.task_id for t in inside]
        cursor = b.start
        for t in inside:
            gap = (t.start - cursor).total_seconds()
            if gap > max_gap:
                errors.append(f"full block {b.task_ids[0]}..{b.task_ids[-1]}: unlogged gap of "
                              f"{gap / 60:.0f} min before {t.task_id}")
            cursor = max(cursor, t.end)
    return blocks


def _workflows(tasks: dict[str, TrueTask], bcfg: dict, log: list[str]) -> tuple[list[Workflow], set[frozenset]]:
    parent = {t: t for t in tasks}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for t in tasks.values():
        if t.repeat_of:
            a, b = find(t.task_id), find(t.repeat_of)
            if a != b:
                parent[a] = b
    groups: dict[str, list[str]] = {}
    for t in sorted(tasks.values(), key=lambda x: x.start):
        groups.setdefault(find(t.task_id), []).append(t.task_id)
    names = bcfg.get("workflow_names", {}) or {}
    workflows, pairs = [], set()
    for members in groups.values():
        if len(members) < 2:
            continue
        root = members[0]
        name = names.get(root)
        if name is None:
            name = f"{tasks[root].label} ({root})"
            log.append(f"workflow starting at {root} has no workflow_names entry; using {name!r}")
        workflows.append(Workflow(root=root, name=name, members=members))
        pairs |= {frozenset(p) for p in combinations(members, 2)}
    return workflows, pairs
