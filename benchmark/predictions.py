"""Load saved MethodRun files and derive the scored variants (incl. confidence-filtered)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from workflow_recon.io import list_runs, load_run
from workflow_recon.labels import LABEL_NAMES
from workflow_recon.schema import MethodRun, window_id_for

DISPLAY = {"baseline": "Baseline (dominant app)", "sequence_mining": "Sequence mining", "llm": "LLM"}
NO_STEPS = {"baseline"}            # methods that do not produce steps / repeat links


@dataclass
class PredStep:
    description: str
    start: pd.Timestamp
    end: pd.Timestamp
    evidence: list[str]


@dataclass
class PredTask:
    task_id: str
    method: str
    window_id: str
    label: str
    start: pd.Timestamp            # UTC
    end: pd.Timestamp
    confidence: float | None
    repeat_of: str | None
    summary: str
    steps: list[PredStep] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)

    @property
    def minutes(self) -> float:
        return (self.end - self.start).total_seconds() / 60


@dataclass
class Variant:
    key: str                       # "llm", "llm+filter", ...
    method: str
    display: str
    filtered: bool
    threshold: float | None
    tasks: list[PredTask]
    has_steps: bool
    note: str = ""
    available: bool = True         # False: row reported as n/a (see note)


@dataclass
class MethodRuns:
    method: str
    runs: list[MethodRun]
    tasks: list[PredTask]


class PredictionError(ValueError):
    pass


def _utc(dt) -> pd.Timestamp:
    return pd.Timestamp(dt).tz_convert("UTC")


def load_method_runs(runs_dir: str | Path, method: str) -> MethodRuns:
    runs = [load_run(p) for p in list_runs(runs_dir, method)]
    runs.sort(key=lambda r: r.window_start)
    tasks: list[PredTask] = []
    seen: set[str] = set()
    bad: list[str] = []
    for run in runs:
        wid = window_id_for(run.window_start, run.window_end)
        for t in run.tasks:
            if t.label not in LABEL_NAMES:
                bad.append(f"{t.task_id}: {t.label!r}")
            if t.task_id in seen:
                raise PredictionError(f"duplicate predicted task id {t.task_id} in {method} runs")
            seen.add(t.task_id)
            tasks.append(PredTask(
                task_id=t.task_id, method=method, window_id=wid, label=t.label,
                start=_utc(t.start), end=_utc(t.end), confidence=t.confidence, repeat_of=t.repeat_of,
                summary=t.summary, evidence=list(t.evidence_segment_ids),
                steps=[PredStep(s.description, _utc(s.start), _utc(s.end), list(s.evidence_segment_ids))
                       for s in sorted(t.steps, key=lambda s: s.order)]))
    if bad:
        raise PredictionError(f"{method}: predicted labels not in the taxonomy: {bad[:5]}")
    return MethodRuns(method, runs, sorted(tasks, key=lambda t: (t.start, t.task_id)))


def build_variants(method_runs: dict[str, MethodRuns], thresholds: dict[str, float | None]) -> list[Variant]:
    """Unfiltered variant per method, plus '+ conf. filter' for methods with steps.

    The filter row is dropped (with a note) if any task lacks a confidence (§2).
    """
    out: list[Variant] = []
    for m, mr in method_runs.items():
        has_steps = m not in NO_STEPS
        out.append(Variant(m, m, DISPLAY.get(m, m), False, None, mr.tasks, has_steps))
        if not has_steps:
            continue
        thr = thresholds.get(m)
        key = f"{m}+filter"
        disp = f"{DISPLAY.get(m, m)} + conf. filter"
        if thr is None:
            out.append(Variant(key, m, disp, True, None, [], has_steps, note="no confidence_threshold set",
                               available=False))
        elif any(t.confidence is None for t in mr.tasks):
            n = sum(t.confidence is None for t in mr.tasks)
            out.append(Variant(key, m, disp, True, thr, [], has_steps,
                               note=f"dropped: {n} task(s) have no confidence", available=False))
        else:
            out.append(Variant(key, m, disp, True, thr, [t for t in mr.tasks if t.confidence >= thr], has_steps))
    return out


def filter_by_confidence(tasks: list[PredTask], thr: float) -> list[PredTask]:
    return [t for t in tasks if t.confidence is not None and t.confidence >= thr]
