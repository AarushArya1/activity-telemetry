"""Scoring definitions (BENCHMARK_IMPLEMENTATION.md §5). Pure functions, no I/O.

Times are handled as UTC epoch seconds internally. Undefined values (e.g. precision
with no predictions) are returned as None and rendered as "n/a" — never as 0.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, Iterable

from .predictions import PredTask
from .tasklog import FullBlock, TaskLog, TrueTask

NONE = "none"


def _s(ts) -> float:
    return ts.timestamp()


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def iou(a0: float, a1: float, b0: float, b1: float) -> float:
    ov = overlap(a0, a1, b0, b1)
    union = max(a1, b1) - min(a0, b0) if ov > 0 else (a1 - a0) + (b1 - b0)
    return ov / union if union > 0 else 0.0


def _union(ivs: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(ivs):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _overlap_with(a: float, b: float, ivs: list[tuple[float, float]]) -> float:
    return sum(overlap(a, b, x, y) for x, y in ivs)


def _safe_div(n: float, d: float) -> float | None:
    return n / d if d else None


# ------------------------------------------------------------------ §5.1 matching

@dataclass
class Match:
    true_id: str
    pred_id: str
    iou: float
    d_start_min: float             # |Δstart|
    d_end_min: float


def match_tasks(true: list[TrueTask], preds: list[PredTask], iou_threshold: float = 0.5) -> dict[str, Match]:
    """Greedy one-to-one same-label matching by IoU (descending), accepting IoU >= threshold."""
    cands = []
    for t in true:
        t0, t1 = _s(t.start), _s(t.end)
        for p in preds:
            if p.label != t.label:
                continue
            v = iou(t0, t1, _s(p.start), _s(p.end))
            if v >= iou_threshold:
                cands.append((-v, _s(t.start), t.task_id, p.task_id, p))
    cands.sort(key=lambda c: c[:4])
    by_true = {t.task_id: t for t in true}
    used_t, used_p, out = set(), set(), {}
    for neg, _, tid, pid, p in cands:
        if tid in used_t or pid in used_p:
            continue
        used_t.add(tid)
        used_p.add(pid)
        t = by_true[tid]
        out[tid] = Match(tid, pid, -neg, abs(_s(p.start) - _s(t.start)) / 60, abs(_s(p.end) - _s(t.end)) / 60)
    return out


# ------------------------------------------------------------------ §5.2 B1

@dataclass
class Slots:
    true_id: list[str]
    true_label: list[str]
    pred_label: list[str]


def label_slots(true: list[TrueTask], preds: list[PredTask], slot_s: int = 60) -> Slots:
    """One slot per `slot_s` seconds of logged time (fixed UTC grid); slot -> true task containing
    its midpoint (the later-starting one if two overlap); predicted label = predicted task with
    the most overlap with the slot, or 'none'."""
    owner: dict[int, TrueTask] = {}
    for t in sorted(true, key=lambda x: (x.start, x.task_id)):
        t0, t1 = _s(t.start), _s(t.end)
        k = int(t0 // slot_s) - 1
        while k * slot_s < t1:
            mid = k * slot_s + slot_s / 2
            if t0 <= mid < t1:
                owner[k] = t           # later-starting task wins
            k += 1
    pv = sorted(((_s(p.start), _s(p.end), p.task_id, p.label) for p in preds))
    ks = sorted(owner)
    out = Slots([], [], [])
    j0 = 0
    max_len = max((b - a for a, b, _, _ in pv), default=0.0)
    for k in ks:
        a, b = k * slot_s, (k + 1) * slot_s
        while j0 < len(pv) and pv[j0][0] < a - max_len:
            j0 += 1
        best = None
        for j in range(j0, len(pv)):
            p0, p1, pid, lab = pv[j]
            if p0 >= b:
                break
            ov = overlap(a, b, p0, p1)
            if ov > 0 and (best is None or (ov, -p0, pid) > (best[0], -best[1], best[2])):
                best = (ov, p0, pid, lab)
        out.true_id.append(owner[k].task_id)
        out.true_label.append(owner[k].label)
        out.pred_label.append(best[3] if best else NONE)
    return out


def b1_scores(slots: Slots, keep: set[str]) -> dict:
    idx = [i for i, t in enumerate(slots.true_id) if t in keep]
    n = len(idx)
    if not n:
        return {"accuracy": None, "macro_f1": None, "per_label_f1": {}, "slots": 0}
    correct = sum(slots.true_label[i] == slots.pred_label[i] for i in idx)
    labels = sorted({slots.true_label[i] for i in idx})
    f1 = {}
    for L in labels:
        tp = sum(slots.true_label[i] == L and slots.pred_label[i] == L for i in idx)
        fp = sum(slots.true_label[i] != L and slots.pred_label[i] == L for i in idx)
        fn = sum(slots.true_label[i] == L and slots.pred_label[i] != L for i in idx)
        f1[L] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {"accuracy": correct / n, "macro_f1": sum(f1.values()) / len(f1), "per_label_f1": f1, "slots": n}


def confusion(slots: Slots, keep: set[str] | None = None) -> dict[str, dict[str, int]]:
    cm: dict[str, Counter] = defaultdict(Counter)
    for t, tl, pl in zip(slots.true_id, slots.true_label, slots.pred_label):
        if keep is None or t in keep:
            cm[tl][pl] += 1
    return {k: dict(v) for k, v in cm.items()}


# ------------------------------------------------------------------ §5.3 B2

def b2_scores(true_ids: list[str], matches: dict[str, Match]) -> dict:
    m = [matches[t] for t in true_ids if t in matches]
    return {"task_recall": _safe_div(len(m), len(true_ids)), "matched": len(m), "true": len(true_ids),
            "median_abs_start_err_min": statistics.median(x.d_start_min for x in m) if m else None,
            "median_abs_end_err_min": statistics.median(x.d_end_min for x in m) if m else None}


# ------------------------------------------------------------------ §5.4 B3

def b3_scores(blocks: list[FullBlock], log: TaskLog, preds: list[PredTask],
              min_piece_s: float = 60, correct_share: float = 0.5) -> dict:
    correct = invented = 0
    hours = 0.0
    invented_ids: list[str] = []
    for blk in blocks:
        b0, b1 = _s(blk.start), _s(blk.end)
        hours += (b1 - b0) / 3600
        by_label: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for tid in blk.task_ids:
            t = log.tasks[tid]
            a, b = max(_s(t.start), b0), min(_s(t.end), b1)
            if b > a:
                by_label[t.label].append((a, b))
        by_label = {k: _union(v) for k, v in by_label.items()}
        for p in preds:
            a, b = max(_s(p.start), b0), min(_s(p.end), b1)
            if b - a < min_piece_s:
                continue
            ov = _overlap_with(a, b, by_label.get(p.label, []))
            if ov >= correct_share * (b - a):
                correct += 1
            else:
                invented += 1
                invented_ids.append(p.task_id)
    return {"task_precision": _safe_div(correct, correct + invented),
            "invented_per_hr": _safe_div(invented, hours) if blocks else None,
            "correct": correct, "invented": invented, "block_hours": hours, "blocks": len(blocks),
            "invented_ids": invented_ids}


# ------------------------------------------------------------------ §5.5 B4 (aggregation; judging in judge.py)

@dataclass
class StepScore:
    recall: float
    precision: float | None        # None when the predicted task has no steps


def step_score(n_true: int, coverage: list[list[int]]) -> StepScore:
    covered = {i for c in coverage for i in c}
    return StepScore(recall=len(covered) / n_true,
                     precision=(sum(bool(c) for c in coverage) / len(coverage)) if coverage else None)


def b4_scores(true_ids: list[str], scores: dict[str, StepScore], errors: set[str]) -> dict:
    s = [scores[t] for t in true_ids if t in scores]
    prec = [x.precision for x in s if x.precision is not None]
    return {"step_recall": statistics.fmean(x.recall for x in s) if s else None,
            "step_precision": statistics.fmean(prec) if prec else None,
            "tasks_scored": len(s), "judge_errors": len([t for t in true_ids if t in errors])}


# ------------------------------------------------------------------ §5.6 B5

def predicted_groups(preds: list[PredTask]) -> dict[str, str]:
    """Union-find over repeat_of links. Returns task_id -> group root id.
    Referenced ids that are not in `preds` (e.g. filtered out) still act as group nodes."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in preds:
        find(p.task_id)
        if p.repeat_of:
            a, b = find(p.task_id), find(p.repeat_of)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {p.task_id: find(p.task_id) for p in preds}


def predicted_pairs(preds: list[PredTask], matches: dict[str, Match]) -> set[frozenset]:
    groups = predicted_groups(preds)
    pred_to_true = {m.pred_id: m.true_id for m in matches.values()}
    members: dict[str, list[str]] = defaultdict(list)
    for pid, g in groups.items():
        if pid in pred_to_true:
            members[g].append(pred_to_true[pid])
    return {frozenset(p) for ms in members.values() for p in combinations(sorted(ms), 2)}


def b5_scores(pred_pairs: set[frozenset], true_pairs: set[frozenset], continuation: set[frozenset],
              keep_pair: Callable[[frozenset], bool] = lambda p: True) -> dict:
    P = {p for p in pred_pairs - continuation if keep_pair(p)}
    T = {p for p in true_pairs - continuation if keep_pair(p)}
    hit = P & T
    return {"pair_precision": _safe_div(len(hit), len(P)), "pair_recall": _safe_div(len(hit), len(T)),
            "predicted_pairs": len(P), "true_pairs": len(T), "correct_pairs": len(hit),
            "continuation_links_made": sorted(sorted(p) for p in pred_pairs & continuation)}


# ------------------------------------------------------------------ §5.7 Table 1

@dataclass
class InventoryRow:
    root: str
    name: str
    instances: list[str]
    test_ids: list[str]
    linked: int
    found: bool
    avg_step_recall: float | None
    true_min: float
    pred_min: float
    new_in_test: bool = False


@dataclass
class Inventory:
    rows: list[InventoryRow]
    invented_workflows: int                # verifiable definition (see docstring)
    invented_workflows_literal: int        # spec's literal definition, incl. unverifiable groups
    invented_groups: list[list[str]] = field(default_factory=list)


def inventory(log: TaskLog, preds: list[PredTask], matches: dict[str, Match],
              step_scores: dict[str, StepScore], order: list[str] | None = None) -> Inventory:
    """Workflow inventory. Invented workflows: predicted repeat groups with >= 2 tasks where no
    task is matched to an instance of a true workflow. Headline count only includes groups with
    >= 2 *verifiable* tasks (>= 50% of their time inside logged tasks), because predictions in
    unlogged time cannot be checked (BENCHMARK_PLAN.md §1, principle 1). Tasks matched to the two
    parts of a logged continuation count as one instance (a continuation is not a repeat)."""
    groups = predicted_groups(preds)
    pred_by_id = {p.task_id: p for p in preds}
    true_to_pred = {m.true_id: m.pred_id for m in matches.values()}
    rows = []
    for wf in log.workflows:
        by_group = Counter(groups[true_to_pred[t]] for t in wf.members if t in true_to_pred)
        linked = max(by_group.values(), default=0)
        recalls = [step_scores[t].recall for t in wf.members if t in step_scores]
        tests = [t for t in wf.members if log.tasks[t].set == "test"]
        rows.append(InventoryRow(
            root=wf.root, name=wf.name, instances=wf.members, test_ids=tests, linked=linked,
            found=linked >= 2, avg_step_recall=statistics.fmean(recalls) if recalls else None,
            true_min=sum(log.tasks[t].minutes for t in wf.members),
            pred_min=sum(pred_by_id[true_to_pred[t]].minutes for t in wf.members if t in true_to_pred),
            new_in_test=len(tests) == len(wf.members)))
    if order:
        pos = {r: i for i, r in enumerate(order)}
        rows.sort(key=lambda r: (pos.get(r.root, len(pos)), log.tasks[r.root].start))

    wf_instances = {t for wf in log.workflows for t in wf.members}
    pred_to_true = {m.pred_id: m.true_id for m in matches.values()}
    logged = _union((_s(t.start), _s(t.end)) for t in log.tasks.values())
    members: dict[str, list[PredTask]] = defaultdict(list)
    for p in preds:
        members[groups[p.task_id]].append(p)
    # a continuation (one sitting split by a break) is ONE instance, not a repeat
    sitting = {t: t for t in log.tasks}
    for pair in log.continuation_pairs:
        a, b = sorted(pair)
        if a in sitting and b in sitting:
            sitting[b] = sitting[a]

    def units(ps: list[PredTask]) -> int:
        """Distinct instances: matched tasks count once per true sitting, unmatched ones each count."""
        return len({("t", sitting[pred_to_true[p.task_id]]) if p.task_id in pred_to_true else ("p", p.task_id)
                    for p in ps})

    def verifiable_task(p: PredTask) -> bool:
        a, b = _s(p.start), _s(p.end)
        return b > a and _overlap_with(a, b, logged) >= 0.5 * (b - a)

    literal = verifiable = 0
    examples = []
    for g, ps in members.items():
        if any(pred_to_true.get(p.task_id) in wf_instances for p in ps):
            continue
        if units(ps) >= 2:
            literal += 1
        if units([p for p in ps if verifiable_task(p)]) >= 2:
            verifiable += 1
            examples.append(sorted(p.task_id for p in ps))
    return Inventory(rows, verifiable, literal, examples)


# ------------------------------------------------------------------ dev-set threshold sweep

def dev_precision_proxy(log: TaskLog, dev_ids: set[str], preds: list[PredTask]) -> dict:
    """B3's definition, but over logged dev time instead of full blocks (no blocks exist in dev):
    among predicted tasks with >= 50% of their time inside logged dev tasks, the share whose
    >= 50% overlaps dev tasks with the same label."""
    dev = [log.tasks[t] for t in dev_ids if t in log.tasks]
    logged = _union((_s(t.start), _s(t.end)) for t in dev)
    by_label: dict[str, list] = defaultdict(list)
    for t in dev:
        by_label[t.label].append((_s(t.start), _s(t.end)))
    by_label = {k: _union(v) for k, v in by_label.items()}
    ver = ok = 0
    for p in preds:
        a, b = _s(p.start), _s(p.end)
        if b <= a or _overlap_with(a, b, logged) < 0.5 * (b - a):
            continue
        ver += 1
        ok += _overlap_with(a, b, by_label.get(p.label, [])) >= 0.5 * (b - a)
    return {"precision": _safe_div(ok, ver), "verifiable": ver, "correct": ok}
