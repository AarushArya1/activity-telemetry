"""Score saved MethodRuns against the validated task log (BENCHMARK_IMPLEMENTATION.md §5).

Inputs: the task log and the MethodRun JSON files. Matching is computed once per variant on
ALL true tasks; "Test only" numbers restrict the same matches / slots / pairs to test tasks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import metrics as M
from .judge import Judge
from .predictions import MethodRuns, Variant
from .tasklog import TaskLog

SETS = ("all", "test")


@dataclass
class ScoreResult:
    summary: dict
    per_task: list[dict]
    confusion: dict[str, dict]                     # variant -> true label -> pred label -> slots (All)
    debug: dict = field(default_factory=dict)      # local-only (results/debug/)


def _true_steps_scope(log: TaskLog, matches: dict[str, M.Match]) -> list[str]:
    return [t for t in matches if log.tasks[t].steps]


def score(log: TaskLog, variants: list[Variant], method_runs: dict[str, MethodRuns], bcfg: dict,
          judge: Judge | None) -> ScoreResult:
    ids = {"all": log.ids("all"), "test": log.ids("test")}
    true_tasks = list(log.tasks.values())
    test_set = set(ids["test"])
    blocks = {"all": log.blocks, "test": [b for b in log.blocks if set(b.task_ids) <= test_set]}
    keep_pair = {"all": lambda p: True, "test": lambda p: bool(p & test_set)}

    out_variants: dict[str, dict] = {}
    per_task: list[dict] = []
    confusion: dict[str, dict] = {}
    debug: dict = {"invented_workflows": {}, "b3_invented": {}}
    judge_errors_total = 0

    for v in variants:
        rec: dict = {"display": v.display, "method": v.method, "filtered": v.filtered,
                     "threshold": v.threshold, "available": v.available, "note": v.note,
                     "has_steps": v.has_steps, "n_predicted_tasks": len(v.tasks)}
        if not v.available:
            out_variants[v.key] = rec
            continue
        matches = M.match_tasks(true_tasks, v.tasks, bcfg["iou_threshold"])
        pred_by_id = {p.task_id: p for p in v.tasks}

        # B4: judge each matched true task that has steps
        step_scores: dict[str, M.StepScore] = {}
        judge_status: dict[str, str] = {}
        if v.has_steps:
            for tid in _true_steps_scope(log, matches):
                p = pred_by_id[matches[tid].pred_id]
                pred_steps = [s.description for s in p.steps]
                if not pred_steps:
                    step_scores[tid] = M.StepScore(0.0, None)
                    judge_status[tid] = "no predicted steps"
                    continue
                if judge is None:
                    judge_status[tid] = "not judged"
                    continue
                j = judge.judge(log.tasks[tid].steps, pred_steps)
                if j.coverage is None:
                    judge_status[tid] = "judge error"
                    continue
                step_scores[tid] = M.step_score(len(log.tasks[tid].steps), j.coverage)
                judge_status[tid] = "ok" if j.attempts == 1 else "ok (re-asked)"
        errors = {t for t, s in judge_status.items() if s == "judge error"}
        judge_errors_total += len(errors) if not v.filtered else 0

        slots = M.label_slots(true_tasks, v.tasks, bcfg["slot_seconds"])
        confusion[v.key] = M.confusion(slots)
        pred_pairs = M.predicted_pairs(v.tasks, matches) if v.has_steps else set()

        for s in SETS:
            keep = set(ids[s])
            r = {"b1": M.b1_scores(slots, keep),
                 "b2": M.b2_scores(ids[s], matches),
                 "b3": M.b3_scores(blocks[s], log, v.tasks, bcfg["b3_min_piece_s"], bcfg["b3_correct_share"])}
            debug["b3_invented"].setdefault(v.key, {})[s] = r["b3"].pop("invented_ids")
            if v.has_steps:
                r["b4"] = M.b4_scores(ids[s], step_scores, errors)
                r["b5"] = M.b5_scores(pred_pairs, log.true_pairs, log.continuation_pairs, keep_pair[s])
            rec[s] = r

        if v.has_steps:
            inv = M.inventory(log, v.tasks, matches, step_scores, list(bcfg.get("workflow_names", {})))
            rec["inventory"] = {
                "rows": [r.__dict__ for r in inv.rows],
                "invented_workflows": inv.invented_workflows,
                "invented_workflows_incl_unverifiable": inv.invented_workflows_literal}
            debug["invented_workflows"][v.key] = [
                [{"task_id": pid, "label": pred_by_id[pid].label, "start": pred_by_id[pid].start.isoformat(),
                  "end": pred_by_id[pid].end.isoformat(), "summary": pred_by_id[pid].summary}
                 for pid in g] for g in inv.invented_groups[:10]]
            rec["continuations"] = _continuation_notes(log, matches)

        for tid, t in log.tasks.items():
            m = matches.get(tid)
            ss = step_scores.get(tid)
            per_task.append({
                "task_id": tid, "set": t.set, "label": t.label, "variant": v.key,
                "matched_pred_id": m.pred_id if m else "", "iou": round(m.iou, 4) if m else "",
                "abs_start_err_min": round(m.d_start_min, 2) if m else "",
                "abs_end_err_min": round(m.d_end_min, 2) if m else "",
                "n_true_steps": len(t.steps),
                "step_recall": round(ss.recall, 4) if ss else "",
                "step_precision": round(ss.precision, 4) if ss and ss.precision is not None else "",
                "judge_status": judge_status.get(tid, "")})
        out_variants[v.key] = rec

    summary = {
        "variants": out_variants,
        "sets": {s: {"tasks": len(ids[s]), "blocks": len(blocks[s]),
                     "block_hours": round(sum(b.hours for b in blocks[s]), 3)} for s in SETS},
        "blocks": [{"start": b.start.isoformat(), "end": b.end.isoformat(), "first": b.task_ids[0],
                    "last": b.task_ids[-1]} for b in log.blocks],
        "workflows": [{"root": w.root, "name": w.name, "members": w.members} for w in log.workflows],
        "true_pairs": len(log.true_pairs),
        "task_log_notes": log.log,
        "judge": {"errors_unfiltered_variants": judge_errors_total},
        "guardrails": {"citations": citation_guardrail(method_runs)},
        "cost": cost(method_runs, bcfg),
    }
    if judge is not None:
        summary["judge"].update(calls=len(judge.records),
                                re_asked=sum(r["attempts"] > 1 for r in judge.records))
        debug["judge_records"] = judge.records
    return ScoreResult(summary, per_task, confusion, debug)


def _continuation_notes(log: TaskLog, matches: dict[str, M.Match]) -> list[dict]:
    """For each continuation pair: were both parts found, and was the break between them found?"""
    out = []
    for pair in sorted(log.continuation_pairs, key=sorted):
        a, b = sorted(pair, key=lambda t: log.tasks[t].start if t in log.tasks else 0)
        if a not in log.tasks or b not in log.tasks:
            continue
        between = [t for t, x in log.tasks.items()
                   if x.start >= log.tasks[a].end and x.end <= log.tasks[b].start]
        out.append({"pair": [a, b], "parts_found": [a in matches, b in matches],
                    "break_tasks": between, "break_found": [t in matches for t in between]})
    return out


def citation_guardrail(method_runs: dict[str, MethodRuns]) -> dict:
    """Post-validation check on the saved runs: every step's evidence must be cited by its task
    and the step must lie inside the task. Plus what the LLM validator dropped."""
    out = {}
    for m, mr in method_runs.items():
        bad = steps = 0
        for t in mr.tasks:
            ev = set(t.evidence)
            for s in t.steps:
                steps += 1
                if not s.evidence or not set(s.evidence) <= ev or s.start < t.start or s.end > t.end:
                    bad += 1
        dropped = {k: 0 for k in ("hallucinated_citations", "out_of_range_citations", "hallucinated_steps",
                                  "steps_total", "chunks_failed", "tasks_dropped")}
        for run in mr.runs:
            st = run.params.get("stats", {})
            for k in dropped:
                dropped[k] += int(st.get(k, 0) or 0)
        rec = {"steps": steps, "invalid_after_validation": bad, "pass": bad == 0}
        if m == "llm":
            rec["dropped_by_validator"] = dropped
        out[m] = rec
    return out


def cost(method_runs: dict[str, MethodRuns], bcfg: dict) -> dict:
    prices = bcfg.get("price_table", {}) or {}
    out = {}
    for m, mr in method_runs.items():
        days = {r.window_start.date().isoformat() for r in mr.runs}
        rt = 0.0
        missing_rt = 0
        tok = {"input_tokens": 0, "output_tokens": 0}
        usd, priced = 0.0, True
        for r in mr.runs:
            b = r.params.get("benchmark", {})
            if "runtime_s" in b:
                rt += float(b["runtime_s"])
            else:
                missing_rt += 1
            if m == "llm":
                u = r.params.get("usage", {}) or {}
                model = (r.params.get("llm", {}) or {}).get("model")
                pin, pout = int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))
                tok["input_tokens"] += pin
                tok["output_tokens"] += pout
                p = prices.get(model) or {}
                if p.get("input_per_mtok") is None or p.get("output_per_mtok") is None:
                    priced = priced and (pin + pout == 0)
                else:
                    usd += pin / 1e6 * p["input_per_mtok"] + pout / 1e6 * p["output_per_mtok"]
        n = len(days)
        rec = {"days": n, "runtime_s_total": round(rt, 3),
               "runtime_s_per_day": round(rt / n, 3) if n and not missing_rt else None,
               "windows_missing_runtime": missing_rt}
        if m == "llm":
            rec.update(tokens=tok, usd_total=round(usd, 4) if priced else None,
                       usd_per_day=round(usd / n, 4) if priced and n else None)
        out[m] = rec
    return out
