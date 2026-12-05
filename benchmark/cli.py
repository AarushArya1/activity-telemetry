"""Benchmark command line (run from the repo root).

  python -m benchmark validate                 # §3.3 task-log checks (IDs and counts only)
  python -m benchmark freeze                   # §2 freeze status
  python -m benchmark run                      # §4 run every method on every window
  python -m benchmark sweep                    # §2 choose the confidence threshold on DEV ONLY
  python -m benchmark judge-check export|score # §5.5 hand-check of the judge on N random tasks
  python -m benchmark score                    # §5–6 score + write results/
  python -m benchmark leaks [--debug-lines]    # §5.8 leak check (counts only)

`run` and `score` refuse to proceed unless the methods are frozen; `--allow-unfrozen`
is for developing the scorer and stamps every output "UNFROZEN — NOT FOR REPORTING".
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone

from workflow_recon.config import load_config
from workflow_recon.llm import LLMConfigError

from . import metrics as M
from .config import load_bench_config, rpath, threshold_for
from .freeze import check_freeze
from .judge import make_judge
from .leaks import PrivacyLeakError, SensitiveStrings, debug_lines, scan
from .predictions import build_variants, filter_by_confidence, load_method_runs
from .report import confusion_png, render_tables, write_json, write_per_task
from .score import score
from .tasklog import TaskLogError, load_and_validate


def _freeze_gate(bcfg, args):
    st = check_freeze(bcfg)
    if not st.ok:
        msg = "methods are not frozen:\n  " + "\n  ".join(st.problems)
        if not getattr(args, "allow_unfrozen", False):
            print(f"error: {msg}\n(use --allow-unfrozen only while developing the scorer)", file=sys.stderr)
            raise SystemExit(3)
        print(f"WARNING: {msg}\nOutputs will be stamped UNFROZEN — NOT FOR REPORTING.", file=sys.stderr)
    return st


def _log(bcfg):
    return load_and_validate(rpath(bcfg["paths"]["task_log"]), bcfg)


def _method_runs(bcfg, methods=None):
    out = {}
    for m in methods or bcfg["methods"]:
        mr = load_method_runs(rpath(bcfg["runs_dir"]), m)
        if not mr.runs:
            raise SystemExit(f"error: no saved {m} runs in {bcfg['runs_dir']} — run `python -m benchmark run` first")
        out[m] = mr
    return out


def failed_chunks(mruns) -> dict[str, list[str]]:
    """{method: [window_id, ...]} for saved runs where an LLM chunk failed (API error, quota...)."""
    from workflow_recon.schema import window_id_for
    out = {}
    for m, mr in mruns.items():
        days = [window_id_for(r.window_start, r.window_end) for r in mr.runs
                if int((r.params.get("stats") or {}).get("chunks_failed", 0) or 0) > 0]
        if days:
            out[m] = sorted(days)
    return out


def _completeness_gate(mruns, args, bcfg=None) -> dict[str, list[str]]:
    bad = failed_chunks(mruns)
    man = rpath(bcfg["runs_dir"]) / "manifest.json" if bcfg else None
    if man is None or not man.exists():
        if bcfg:
            bad["run"] = ["no manifest.json: the run did not finish"]
    elif json.loads(man.read_text()).get("stopped_early_at"):
        bad["run"] = [f"stopped early at {json.loads(man.read_text())['stopped_early_at']}"]
    if bad:
        msg = "; ".join(f"{m}: chunk(s) failed on {len(d)} day(s) ({', '.join(d)})" for m, d in bad.items())
        if not getattr(args, "allow_incomplete", False):
            print(f"error: incomplete runs — {msg}\nRe-run `python -m benchmark run` (successful LLM calls are "
                  "cached) until no chunk fails.", file=sys.stderr)
            raise SystemExit(5)
        print(f"WARNING: incomplete runs — {msg}\nOutputs will be stamped INCOMPLETE — NOT FOR REPORTING.",
              file=sys.stderr)
    return bad


# ------------------------------------------------------------------ commands

def cmd_validate(args, bcfg) -> int:
    log = _log(bcfg)
    tz = bcfg["timezone"]
    print(f"OK: {len(log.ids('dev'))} dev + {len(log.ids('test'))} test tasks; "
          f"{sum(bool(t.steps) for t in log.tasks.values())} with steps")
    for b in log.blocks:
        print(f"  full block {b.task_ids[0]}..{b.task_ids[-1]}: {b.start.tz_convert(tz):%Y-%m-%d %H:%M}"
              f"–{b.end.tz_convert(tz):%H:%M} ({b.hours:.2f} h, {len(b.task_ids)} tasks)")
    for w in log.workflows:
        print(f"  workflow {w.name!r}: {', '.join(w.members)}")
    print(f"  true repeat pairs: {len(log.true_pairs)}; continuation pairs: {sorted(map(sorted, log.continuation_pairs))}")
    for line in log.log:
        print(f"  note: {line}")
    missing = [t for t in bcfg["dev_ids"] + bcfg["test_ids"] if t not in log.tasks]
    if missing:
        print(f"  note: configured ids not in the log yet: {', '.join(missing)}")
    return 0


def cmd_freeze(args, bcfg) -> int:
    st = check_freeze(bcfg)
    print(json.dumps(st.as_dict(), indent=2))
    return 0 if st.ok else 3


def cmd_run(args, bcfg) -> int:
    from .runner import run_all
    st = _freeze_gate(bcfg, args)
    _log(bcfg)  # fail early on a broken task log (only Private time is used by the runner)
    man = run_all(bcfg, st, export=args.export)
    n = sum("skipped" not in w for w in man["windows"])
    print(f"done: {n} window(s) run; runs in {bcfg['runs_dir']}")
    if "llm_requests" in man:
        r = man["llm_requests"]
        print(f"LLM: {r['calls']} request(s), {r['served_from_cache']} from cache")
    failed = man.get("llm_chunks_failed", {})
    if failed:
        print(f"error: LLM chunk(s) failed on {len(failed)} day(s): "
              + ", ".join(f"{d} ({n})" for d, n in failed.items())
              + "\nThis run is INCOMPLETE. Re-run (successful calls are cached) until no chunk fails.",
              file=sys.stderr)
        return 5
    return 0


def cmd_sweep(args, bcfg) -> int:
    """Dev set ONLY: test tasks are removed before anything is computed."""
    log = _log(bcfg)
    dev = set(log.ids("dev"))
    dev_true = [log.tasks[t] for t in sorted(dev, key=lambda t: log.tasks[t].start)]
    mruns = _method_runs(bcfg, [m for m in bcfg["methods"] if m != "baseline"])
    _completeness_gate(mruns, args, bcfg)
    grid = [round(i * args.step, 4) for i in range(int(round(1 / args.step)) + 1)]
    rows = []
    for m, mr in mruns.items():
        if any(t.confidence is None for t in mr.tasks):
            print(f"{m}: some tasks have no confidence; no filter possible")
            continue
        for thr in grid:
            preds = filter_by_confidence(mr.tasks, thr)
            rec = M.b2_scores(list(dev), M.match_tasks(dev_true, preds, bcfg["iou_threshold"]))["task_recall"]
            pp = M.dev_precision_proxy(log, dev, preds)
            p = pp["precision"]
            f1 = 2 * p * rec / (p + rec) if p and rec else 0.0
            rows.append({"method": m, "threshold": thr, "dev_task_recall": round(rec or 0, 4),
                         "dev_precision_proxy": "" if p is None else round(p, 4),
                         "verifiable_tasks": pp["verifiable"], "f1": round(f1, 4)})
    out = rpath(bcfg["paths"]["results"]) / "threshold_sweep_dev.csv"
    write_per_task(rows, out)
    best = {}
    for m in mruns:
        rs = [r for r in rows if r["method"] == m]
        if rs:
            best[m] = max(rs, key=lambda r: (r["f1"], -r["threshold"]))
            b = best[m]
            print(f"{m}: best dev F1 {b['f1']:.2f} at threshold {b['threshold']} "
                  f"(recall {b['dev_task_recall']:.2f}, precision proxy {b['dev_precision_proxy']})")
    if len(best) > 1:
        joint = max(grid, key=lambda t: (sum(r["f1"] for r in rows if r["threshold"] == t), -t))
        print(f"joint (one threshold for all methods): {joint}")
    print(f"sweep written to {out}. Write the chosen value to benchmark/config.yaml "
          "(confidence_threshold) and commit BEFORE scoring the test set.")
    return 0


def cmd_judge_check(args, bcfg) -> int:
    log = _log(bcfg)
    cfg = load_config()
    debug = rpath(bcfg["paths"]["results"]) / "debug"
    items_path, key_path = debug / "judge_check_items.csv", debug / "judge_check_key.json"
    ss = SensitiveStrings.load(rpath(bcfg["paths"]["sensitive_strings"]))
    judge, _ = make_judge(bcfg, cfg, ss)
    if args.action == "export":
        mruns = _method_runs(bcfg, [m for m in bcfg["methods"] if m != "baseline"])
        pool = []
        for m, mr in mruns.items():
            by_id = {p.task_id: p for p in mr.tasks}
            for tid, mt in M.match_tasks(list(log.tasks.values()), mr.tasks, bcfg["iou_threshold"]).items():
                if log.tasks[tid].steps and by_id[mt.pred_id].steps:
                    pool.append((m, tid, mt.pred_id))
        pool.sort()
        used = set()                                     # earlier samples (judge_check_exclude: key files)
        for kp in bcfg.get("judge_check_exclude") or []:
            used |= {(k["method"], k["task_id"], k["pred_id"]) for k in json.loads(rpath(kp).read_text()).values()}
        pool = [p for p in pool if p not in used]
        print(f"pool: {len(pool)} (method, task) pairs" + (f" after excluding {len(used)} already sampled" if used else ""))
        sample =random.Random(bcfg["judge_check_seed"]).sample(pool, min(bcfg["judge_check_n"], len(pool)))
        key, rows = {}, []
        for i, (m, tid, pid) in enumerate(sample, 1):   # method names are hidden from the labeller
            pred = next(p for p in mruns[m].tasks if p.task_id == pid)
            true_r = [judge.redact(s) for s in log.tasks[tid].steps]
            key[f"item{i:02d}"] = {"method": m, "task_id": tid, "pred_id": pid}
            for k, s in enumerate(pred.steps, 1):
                rows.append({"item": f"item{i:02d}",
                             "true_steps": " | ".join(f"{j}. {x}" for j, x in enumerate(true_r, 1)),
                             "predicted_step_no": k, "predicted_step": s.description,
                             "your_covers": ""})
        write_per_task(rows, items_path)
        write_json(key, key_path)
        print(f"wrote {len(sample)} items ({len(rows)} predicted steps) to {items_path}.\n"
              "Fill `your_covers` with the true step numbers each predicted step covers "
              "(e.g. '1;3', blank = none), then run `python -m benchmark judge-check score`.")
        return 0
    # judge_check_samples: hand-labelled sample folders (each with judge_check_key.json + _items.csv),
    # pooled into one result; default = the current export in results/debug/
    sample_dirs = [rpath(d) for d in bcfg.get("judge_check_samples") or []] or [debug]
    decisions = disagree = n_items = 0
    per_sample = {}
    for sd in sample_dirs:
        key = json.loads((sd / "judge_check_key.json").read_text())
        with open(sd / "judge_check_items.csv") as f:
            rows = list(csv.DictReader(f))
        mruns = _method_runs(bcfg, sorted({k["method"] for k in key.values()}))
        sd_dec = sd_dis = 0
        for item, k in key.items():
            pred = next(p for p in mruns[k["method"]].tasks if p.task_id == k["pred_id"])
            j = judge.judge(log.tasks[k["task_id"]].steps, [s.description for s in pred.steps])
            human = {int(r["predicted_step_no"]): {int(x) for x in r["your_covers"].replace(",", ";").split(";") if x.strip()}
                     for r in rows if r["item"] == item}
            if j.coverage is None:
                continue
            for i, cov in enumerate(j.coverage, 1):
                sd_dec += 1
                sd_dis += {c + 1 for c in cov} != human.get(i, set())
        per_sample[sd.name] = {"items": len(key), "decisions": sd_dec, "disagreements": sd_dis}
        decisions, disagree, n_items = decisions + sd_dec, disagree + sd_dis, n_items + len(key)
    rate = disagree / decisions if decisions else None
    res = {"prompt_version": bcfg["judge_prompt_version"], "model": bcfg["judge_model"], "items": n_items,
           "decisions": decisions, "disagreements": disagree, "disagreement": rate,
           "pass": rate is not None and rate <= bcfg["judge_check_max_disagreement"],
           "samples": per_sample}
    write_json(res, rpath(bcfg["paths"]["results"]) / "judge_check.json")
    print(json.dumps(res, indent=2))
    if not res["pass"]:
        print("judge disagrees with the hand labels more than judge_check_max_disagreement allows; "
              "report this next to the step metrics (see benchmark/prompts/JUDGE_HISTORY.md).")
    return 0


def cmd_score(args, bcfg) -> int:
    st = _freeze_gate(bcfg, args)
    log = _log(bcfg)
    cfg = load_config()
    mruns = _method_runs(bcfg)
    incomplete = _completeness_gate(mruns, args, bcfg)
    thresholds = {m: threshold_for(bcfg, m) for m in mruns}
    variants = build_variants(mruns, thresholds)
    ss = SensitiveStrings.load(rpath(bcfg["paths"]["sensitive_strings"]))
    judge = None if args.no_judge else make_judge(bcfg, cfg, ss)[0]

    res = score(log, variants, mruns, bcfg, judge)
    S = res.summary
    results = rpath(bcfg["paths"]["results"])
    debug = results / "debug"
    S["freeze"] = st.as_dict()
    S["incomplete"] = incomplete
    S["scored_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    S["judge"].update(model=None if judge is None else bcfg["judge_model"],
                      provider=bcfg["judge_provider"], prompt_version=bcfg["judge_prompt_version"],
                      enabled=judge is not None)
    jc = results / "judge_check.json"
    if jc.exists():
        c = json.loads(jc.read_text())
        if c.get("prompt_version") == bcfg["judge_prompt_version"]:
            S["judge"]["check"] = c
    S["settings"] = {k: bcfg.get(k) for k in ("confidence_threshold", "iou_threshold", "slot_seconds",
                                              "b3_min_piece_s", "b3_correct_share", "exclude_repeat_labels",
                                              "continuations", "dev_ids", "test_ids", "runs_dir")}

    # local-only debug files first (they may contain redacted step text and summaries)
    write_json(res.debug, debug / "score_debug.json")
    write_per_task(res.per_task, results / "per_task.csv")
    for key, cm in res.confusion.items():
        if key in ("baseline", "sequence_mining", "llm"):
            confusion_png(cm, S["variants"][key]["display"], results / f"confusion_{key}.png")
    write_json(res.confusion, results / "confusion.json")

    # leak check over everything sent or written; summary + tables are checked before writing
    req, runs = rpath(bcfg["requests_dir"]), rpath(bcfg["runs_dir"])
    per_method = {m: scan(ss, [runs / m, req / m])["leaks"] for m in mruns}
    judge_in = scan(ss, [req / "judge"])
    shared = scan(ss, [results / "per_task.csv", results / "confusion.json"])
    S["guardrails"]["leaks"] = {"per_method": per_method, "judge_inputs": judge_in["leaks"],
                                "results_files": shared["leaks"], "total": None, "files": 0}
    text_pre = json.dumps(S, default=str) + render_tables(S, bcfg)
    in_text = None if ss is None else ss.count(text_pre)
    parts = list(per_method.values()) + [judge_in["leaks"], shared["leaks"], in_text]
    total = None if any(p is None for p in parts) else sum(parts)
    S["guardrails"]["leaks"].update(total=total, summary_and_tables=in_text,
                                    files=sum(scan(ss, [runs / m, req / m])["files"] for m in mruns)
                                    + judge_in["files"] + shared["files"] + 2,
                                    local_debug_files=scan(ss, [debug])["leaks"])
    write_json(S, results / "summary.json")
    (results / "tables.md").write_text(render_tables(S, bcfg))
    print(f"scored {len(variants)} variant(s) on {S['sets']['all']['tasks']} tasks "
          f"({S['sets']['test']['tasks']} test). Leaks: {total if total is not None else 'n/a'}. "
          f"Wrote {results}/tables.md, summary.json, per_task.csv, confusion_*.png")
    if total:
        print("LEAKS FOUND — do not share anything. Run `python -m benchmark leaks --debug-lines`.", file=sys.stderr)
        return 4
    return 0


def cmd_leaks(args, bcfg) -> int:
    ss = SensitiveStrings.load(rpath(bcfg["paths"]["sensitive_strings"]))
    if ss is None:
        print("no sensitive_strings.txt: leak check not possible", file=sys.stderr)
        return 2
    results = rpath(bcfg["paths"]["results"])
    groups = {"llm_requests": [rpath(bcfg["requests_dir"])], "method_runs": [rpath(bcfg["runs_dir"])],
              "results_shareable": [p for p in results.glob("*") if p.is_file()],
              "results_debug_local_only": [results / "debug"]}
    total = 0
    for name, paths in groups.items():
        r = scan(ss, paths)
        if name != "results_debug_local_only":
            total += r["leaks"]
        print(f"{name:<26} {r['leaks']} leak(s) in {r['files']} file(s)")
        if args.debug_lines and r["leaks"]:
            for f, lines in debug_lines(ss, paths).items():
                print(f"    {f}: sensitive_strings.txt line(s) {lines}")
    print(f"TOTAL (excluding local-only debug): {total} — {'PASS' if total == 0 else 'FAIL'}")
    return 0 if total == 0 else 4


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="benchmark")
    ap.add_argument("--config", default=None, help="benchmark config (default benchmark/config.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    sub.add_parser("freeze")
    p = sub.add_parser("run")
    p.add_argument("--export")
    p.add_argument("--allow-unfrozen", action="store_true")
    p = sub.add_parser("sweep")
    p.add_argument("--step", type=float, default=0.05)
    p.add_argument("--allow-incomplete", action="store_true", help="debugging only: sweep despite failed LLM chunks")
    p = sub.add_parser("judge-check")
    p.add_argument("action", choices=["export", "score"])
    p = sub.add_parser("score")
    p.add_argument("--allow-unfrozen", action="store_true")
    p.add_argument("--allow-incomplete", action="store_true",
                   help="debugging only: score despite failed LLM chunks; stamped INCOMPLETE")
    p.add_argument("--no-judge", action="store_true", help="skip B4 (no API calls); step metrics become n/a")
    p = sub.add_parser("leaks")
    p.add_argument("--debug-lines", action="store_true", help="print sensitive_strings.txt LINE NUMBERS per file")
    args = ap.parse_args(argv)
    bcfg = load_bench_config(args.config)
    cmds = {"validate": cmd_validate, "freeze": cmd_freeze, "run": cmd_run, "sweep": cmd_sweep,
            "judge-check": cmd_judge_check, "score": cmd_score, "leaks": cmd_leaks}
    try:
        return cmds[args.cmd](args, bcfg)
    except TaskLogError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (PrivacyLeakError, LLMConfigError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
