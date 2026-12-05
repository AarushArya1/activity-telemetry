"""Render results (BENCHMARK_IMPLEMENTATION.md §6). Tables are generated from summary.json
by code — never hand-copied. Shareable files hold IDs, labels, times and scores only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from workflow_recon.labels import LABEL_NAMES

ROW_ORDER = ["baseline", "sequence_mining", "sequence_mining+filter", "llm", "llm+filter"]
INVENTORY_METHODS = ["sequence_mining", "llm"]


def f2(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def _cost_cell(c: dict | None) -> str:
    if not c:
        return "n/a"
    rt = c.get("runtime_s_per_day")
    parts = []
    if "usd_per_day" in c:
        parts.append("$n/a" if c["usd_per_day"] is None else f"${c['usd_per_day']:.2f}")
    parts.append("n/a" if rt is None else f"{rt:.1f} s")
    return " · ".join(parts)


def _leak_cell(n) -> str:
    return "n/a" if n is None else str(int(n))


def table2(summary: dict, which: str) -> list[str]:
    head = ("| Method | Step recall | Step precision | Repeat pairs P / R | Task precision\\* | Invented / hr\\* "
            "| Label acc. | Label macro-F1 | Task recall | Leaks | Cost / day |")
    lines = [head, "|---|---|---|---|---|---|---|---|---|---|---|"]
    leaks = summary.get("guardrails", {}).get("leaks", {}).get("per_method", {})
    for key in ROW_ORDER:
        v = summary["variants"].get(key)
        if v is None:
            continue
        m = v["method"]
        cost = _cost_cell(summary["cost"].get(m))
        if not v["available"]:
            lines.append(f"| {v['display']} | " + " | ".join(["n/a"] * 8) + f" | {_leak_cell(leaks.get(m))} | {cost} |")
            continue
        r = v[which]
        if v["has_steps"]:
            sr, sp = f2(r["b4"]["step_recall"]), f2(r["b4"]["step_precision"])
            pr = f"{f2(r['b5']['pair_precision'])} / {f2(r['b5']['pair_recall'])}"
        else:
            sr = sp = pr = "n/a"
        lines.append(" | ".join([
            f"| {v['display']}", sr, sp, pr, f2(r["b3"]["task_precision"]), f2(r["b3"]["invented_per_hr"]),
            f2(r["b1"]["accuracy"]), f2(r["b1"]["macro_f1"]), f2(r["b2"]["task_recall"]),
            _leak_cell(leaks.get(m)), cost]) + " |")
    return lines


def table1(summary: dict, key: str, bcfg: dict) -> list[str]:
    v = summary["variants"][key]
    lines = ["| Workflow | True instances | Found as repeated? | Instances linked | Avg step recall "
             "| Time: true vs predicted (min) |", "|---|---|---|---|---|---|"]
    suffix = bcfg.get("new_in_test_suffix", " *(new in test)*")
    for r in v["inventory"]["rows"]:
        inst = ", ".join(f"**{t}**" if t in r["test_ids"] else t for t in r["instances"])
        name = r["name"] + (suffix if r["new_in_test"] else "")
        lines.append(f"| {name} | {inst} | {'✓' if r['found'] else '✗'} | {r['linked']} / {len(r['instances'])} "
                     f"| {f2(r['avg_step_recall'])} | {round(r['true_min'])} vs {round(r['pred_min'])} |")
    note = (bcfg.get("invented_workflow_notes") or {}).get(key)
    n = v["inventory"]["invented_workflows"]
    lines += ["", f"**Invented workflows: {n}**" + (f" ({note})" if note else "")]
    return lines


def _fmt_block(b: dict, tz: str) -> str:
    s, e = pd.Timestamp(b["start"]).tz_convert(tz), pd.Timestamp(b["end"]).tz_convert(tz)
    return f"{s:%b} {s.day}, {s:%H:%M}–{e:%H:%M}"


def render_tables(summary: dict, bcfg: dict) -> str:
    tz = bcfg["timezone"]
    fr = summary.get("freeze", {})
    out = ["# Benchmark results", ""]
    if not fr.get("frozen", False):
        out += ["> **UNFROZEN — NOT FOR REPORTING.** " + "; ".join(fr.get("problems", [])), ""]
    if summary.get("incomplete"):
        out += ["> **INCOMPLETE — NOT FOR REPORTING.** LLM chunks failed on: "
                + "; ".join(f"{m}: {', '.join(d)}" for m, d in summary["incomplete"].items()), ""]
    dev, test = bcfg["dev_ids"], bcfg["test_ids"]
    out += [f"**Sets:** **All** = {dev[0]}–{test[-1]} (development + test). **Test** = {test[0]}–{test[-1]} only "
            f"(unseen while building the methods). Methods frozen at `{(fr.get('methods_commit') or 'n/a')[:12]}`.",
            ""]
    out += ["## Table 1 — Workflow inventory", "", "Scored on **All**. Test-set instances in **bold**.", ""]
    for key in INVENTORY_METHODS:
        if key in summary["variants"] and "inventory" in summary["variants"][key]:
            out += [f"### {summary['variants'][key]['display']}", ""] + table1(summary, key, bcfg) + [""]
    blocks = "; ".join(_fmt_block(b, tz) for b in summary["blocks"]) or "none"
    for which, title in (("all", "2a All"), ("test", "2b Test only")):
        out += [f"## Table {title}", ""] + table2(summary, which) + [""]
    out += [f"\\* Measured only in the fully logged blocks ({blocks}).",
            "In 2b, repeat pairs count only pairs that include at least one test task.", ""]

    # appendix
    out += ["## Appendix", "", "### B2 boundary error (median |Δ| minutes, matched tasks)", "",
            "| Method | Set | Matched / true | Start | End |", "|---|---|---|---|---|"]
    for key in ROW_ORDER:
        v = summary["variants"].get(key)
        if not v or not v["available"]:
            continue
        for s in ("all", "test"):
            b2 = v[s]["b2"]
            out.append(f"| {v['display']} | {s} | {b2['matched']} / {b2['true']} | "
                       f"{f2(b2['median_abs_start_err_min'])} | {f2(b2['median_abs_end_err_min'])} |")
    out += ["", "### B3 raw counts (full blocks)", ""]
    for key in ROW_ORDER:
        v = summary["variants"].get(key)
        if v and v["available"]:
            b3 = v["all"]["b3"]
            out.append(f"- {v['display']}: {b3['invented']} invented, {b3['correct']} correct "
                       f"in {b3['block_hours']:.1f} h")
    out += ["", "### Continuations (B2 note; not counted as repeats)", ""]
    for key in INVENTORY_METHODS:
        v = summary["variants"].get(key)
        if not v or "continuations" not in v:
            continue
        links = v["all"]["b5"]["continuation_links_made"]
        for c in v["continuations"]:
            br = ", ".join(f"{t} {'found' if f else 'not found'}" for t, f in zip(c["break_tasks"], c["break_found"]))
            out.append(f"- {v['display']}: {c['pair'][0]}+{c['pair'][1]} parts found {c['parts_found']}; "
                       f"break: {br or 'none logged'}; linked as repeat: {'yes' if sorted(c['pair']) in links else 'no'}")
    for key in ROW_ORDER:
        v = summary["variants"].get(key)
        if v and v.get("note"):
            out.append(f"- {v['display']}: {v['note']}")
    g = summary.get("guardrails", {})
    leaks = g.get("leaks", {})
    out += ["", "### Guardrails", ""]
    for m, c in g.get("citations", {}).items():
        if m == "llm":
            d = c.get("dropped_by_validator", {})
            out.append(f"- **Invalid citations** (LLM): {c['invalid_after_validation']} of {c['steps']} steps invalid "
                       f"after validation ({'PASS' if c['pass'] else 'FAIL'}); validator dropped "
                       f"{d.get('hallucinated_citations', 0)} nonexistent + {d.get('out_of_range_citations', 0)} "
                       f"out-of-range citations and {d.get('hallucinated_steps', 0)} of {d.get('steps_total', 0)} steps; "
                       f"{d.get('chunks_failed', 0)} chunk(s) failed")
    tot = leaks.get("total")
    out.append(f"- **Redaction leaks**: {_leak_cell(tot)} "
               f"({'PASS' if tot == 0 else ('FAIL' if tot else 'not checked: no sensitive_strings.txt')}) "
               f"across {leaks.get('files', 0)} files (LLM requests, judge inputs, runs, results)")
    for m, c in summary["cost"].items():
        extra = ""
        if "tokens" in c:
            extra = f", {c['tokens']['input_tokens']:,} in / {c['tokens']['output_tokens']:,} out tokens"
        out.append(f"- **Cost** {m}: {c['runtime_s_total']:.1f} s over {c['days']} day(s){extra}")
    j = summary.get("judge", {})
    out += ["", ("Judge: disabled (--no-judge); step metrics are n/a" if not j.get("enabled", True) else
                 f"Judge: `{j.get('model', 'n/a')}`")
            + f", prompt `judge_{j.get('prompt_version', 'n/a')}`, "
            f"{j.get('errors_unfiltered_variants', 0)} judge error(s) excluded"
            + (f", hand-check disagreement {f2(j['check']['disagreement'])} "
               f"({j['check']['disagreements']}/{j['check']['decisions']} step decisions, {j['check']['items']} tasks; "
               f"{'within' if j['check']['pass'] else 'ABOVE'} the {f2(bcfg.get('judge_check_max_disagreement'))} bar)"
               if j.get("check") else
               ", hand-check not yet done") + ".",
            f"Confidence threshold: {bcfg.get('confidence_threshold')} (chosen on the dev set).",
            "", "Limitations: one person, ~27 tasks, ~5 fully logged hours.", ""]
    return "\n".join(out)


def write_per_task(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        if not rows:
            return
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def confusion_png(cm: dict[str, dict[str, int]], title: str, path: Path) -> None:
    """True x predicted label heatmap (minutes). Row-normalised single-hue ramp; counts printed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    rows = [l for l in LABEL_NAMES if l in cm]
    pred_seen = {p for r in cm.values() for p in r}
    cols = [l for l in LABEL_NAMES if l in pred_seen or l in cm] + ["none"]
    data = [[cm.get(r, {}).get(c, 0) for c in cols] for r in rows]
    share = [[x / max(sum(row), 1) for x in row] for row in data]
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(1.0 + 0.85 * len(cols), 1.2 + 0.5 * max(len(rows), 1)), dpi=150)
    ax.imshow(share or [[0]], cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(data):
        for j, x in enumerate(row):
            if x:
                ax.text(j, i, str(x), ha="center", va="center", fontsize=8,
                        color="#ffffff" if share[i][j] > 0.55 else "#1f1f1f")
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right", fontsize=8, color="#3d3d3d")
    ax.set_yticks(range(len(rows)), rows, fontsize=8, color="#3d3d3d")
    ax.set_xticks([x - 0.5 for x in range(1, len(cols))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Predicted label", fontsize=9, color="#3d3d3d")
    ax.set_ylabel("True label", fontsize=9, color="#3d3d3d")
    fig.suptitle(f"{title}: true vs predicted label (All)", fontsize=10, color="#1f1f1f", x=0.02, ha="left")
    ax.set_title("cells = logged minutes; shade = share of the true label's minutes",
                 fontsize=8, color="#5c5c5c", loc="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str, sort_keys=False))
