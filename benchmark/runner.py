"""Run every method on the same windows (BENCHMARK_IMPLEMENTATION.md §4).

Uses workflow_recon's pipeline unchanged. The task log is read here for exactly what the
normal CLI uses it for — dropping time inside "Private" tasks — plus, only if
`days: logged`, choosing which days to run. No task-log content ever reaches a method.

Reproducibility: the benchmark runs directory is wiped first, so each method's
repeat-detection history comes only from this run (oldest day first).
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path


from workflow_recon.config import REPO_ROOT, load_config, resolve_path
from workflow_recon.io import run_path
from workflow_recon.load import load_events, load_task_log
from workflow_recon.pipeline import make_provider, prepare_window, private_intervals, run_methods
from workflow_recon.windows import select_windows

from .config import rpath
from .freeze import FreezeStatus
from .leaks import SensitiveStrings
from .providers import LoggingProvider
from .scrub import scrub_events


def _safe_wipe(d: Path, allowed_root: Path) -> None:
    d = d.resolve()
    if allowed_root.resolve() not in d.parents:
        raise RuntimeError(f"refusing to wipe {d}: benchmark output dirs must live under outputs/")
    if d.exists():
        shutil.rmtree(d)


def run_all(bcfg: dict, freeze: FreezeStatus, method_cfg: dict | None = None, export: str | None = None,
            log=print, llm_provider=None, allowed_root: Path | None = None) -> dict:
    """`llm_provider` replaces the configured provider (tests); `allowed_root` bounds what may be wiped."""
    allowed_root = allowed_root or REPO_ROOT / "outputs"
    cfg = method_cfg or load_config()
    runs_dir = rpath(bcfg["runs_dir"])
    req_dir = rpath(bcfg["requests_dir"])
    methods = list(bcfg["methods"])
    tz = cfg["timezone"]

    events = load_events(rpath(export or bcfg["paths"]["export"]), tz, resolve_path(cfg, "cache_dir"))
    sensitive = SensitiveStrings.load(rpath(bcfg["paths"]["sensitive_strings"]))
    if sensitive is None:
        log("warning: no sensitive_strings.txt — input is not scrubbed, requests are not pre-checked, "
            "and leaks will report n/a")
    scrub_counts: dict[str, int] = {}
    if bcfg.get("scrub_sensitive", True):
        events, scrub_counts = scrub_events(events, sensitive)
        log(f"scrubbed {sum(scrub_counts.values())} sensitive-string occurrence(s) from the input")
    tl_path = rpath(bcfg["paths"]["task_log"])
    task_log = load_task_log(tl_path, tz) if tl_path.exists() else None
    priv = private_intervals(task_log)

    windows = sorted(select_windows(events, cfg), key=lambda w: w.start)
    if bcfg.get("days", "all") == "logged":
        if task_log is None:
            raise FileNotFoundError("days: logged needs the task log")
        spans = list(zip(task_log["start_utc"], task_log["end_utc"]))
        windows = [w for w in windows if any(s < w.end.tz_convert("UTC") and e > w.start.tz_convert("UTC")
                                             for s, e in spans)]

    _safe_wipe(runs_dir, allowed_root)
    for m in methods:
        _safe_wipe(req_dir / m, allowed_root)
    provider = None
    if "llm" in methods:
        provider = LoggingProvider(llm_provider or make_provider(cfg), req_dir / "llm", sensitive, bcfg.get("block_on_leak", True))

    manifest = {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "freeze": freeze.as_dict(), "window_mode": cfg["window"]["mode"],
                "days": bcfg.get("days", "all"),
                "scrub": {"enabled": bool(bcfg.get("scrub_sensitive", True)), "replacements": scrub_counts},
                "windows": []}
    failed: dict[str, int] = {}
    for w in windows:
        prep = prepare_window(events, w, cfg, priv)
        row = {"window_id": w.window_id, "segments": int(len(prep.segments)), "runtime_s": {}}
        if prep.segments.empty:
            row["skipped"] = "no activity"
            manifest["windows"].append(row)
            continue
        for m in methods:
            if provider is not None:
                provider.context = w.window_id
            t0 = time.perf_counter()
            run = run_methods(prep, cfg, [m], provider=provider, save=True, runs_dir=runs_dir)[m]
            dt = time.perf_counter() - t0
            run.params["benchmark"] = {"methods_commit": freeze.tag_commit, "frozen": freeze.ok,
                                       "runtime_s": round(dt, 3)}
            p = run_path(runs_dir, m, w.window_id)
            p.write_text(run.model_dump_json(indent=2))
            row["runtime_s"][m] = round(dt, 3)
            nf = int((run.params.get("stats") or {}).get("chunks_failed", 0) or 0)
            if nf:
                failed[w.window_id] = failed.get(w.window_id, 0) + nf
            log(f"  {w.window_id} {m:<16} {len(run.tasks):>3} tasks  {dt:6.1f}s"
                + (f"  ({len(run.warnings)} warning(s))" if run.warnings else ""))
        manifest["windows"].append(row)
        if failed.get(w.window_id) and bcfg.get("stop_on_failed_chunk", True):
            # later days' prompts include this day's tasks, so continuing would only produce
            # calls that must be redone; stop here and let a re-run resume from the cache
            manifest["stopped_early_at"] = w.window_id
            log(f"stopping: LLM chunk(s) failed on {w.window_id}; re-run to resume from the cache")
            break
    if provider is not None:
        manifest["llm_requests"] = {"calls": provider.calls, "served_from_cache": provider.cached_calls,
                                    "usage": provider.usage}
    manifest["llm_chunks_failed"] = failed
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = runs_dir / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2))
    return manifest
