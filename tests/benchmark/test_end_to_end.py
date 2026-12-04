"""Runner -> scorer -> report on the synthetic export (no real data, no API calls)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark.config import load_bench_config
from benchmark.freeze import FreezeStatus
from benchmark.judge import make_judge
from benchmark.leaks import PrivacyLeakError, SensitiveStrings, scan
from benchmark.predictions import build_variants, load_method_runs
from benchmark.report import render_tables
from benchmark.runner import run_all
from benchmark.score import score
from benchmark.tasklog import load_and_validate
from workflow_recon.config import load_config
from workflow_recon.llm import LLMResponse

from .conftest import FakeProvider

FIX = Path(__file__).resolve().parents[1] / "fixtures"


class EmptyLLM:
    """Stands in for the method's LLM: records prompts, predicts no tasks."""
    name, model = "fake", "fake-llm"

    def __init__(self):
        self.prompts = []

    def settings(self):
        return {"provider": "fake", "model": self.model}

    def generate_json(self, system, user, schema, max_tokens):
        self.prompts.append(user)
        return LLMResponse(data={"tasks": []}, model=self.model, usage={"input_tokens": 100, "output_tokens": 10})


@pytest.fixture
def setup(tmp_path):
    out = tmp_path / "outputs"
    (tmp_path / "ss.txt").write_text("Zyxwq Plumtree\n")
    bcfg = load_bench_config(overrides={
        "dev_ids": ["F01", "F02", "F03", "F04", "F05", "F06"], "test_ids": ["F07", "F08", "F09", "F10"],
        "continuations": [["F04", "F06"]], "workflow_names": {"F01": "61A", "F02": "Internship"},
        "runs_dir": str(out / "runs"), "requests_dir": str(out / "req"),
        "judge_cache_dir": str(tmp_path / "jc"),
        "price_table": {"fake-llm": {"input_per_mtok": 1.0, "output_per_mtok": 10.0}},
        "paths": {"task_log": str(FIX / "fake_task_log.csv"), "export": str(FIX / "fake_export.json"),
                  "sensitive_strings": str(tmp_path / "ss.txt"), "results": str(tmp_path / "results")}})
    cfg = load_config(overrides={"paths": {"cache_dir": str(tmp_path / "cache"), "redact_terms_file": None},
                                 "redact": {"use_presidio": False}})
    fz = FreezeStatus(False, "methods-v1", None, None, ["test"])
    return bcfg, cfg, fz, out


def test_run_and_score_synthetic(setup):
    bcfg, cfg, fz, out = setup
    llm = EmptyLLM()
    man = run_all(bcfg, fz, method_cfg=cfg, llm_provider=llm, allowed_root=out.parent, log=lambda *_: None)
    ran = [w["window_id"] for w in man["windows"] if "skipped" not in w]
    assert ran == ["2026-12-01", "2026-12-02"]
    # every LLM request was logged locally, and the methods never saw the task log's labels/steps
    logged = sorted((out / "req" / "llm").glob("*.txt"))
    assert len(logged) == len(llm.prompts) >= 2
    assert all("Continuation of F04" not in p for p in llm.prompts)

    log = load_and_validate(bcfg["paths"]["task_log"], bcfg)
    mruns = {m: load_method_runs(bcfg["runs_dir"], m) for m in bcfg["methods"]}
    assert all(r.params["benchmark"]["runtime_s"] >= 0 for mr in mruns.values() for r in mr.runs)
    variants = build_variants(mruns, {m: 0.3 for m in mruns})
    judge = make_judge(bcfg, cfg, None, provider=FakeProvider())[0]
    res = score(log, variants, mruns, bcfg, judge)
    S = res.summary
    sm = S["variants"]["sequence_mining"]["all"]
    assert sm["b2"]["task_recall"] > 0.5 and sm["b1"]["accuracy"] > 0.5     # sanity on synthetic data
    assert S["variants"]["llm"]["all"]["b2"]["task_recall"] == 0.0
    assert S["cost"]["llm"]["usd_total"] == pytest.approx(len(llm.prompts) * (100 / 1e6 + 10 * 10 / 1e6))
    assert S["guardrails"]["citations"]["llm"]["pass"]

    S["freeze"] = fz.as_dict()
    S["guardrails"]["leaks"] = {"per_method": {}, "total": 0, "files": 0}
    md = render_tables(S, bcfg)
    assert "UNFROZEN" in md and "| Sequence mining + conf. filter |" in md and "Table 2b Test only" in md
    assert "**F07**" in md                                        # test instance in bold
    json.dumps(S, default=str)
    # per-task rows carry no free text
    assert set(res.per_task[0]) == {"task_id", "set", "label", "variant", "matched_pred_id", "iou",
                                    "abs_start_err_min", "abs_end_err_min", "n_true_steps", "step_recall",
                                    "step_precision", "judge_status"}
    ss = SensitiveStrings.load(bcfg["paths"]["sensitive_strings"])
    assert scan(ss, [out])["leaks"] == 0


def test_rerun_is_reproducible(setup):
    bcfg, cfg, fz, out = setup
    quiet = lambda *_: None
    run_all(bcfg, fz, method_cfg=cfg, llm_provider=EmptyLLM(), allowed_root=out.parent, log=quiet)
    first = {p.name: json.loads(p.read_text())["tasks"] for p in (out / "runs" / "sequence_mining").glob("2*.json")
             if "sidecar" not in p.name}
    run_all(bcfg, fz, method_cfg=cfg, llm_provider=EmptyLLM(), allowed_root=out.parent, log=quiet)
    second = {p.name: json.loads(p.read_text())["tasks"] for p in (out / "runs" / "sequence_mining").glob("2*.json")
              if "sidecar" not in p.name}
    assert first == second


def test_request_with_sensitive_string_is_blocked(setup):
    """Second line of defence: with input scrubbing off, the pre-send guard still blocks."""
    bcfg, cfg, fz, out = setup
    bcfg["scrub_sensitive"] = False
    Path(bcfg["paths"]["sensitive_strings"]).write_text("Aggregation Functions\n")   # appears in a synthetic title
    llm = EmptyLLM()
    with pytest.raises(PrivacyLeakError) as e:
        run_all(bcfg, fz, method_cfg=cfg, llm_provider=llm, allowed_root=out.parent, log=lambda *_: None)
    assert "Aggregation" not in str(e.value) and "line(s) [1]" in str(e.value)
    assert llm.prompts == [] and not list((out / "req" / "llm").glob("*.txt"))


def test_input_is_scrubbed_before_methods(setup):
    bcfg, cfg, fz, out = setup
    Path(bcfg["paths"]["sensitive_strings"]).write_text("# names\nAggregation Functions\n")
    llm = EmptyLLM()
    m = run_all(bcfg, fz, method_cfg=cfg, llm_provider=llm, allowed_root=out.parent, log=lambda *_: None)
    assert m["scrub"]["enabled"] and m["scrub"]["replacements"]["title"] > 0
    assert llm.prompts and not any("Aggregation Functions" in p for p in llm.prompts)
    assert any("<PERSON>" in p for p in llm.prompts)
    ss = SensitiveStrings.load(bcfg["paths"]["sensitive_strings"])
    assert scan(ss, [out / "runs", out / "req"])["leaks"] == 0


def test_wipe_refuses_outside_allowed_root(setup, tmp_path):
    bcfg, cfg, fz, out = setup
    bcfg["runs_dir"] = str(tmp_path / "elsewhere")
    with pytest.raises(RuntimeError, match="refusing to wipe"):
        run_all(bcfg, fz, method_cfg=cfg, llm_provider=EmptyLLM(), allowed_root=out, log=lambda *_: None)


class QuotaLLM(EmptyLLM):
    """Fails every call the way an exhausted Gemini quota does."""

    def generate_json(self, system, user, schema, max_tokens):
        from workflow_recon.llm import LLMError
        raise LLMError("Gemini quota exhausted (429) after retries")


def test_failed_chunks_are_recorded_and_block_scoring(setup):
    from benchmark.cli import _completeness_gate, failed_chunks
    bcfg, cfg, fz, out = setup
    bcfg["stop_on_failed_chunk"] = False
    man = run_all(bcfg, fz, method_cfg=cfg, llm_provider=QuotaLLM(), allowed_root=out.parent, log=lambda *_: None)
    assert set(man["llm_chunks_failed"]) == {"2026-12-01", "2026-12-02"}
    mruns = {m: load_method_runs(bcfg["runs_dir"], m) for m in bcfg["methods"]}
    assert failed_chunks(mruns) == {"llm": ["2026-12-01", "2026-12-02"]}
    with pytest.raises(SystemExit) as e:
        _completeness_gate(mruns, type("A", (), {"allow_incomplete": False})(), bcfg)
    assert e.value.code == 5
    assert _completeness_gate(mruns, type("A", (), {"allow_incomplete": True})(), bcfg)


def test_run_stops_at_first_failed_day_and_gate_catches_missing_days(setup):
    from benchmark.cli import _completeness_gate
    bcfg, cfg, fz, out = setup
    bcfg["stop_on_failed_chunk"] = True
    man = run_all(bcfg, fz, method_cfg=cfg, llm_provider=QuotaLLM(), allowed_root=out.parent, log=lambda *_: None)
    assert man["stopped_early_at"] == "2026-12-01" and len(man["windows"]) == 1
    mruns = {m: load_method_runs(bcfg["runs_dir"], m) for m in bcfg["methods"]}
    bad = _completeness_gate(mruns, type("A", (), {"allow_incomplete": True})(), bcfg)
    assert "stopped early" in bad["run"][0]


def test_clean_run_records_no_failed_chunks(setup):
    bcfg, cfg, fz, out = setup
    man = run_all(bcfg, fz, method_cfg=cfg, llm_provider=EmptyLLM(), allowed_root=out.parent, log=lambda *_: None)
    assert man["llm_chunks_failed"] == {}
