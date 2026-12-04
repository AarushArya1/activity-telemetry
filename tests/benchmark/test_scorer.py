"""Scorer tests (BENCHMARK_IMPLEMENTATION.md §7). Synthetic data only."""

from __future__ import annotations

import pandas as pd
import pytest

from benchmark import metrics as M
from benchmark.judge import make_judge
from benchmark.leaks import SensitiveStrings, scan
from benchmark.predictions import MethodRuns, Variant
from benchmark.score import score
from benchmark.tasklog import TaskLogError, parse_steps, validate
from workflow_recon.config import load_config

from .conftest import A61, B61, ENT, FakeProvider, make_df, pred_from_true, row


def _variant(tasks, key="m", has_steps=True):
    return Variant(key, key, key, False, None, tasks, has_steps)


def _score(log, bcfg, tasks, judge=None, has_steps=True):
    mr = {"m": MethodRuns("m", [], tasks)}
    return score(log, [_variant(tasks, has_steps=has_steps)], mr, bcfg, judge).summary["variants"]["m"]


def _judge(bcfg, provider):
    cfg = load_config(overrides={"redact": {"use_presidio": False}, "paths": {"redact_terms_file": None}})
    return make_judge(bcfg, cfg, None, provider=provider)[0]


# ------------------------------------------------------------------ task log parsing

def test_full_block_trailing_space_and_case(log):
    assert len(log.blocks) == 1
    b = log.blocks[0]
    assert b.task_ids == ["T05", "T06", "T07"]
    assert b.hours == pytest.approx(1.0)


def test_timezones_local_midnight_and_utc_midnight(bcfg):
    # 15:30–16:30 PST = 23:30–00:30 UTC (crosses UTC midnight); 23:30–00:15 crosses local midnight
    lg = validate(make_df([row("T01", "11/18/2026", A61, "15:30", "16:30"),
                           row("T02", "Wed 11/18", ENT, "23:30", "00:15")]), bcfg)
    t1, t2 = lg.tasks["T01"], lg.tasks["T02"]
    assert t1.start == pd.Timestamp("2026-11-18T23:30Z") and t1.end == pd.Timestamp("2026-11-19T00:30Z")
    assert t1.minutes == 60
    assert t2.start == pd.Timestamp("2026-11-19T07:30Z") and t2.end == pd.Timestamp("2026-11-19T08:15Z")
    assert t2.minutes == 45


def test_validation_fails_loudly(bcfg):
    bad = [row("T01", "Wed 11/18", "CS61A", "12:00", "13:00"),          # unknown label
           row("T02", "Wed 11/18", A61, "12:30", "13:30"),              # overlaps T01 by 30 min
           row("T03", "Wed 11/18", A61, "14:00", "15:00", repeat="T04"),  # repeat of later task
           row("T04", "Wed 11/18", A61, "16:00", "17:00"),
           row("T04", "Wed 11/18", A61, "18:00", "19:00"),              # duplicate id
           row("T99", "Wed 11/18", A61, "20:00", "21:00")]              # not in dev/test
    with pytest.raises(TaskLogError) as e:
        validate(make_df(bad), bcfg)
    msg = str(e.value)
    for needle in ("unknown label", "duplicate", "neither dev_ids", "not an earlier task"):
        assert needle in msg
    # unknown label row is rejected before the overlap check; T02 alone has no conflict then
    assert "row 2 (T01)" in msg


def test_block_gap_detected(bcfg):
    rows = [row("T01", "Wed 11/18", A61, "12:00", "12:30", notes="FULL BLOCK START"),
            row("T02", "Wed 11/18", A61, "12:35", "13:00", notes="FULL BLOCK END")]
    with pytest.raises(TaskLogError, match="unlogged gap of 5 min"):
        validate(make_df(rows), bcfg)


def test_later_correction_applied_and_free_text_rejected(bcfg):
    lg = validate(make_df([row("T01", "Wed 11/18", A61, "12:00", "13:00", corr="End: 13:20; Label: Other")]), bcfg)
    assert lg.tasks["T01"].minutes == 80 and lg.tasks["T01"].label == "Other" and lg.tasks["T01"].corrected
    with pytest.raises(TaskLogError, match="Later correction"):
        validate(make_df([row("T01", "Wed 11/18", A61, "12:00", "13:00", corr="actually ended later")]), bcfg)


def test_excluded_label_repeat_dropped(bcfg):
    lg = validate(make_df([row("T01", "Wed 11/18", ENT, "12:00", "12:10"),
                           row("T02", "Thu 11/19", ENT, "12:00", "12:10", repeat="T01")]), bcfg)
    assert lg.tasks["T02"].repeat_of is None and not lg.workflows and not lg.true_pairs
    assert any("dropped Repeat of" in x for x in lg.log)


def test_parse_steps():
    assert parse_steps("1. **Read** the slides\n2. Take notes&#32;in blank.page\n   (continued)") == \
        ["Read the slides", "Take notes in blank.page (continued)"]
    assert parse_steps("1. Build tiles (Project 5B. v2. stuff) 2. Commit") == \
        ["Build tiles (Project 5B. v2. stuff)", "Commit"]
    assert parse_steps("") == []


# ------------------------------------------------------------------ §7 table

def test_identical_predictions_score_one(log, bcfg):
    preds = [pred_from_true(t, f"P{i}") for i, t in enumerate(log.tasks.values())]
    # link repeats the same way the truth does (and the continuation, which must be ignored)
    ids = {t.task_id: f"P{i}" for i, t in enumerate(log.tasks.values())}
    for p in preds:
        tid = next(k for k, v in ids.items() if v == p.task_id)
        if tid in ("T03", "T08"):
            p.repeat_of = ids["T01"]
    v = _score(log, bcfg, preds, judge=_judge(bcfg, FakeProvider()))
    for s in ("all", "test"):
        r = v[s]
        assert r["b1"]["accuracy"] == 1.0 and r["b1"]["macro_f1"] == 1.0
        assert r["b2"]["task_recall"] == 1.0
        assert r["b3"]["task_precision"] == 1.0 and r["b3"]["invented"] == 0
        assert r["b4"]["step_recall"] == 1.0 and r["b4"]["step_precision"] == 1.0
        assert r["b5"]["pair_precision"] == 1.0 and r["b5"]["pair_recall"] == 1.0
    row_ = v["inventory"]["rows"][0]
    assert row_["linked"] == 3 and row_["found"] and v["inventory"]["invented_workflows"] == 0


def test_no_predictions(log, bcfg):
    v = _score(log, bcfg, [])
    r = v["all"]
    assert r["b1"]["accuracy"] == 0.0 and r["b2"]["task_recall"] == 0.0
    assert r["b3"]["task_precision"] is None            # n/a, not 0
    assert r["b3"]["invented_per_hr"] == 0.0
    assert r["b5"]["pair_precision"] is None and r["b5"]["pair_recall"] == 0.0
    assert r["b4"]["step_recall"] is None


def test_shift_ten_minutes(log, bcfg):
    t = log.tasks["T01"]
    p = pred_from_true(t, "P1", shift_min=10)
    assert M.iou(t.start.timestamp(), t.end.timestamp(), p.start.timestamp(), p.end.timestamp()) == pytest.approx(50 / 70)
    m = M.match_tasks([t], [p])
    assert m["T01"].d_start_min == pytest.approx(10) and m["T01"].d_end_min == pytest.approx(10)


def test_split_into_three_pieces(log, bcfg):
    t = log.tasks["T05"]       # 30 min, inside the full block
    pieces = []
    for k in range(3):
        p = pred_from_true(t, f"P{k}")
        p.start, p.end = t.start + pd.Timedelta(minutes=10 * k), t.start + pd.Timedelta(minutes=10 * (k + 1))
        pieces.append(p)
    assert len(M.match_tasks([t], pieces)) == 0     # each piece IoU = 1/3
    big = pred_from_true(t, "PB")
    big.end = t.start + pd.Timedelta(minutes=20)    # IoU 2/3
    m = M.match_tasks([t], [big] + pieces[2:])
    assert list(m.values())[0].pred_id == "PB" and len(m) == 1
    # pieces labelled wrongly inside the block are invented
    wrong = [pred_from_true(t, f"W{k}", label=A61) for k in range(3)]
    b3 = M.b3_scores(log.blocks, log, wrong)
    assert b3["invented"] == 3 and b3["task_precision"] == 0.0


def test_wrong_label_perfect_times(log, bcfg):
    preds = [pred_from_true(t, f"P{i}", label="Other") for i, t in enumerate(log.tasks.values())]
    v = _score(log, bcfg, preds)
    assert v["all"]["b2"]["matched"] == 0 and v["all"]["b1"]["accuracy"] == 0.0


def test_repeat_chain_three_pairs(log):
    assert log.true_pairs == {frozenset(p) for p in (("T01", "T03"), ("T01", "T08"), ("T03", "T08"))}
    # predicted chain A -> B -> C (each linking the previous) is also one group of 3
    ts = [log.tasks[x] for x in ("T01", "T03", "T08")]
    preds = [pred_from_true(ts[0], "A"), pred_from_true(ts[1], "B", repeat_of="A"),
             pred_from_true(ts[2], "C", repeat_of="B")]
    assert M.predicted_pairs(preds, M.match_tasks(ts, preds)) == log.true_pairs


def test_continuation_predicted_as_repeat_is_ignored(log, bcfg):
    t5, t7 = log.tasks["T05"], log.tasks["T07"]
    preds = [pred_from_true(t5, "P5"), pred_from_true(t7, "P7", repeat_of="P5")]
    v = _score(log, bcfg, preds)
    b5 = v["all"]["b5"]
    assert b5["predicted_pairs"] == 0 and b5["pair_precision"] is None   # neither right nor wrong
    assert b5["continuation_links_made"] == [["T05", "T07"]]
    assert v["continuations"][0]["break_tasks"] == ["T06"]


def test_test_only_pairs_need_a_test_task(log, bcfg):
    ts = [log.tasks[x] for x in ("T01", "T03")]
    preds = [pred_from_true(ts[0], "A"), pred_from_true(ts[1], "B", repeat_of="A")]
    v = _score(log, bcfg, preds)
    assert v["all"]["b5"]["correct_pairs"] == 1
    assert v["test"]["b5"]["predicted_pairs"] == 0 and v["test"]["b5"]["true_pairs"] == 2


def test_judge_out_of_range_reasked_then_error(log, bcfg):
    bad = {"matches": [{"predicted_step": 1, "covers_true_steps": [9]}]}
    prov = FakeProvider([bad, bad])
    t = log.tasks["T04"]
    v = _score(log, bcfg, [pred_from_true(t, "P4", steps=["Code in IntelliJ"])], judge=_judge(bcfg, prov))
    assert prov.calls == 2                       # asked, then re-asked once
    assert v["all"]["b4"]["judge_errors"] == 1 and v["all"]["b4"]["tasks_scored"] == 0
    # a valid second answer is accepted
    prov2 = FakeProvider([bad, {"matches": [{"predicted_step": 1, "covers_true_steps": [1]}]}])
    bcfg2 = {**bcfg, "judge_cache_dir": bcfg["judge_cache_dir"] + "2"}
    v2 = _score(log, bcfg2, [pred_from_true(t, "P4", steps=["Code in IntelliJ"])], judge=_judge(bcfg2, prov2))
    assert v2["all"]["b4"]["step_recall"] == 1.0 and v2["all"]["b4"]["judge_errors"] == 0


def test_step_scores_partial():
    # T11 example: one predicted step covering 1 of 5 true steps
    s = M.step_score(5, [[4]])
    assert s.recall == pytest.approx(0.2) and s.precision == 1.0
    s = M.step_score(2, [[0, 1], [], [1]])
    assert s.recall == 1.0 and s.precision == pytest.approx(2 / 3)


def test_judge_cache_makes_rescoring_free(log, bcfg):
    t = log.tasks["T04"]
    preds = [pred_from_true(t, "P4", steps=["Code in IntelliJ"])]
    p1 = FakeProvider()
    _score(log, bcfg, preds, judge=_judge(bcfg, p1))
    p2 = FakeProvider()
    _score(log, bcfg, preds, judge=_judge(bcfg, p2))
    assert p1.calls == 1 and p2.calls == 0


def test_leak_check_counts_without_printing(tmp_path, capsys):
    secret = "Zyxwq Plumtree"
    (tmp_path / "ss.txt").write_text(f"# comment\n{secret}\n")
    ss = SensitiveStrings.load(tmp_path / "ss.txt")
    d = tmp_path / "out"
    d.mkdir()
    (d / "a.json").write_text('{"title": "chat with zyxwq plumtree"}')
    (d / "b.txt").write_text("nothing here; zyxwq plumtreeX is a different word")
    r = scan(ss, [d])
    assert r["leaks"] == 1 and r["files_with_leaks"] == 1
    assert secret.lower() not in capsys.readouterr().out.lower()
    assert ss.lines_hit("Zyxwq Plumtree") == [2]
    assert scan(None, [d])["leaks"] is None


def test_b1_slot_assignment_and_none(log):
    t = log.tasks["T02"]   # 30 min Internship
    p = pred_from_true(t, "P")
    p.end = t.start + pd.Timedelta(minutes=10)
    slots = M.label_slots([t], [p])
    assert len(slots.true_id) == 30
    assert slots.pred_label.count(t.label) == 10 and slots.pred_label.count(M.NONE) == 20
    r = M.b1_scores(slots, {"T02"})
    assert r["accuracy"] == pytest.approx(1 / 3)


def test_confidence_filter_variant_dropped_without_confidence(log):
    from benchmark.predictions import build_variants
    t = log.tasks["T01"]
    mr = {"llm": MethodRuns("llm", [], [pred_from_true(t, "P", conf=None)])}
    vs = build_variants(mr, {"llm": 0.3})
    assert [v.key for v in vs] == ["llm", "llm+filter"] and not vs[1].available


def test_continuation_link_is_not_an_invented_workflow(log, bcfg):
    t5, t7, t6 = log.tasks["T05"], log.tasks["T07"], log.tasks["T06"]
    preds = [pred_from_true(t5, "P5"), pred_from_true(t7, "P7", repeat_of="P5")]
    assert _score(log, bcfg, preds)["inventory"]["invented_workflows"] == 0
    # but two wrongly-labelled verifiable tasks linked together are invented
    bad = [pred_from_true(t6, "X1", label=B61), pred_from_true(log.tasks["T02"], "X2", label=B61, repeat_of="X1")]
    assert _score(log, bcfg, bad)["inventory"]["invented_workflows"] == 1


def test_scrub_matches_leak_rule_including_urls_and_underscores():
    import pandas as pd
    from benchmark.leaks import SensitiveStrings
    from benchmark.scrub import scrub_events
    ss = SensitiveStrings([(1, "Zeph Quayle"), (2, "zq77"), (3, "qxuser")])
    ev = pd.DataFrame({"title": ["chat with zeph quayle", "qxuser_resume.pdf", "Notes"],
                       "url": ["https://www.google.com/search?q=Zeph+Quayle", "https://instagram.com/stories/zq77/123",
                               None],
                       "domain": ["google.com", "instagram.com", None], "app": ["Chrome", "Preview", "Notes"]})
    out, counts = scrub_events(ev, ss)
    text = " ".join(str(v) for v in out[["title", "url"]].to_numpy().ravel())
    assert ss.count(text) == 0 and counts["title"] == 2 and counts["url"] == 2
    assert "zeph" not in text.lower() and list(out["domain"])[:2] == ["google.com", "instagram.com"]
    assert out.loc[2, "title"] == "Notes"
