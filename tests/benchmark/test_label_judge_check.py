"""scripts/label_judge_check.py on a synthetic judge-check CSV."""

import csv
import json

from scripts.label_judge_check import main, parse_answer, split_true

ROWS = [
    {"item": "item01", "true_steps": "1. open notes | 2. write summary | 3. submit",
     "predicted_step_no": "1", "predicted_step": "read notes", "your_covers": ""},
    {"item": "item01", "true_steps": "1. open notes | 2. write summary | 3. submit",
     "predicted_step_no": "2", "predicted_step": "submit form", "your_covers": ""},
    {"item": "item02", "true_steps": "1. check mail", "predicted_step_no": "1",
     "predicted_step": "browse news", "your_covers": ""},
]


def _csv(tmp_path):
    p = tmp_path / "judge_check_items.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ROWS[0]))
        w.writeheader()
        w.writerows(ROWS)
    return p


def _read(p):
    return [r["your_covers"] for r in csv.DictReader(open(p))]


def test_parsing():
    assert split_true("1. a | 2. b x | 3. c") == ["a", "b x", "c"]
    assert parse_answer("1 3", 3) == {1, 3} and parse_answer("1;3", 3) == {1, 3} and parse_answer("", 3) == set()
    assert parse_answer("4", 3) is None and parse_answer("x", 3) is None


def test_label_back_invalid_and_resume(tmp_path, capsys):
    p = _csv(tmp_path)
    answers = iter(["1 2", "9", "b", "1", "q"])           # row1=1;2, invalid, back, row1=1, quit
    assert main(["--file", str(p)], inp=lambda _: next(answers)) == 0
    assert _read(p) == ["1", "", ""]
    answers = iter(["3", ""])                              # resume at row 2: covers 3; row 3: none
    main(["--file", str(p)], inp=lambda _: next(answers))
    assert _read(p) == ["1", "3", ""]
    assert json.loads((tmp_path / "judge_check_progress.json").read_text())["answered"] == [0, 1, 2]
    assert "all done" in capsys.readouterr().out
