"""Synthetic fixtures for scorer tests. No real data."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from benchmark.config import load_bench_config
from benchmark.predictions import PredStep, PredTask
from benchmark.tasklog import validate
from workflow_recon.llm import LLMResponse

TZ = "America/Los_Angeles"
COLS = ["Task ID", "Date", "Label", "Start", "End", "Minutes", "Steps", "Apps / sites",
        "Repeat of (Task ID)", "Interrupted?", "Notes", "Later correction"]
A61, B61, INT, ENT = "CS 61A Notes/Homework", "CS 61B Homework/Projects", "Internship application", "Entertainment"


def row(tid, date, label, start, end, steps="", repeat="", notes="", corr=""):
    return {"Task ID": tid, "Date": date, "Label": label, "Start": start, "End": end, "Minutes": "",
            "Steps": steps, "Apps / sites": "", "Repeat of (Task ID)": repeat, "Interrupted?": "",
            "Notes": notes, "Later correction": corr}


def make_df(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLS).astype(str)


@pytest.fixture
def bcfg(tmp_path):
    return load_bench_config(overrides={
        "dev_ids": ["T01", "T02", "T03", "T04"], "test_ids": ["T05", "T06", "T07", "T08"],
        "continuations": [["T05", "T07"]], "workflow_names": {"T01": "61A work"},
        "judge_cache_dir": str(tmp_path / "judge_cache"), "requests_dir": str(tmp_path / "requests"),
        "confidence_threshold": 0.3})


@pytest.fixture
def log_rows():
    """T01/T03 repeat (dev), T05→T06→T07 block in test (T07 continues T05, T06 a break), T08 repeats T01."""
    return [
        row("T01", "Wed 11/18", A61, "12:00", "13:00", steps="1. Read slides\n2. Take notes\n3. Watch videos"),
        row("T02", "Wed 11/18", INT, "14:00", "14:30"),
        row("T03", "Thu 11/19", A61, "12:00", "12:40", steps="1. Read slides 2. Take notes", repeat="T01"),
        row("T04", "Thu 11/19", B61, "15:00", "16:00", steps="1. Code in IntelliJ"),
        row("T05", "Tue 11/24", B61, "20:00", "20:30", notes="FULL BLOCK START ", steps="1. Code"),
        row("T06", "Tue 11/24", ENT, "20:30", "20:40"),
        row("T07", "Tue 11/24", B61, "20:40", "21:00", notes="full block end"),
        row("T08", "Wed 11/25", A61, "12:00", "12:30", repeat="T01 (variant)", steps="1. Watch videos"),
    ]


@pytest.fixture
def log(log_rows, bcfg):
    return validate(make_df(log_rows), bcfg)


def pred_from_true(t, pid, label=None, shift_min=0.0, conf=0.9, repeat_of=None, steps=None) -> PredTask:
    d = pd.Timedelta(minutes=shift_min)
    s, e = t.start + d, t.end + d
    steps = steps if steps is not None else list(t.steps)
    return PredTask(task_id=pid, method="m", window_id="w", label=label or t.label, start=s, end=e,
                    confidence=conf, repeat_of=repeat_of, summary="",
                    steps=[PredStep(x, s, e, [f"S{i}"]) for i, x in enumerate(steps)],
                    evidence=[f"S{i}" for i in range(len(steps))])


class FakeProvider:
    """Judge stand-in: returns queued responses (or identity coverage) and counts calls."""
    name = "fake"
    model = "fake-judge"

    def __init__(self, responses: list[dict] | None = None):
        self.responses = list(responses or [])
        self.calls = 0

    def settings(self) -> dict[str, Any]:
        return {"provider": "fake", "model": self.model}

    def generate_json(self, system, user, schema, max_tokens):
        self.calls += 1
        if self.responses:
            return LLMResponse(data=self.responses.pop(0), model=self.model)
        n_pred = int(user.split("PREDICTED STEPS (")[1].split(")")[0])
        n_true = int(user.split("TRUE STEPS (")[1].split(")")[0])
        return LLMResponse(data={"matches": [{"predicted_step": i, "covers_true_steps": [i] if i <= n_true else []}
                                             for i in range(1, n_pred + 1)]}, model=self.model)
