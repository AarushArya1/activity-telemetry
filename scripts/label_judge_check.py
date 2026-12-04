"""Hand-label the judge check in the terminal (fills `your_covers` in judge_check_items.csv).

    python scripts/label_judge_check.py              # resume where you left off
    python scripts/label_judge_check.py --restart    # start over (keeps the CSV until you answer)

For each predicted step you see the numbered true steps of its task and type the true step
numbers it covers, e.g. `1 3` or `1;3`. Enter alone = covers none.
Other keys: `b` = back one step, `q` = save and quit.

Everything stays local. The CSV is saved after every answer; progress (which rows you have
answered, since blank is also a valid answer) is kept next to it in judge_check_progress.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "results" / "debug" / "judge_check_items.csv"


def split_true(true_steps: str) -> list[str]:
    """'1. a | 2. b' -> ['a', 'b']"""
    parts = re.split(r"\s\|\s(?=\d+\.\s)", true_steps.strip())
    return [re.sub(r"^\d+\.\s*", "", p).strip() for p in parts if p.strip()]


def parse_answer(text: str, n_true: int) -> set[int] | None:
    """'1 3' / '1;3' / '1,3' -> {1, 3}; '' -> set(); None if invalid."""
    toks = [t for t in re.split(r"[\s;,]+", text.strip()) if t]
    if not all(t.isdigit() for t in toks):
        return None
    nums = {int(t) for t in toks}
    return nums if all(1 <= n <= n_true for n in nums) else None


def save(path: Path, rows: list[dict], fields: list[str]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def wrap(text: str, indent: str) -> str:
    width = max(60, shutil.get_terminal_size((100, 20)).columns - 2)
    return textwrap.fill(text, width=width, initial_indent=indent, subsequent_indent=" " * len(indent))


def main(argv: list[str] | None = None, inp=input) -> int:
    ap = argparse.ArgumentParser(description="hand-label results/debug/judge_check_items.csv")
    ap.add_argument("--file", default=str(DEFAULT))
    ap.add_argument("--restart", action="store_true")
    a = ap.parse_args(argv)
    path = Path(a.file)
    if not path.exists():
        print(f"error: {path} not found; run `python -m benchmark judge-check export` first", file=sys.stderr)
        return 2
    prog_path = path.with_name("judge_check_progress.json")
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = list(reader.fieldnames or []), list(reader)
    done: set[int] = set()
    if prog_path.exists() and not a.restart:
        done = set(json.loads(prog_path.read_text()).get("answered", []))

    i = next((k for k in range(len(rows)) if k not in done), len(rows))
    last_item = None
    while i < len(rows):
        r = rows[i]
        true = split_true(r["true_steps"])
        if r["item"] != last_item:
            n_item = sum(x["item"] == r["item"] for x in rows)
            print("\n" + "=" * 70 + f"\n{r['item']}  ({n_item} predicted step(s))\nTRUE STEPS:")
            for j, s in enumerate(true, 1):
                print(wrap(s, f"  {j:>2}. "))
            last_item = r["item"]
        print(f"\n[{len(done)}/{len(rows)} answered]  predicted step {r['predicted_step_no']}:")
        print(wrap(r["predicted_step"], "    "))
        if i in done:
            print(f"    (current answer: {r['your_covers'] or 'none'})")
        ans = inp(f"  covers which true steps (1-{len(true)}; Enter = none; b = back; q = quit)? ").strip()
        if ans.lower() == "q":
            break
        if ans.lower() == "b":
            i = max(0, i - 1)
            last_item = None
            continue
        nums = parse_answer(ans, len(true))
        if nums is None:
            print(f"  ! use numbers between 1 and {len(true)}, e.g. '1 3'")
            continue
        r["your_covers"] = ";".join(str(n) for n in sorted(nums))
        done.add(i)
        save(path, rows, fields)
        prog_path.write_text(json.dumps({"answered": sorted(done)}))
        i += 1
        while i < len(rows) and i in done:          # after going back, skip to the next unanswered row
            i += 1

    left = len(rows) - len(done)
    print(f"\nsaved {path} — {len(done)}/{len(rows)} answered"
          + ("; all done. Next: python -m benchmark judge-check score" if not left else
             f"; {left} left (run again to resume)"))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print("\nstopped; answers so far are saved — run again to resume")
        raise SystemExit(0)
