# Benchmark Implementation Guide

How to implement and run the benchmark in `BENCHMARK_PLAN.md` correctly, reproducibly and securely. Written for an AI coding agent. Read `PROJECT_CONTEXT.md` (data formats, `MethodRun` schema) and `BENCHMARK_PLAN.md` §0 (the exact tables to produce) first.

**Status:** everything below can be built now. The only missing input is the final task log with all test tasks (T18 to ~T27). Build and test the scorer on synthetic data and T01–T23; run the real benchmark once the log is final.

---

## 1. Ground rules (non-negotiable)

1. **Methods are frozen.** Nothing in `src/workflow_recon/` (cleaning, redaction, methods, prompts, config values they read) changes after the freeze tag. All benchmark code lives in a separate `benchmark/` package.
2. **Methods never see the task log.** The task log is read only by `benchmark/`. Methods get activity windows + label taxonomy only.
3. **Raw data never leaves the machine except redacted text sent to the LLM API.** Nothing raw is committed, printed in shared logs, or put in result files.
4. **Every number is reproducible.** Same commit + same data + same cache ⇒ identical results.

---

## 2. Freeze before scoring

- [ ] Commit the methods and tag it: `git tag methods-v1`. Record the hash in `benchmark/config.yaml` (`methods_commit`).
- [ ] **Choose the confidence threshold on the development set only** (T01–T17): pick the cutoff that best trades invented tasks against task recall there, write it to `benchmark/config.yaml` (`confidence_threshold`), commit. Never change it after seeing test results.
- [ ] Add a check that fails the run if `git diff methods-v1 -- src/workflow_recon/ prompts/` is non-empty, or if the working tree is dirty.
- [ ] Check both methods output `confidence` on every task. If a method doesn't, its "+ conf. filter" row is dropped (record that in the results, don't invent a score).

---

## 3. Inputs and validation

### 3.1 Files (all under `data/`, gitignored)
| File | Source |
|---|---|
| `aw-buckets-export.json` | Fresh "export all" from ActivityWatch after the last test task |
| `task_log.csv` | Task Log tab exported as CSV after the last test task |
| `sensitive_strings.txt` | Hand-made list of known sensitive strings (contact and chat names, email addresses, order IDs), one per line. Used only for the leak check |

### 3.2 `benchmark/config.yaml`
```yaml
methods_commit: <hash>
confidence_threshold: 0.30           # set from dev set only
dev_ids:  [T01, ..., T17]
test_ids: [T18, ..., T27]            # fill in once the log is final
timezone: America/Los_Angeles
slot_seconds: 60
iou_threshold: 0.5
exclude_repeat_labels: [Entertainment, Private, Other]   # never form true repeat pairs
continuations: [[T15, T17], [T18, T20]]                  # same sitting, not repeats
workflow_names:                     # display names for Table 1, keyed by first instance
  T03: Internship application
  T01: 61A lecture review
  T09: 61A homework / project
  T11: 61B Project 5B
  T06: Dart (startup) work
  T25: Orcapo benchmark work         # update to the real first Orcapo test task
judge_model: <model id>
judge_prompt_version: v1
price_table: {<model id>: {input_per_mtok: ..., output_per_mtok: ...}}
```

### 3.3 Parse and validate the task log (fail loudly on any error)
- Parse `Date` + `Start` / `End` as **America/Los_Angeles** local times, then convert to UTC. A task whose End is earlier than its Start crosses midnight: add one day to End.
- If **Later correction** is filled in for a row, apply it, and log which rows were corrected.
- Checks:
  - Task IDs are unique and every ID is in `dev_ids` or `test_ids`.
  - `End > Start` after the midnight rule.
  - Every label is in the taxonomy (exact string match after trimming).
  - `Repeat of` points to an existing, **earlier** task ID.
  - No two tasks overlap by more than 1 minute.
  - **Full blocks:** find `FULL BLOCK START` / `FULL BLOCK END` markers in Notes after trimming whitespace and uppercasing. Each START must pair with the next END. Inside a block, no unlogged gap is longer than 2 minutes. Current blocks: Nov 25 T18–T20, Dec 1 T21–T23.
- Drop `Repeat of` links whose task label is in `exclude_repeat_labels` (e.g. the T22 → T16 Entertainment link). Log it.
- Steps: split the multi-line Steps text into a list on lines beginning with `<number>.`. Strip markdown and HTML entities (e.g. `&#32;`).

### 3.4 Workflow groups (ground truth for B5 and Table 1)
- Union-find over `Repeat of` links. Each group with ≥ 2 tasks is a **workflow**, named by `workflow_names[first instance]`.
- Continuations (`config.continuations`) are not repeats: they are excluded from true pairs, and predicted links between them are ignored (counted neither right nor wrong).

---

## 4. Running the methods

- Run every method (baseline, sequence mining, LLM) on the **same windows**: whole days, or sessions split by ≥ 20 min of AFK / no data, covering every day that has a logged task. **Never** windows cut at logged task boundaries.
- Save one `MethodRun` JSON per method per window to `outputs/runs/<method>/<window_id>.json`, including `methods_commit`, config and prompt version.
- **The LLM method runs on redacted input only**, from the cache where possible (temperature 0; cache key = hash of prompt version + model + input). Log every request payload locally to `outputs/llm_requests/` (gitignored) for the leak check.
- Record wall-clock runtime per window per method, and for the LLM the token counts reported by the API.
- **Filtered runs** are not separate method runs. The scorer derives them by dropping predicted tasks with `confidence < confidence_threshold`.

---

## 5. Scoring: exact definitions

All times are tz-aware UTC. Every metric is computed for **All** (dev + test) and **Test only**, except where noted.

### 5.1 Matching predicted tasks to true tasks (used by B2, B4, B5, Table 1)
1. For each (true task, predicted task) pair with the **same label**, compute temporal IoU = overlap ÷ union.
2. Greedy one-to-one matching: sort candidate pairs by IoU descending; accept a pair if IoU ≥ 0.5 and neither task is already matched.
3. Store the matches. Everything below reuses them.

### 5.2 B1: label accuracy
- **Slots:** 60-second slots across all logged task time. A slot belongs to the true task containing its midpoint.
- **Predicted label of a slot:** the label of the predicted task with the most overlap with that slot, or `none`.
- **Accuracy** = correct slots ÷ all logged slots.
- **Macro-F1**: F1 averaged over the labels that appear in the ground truth of that set (`none` counts as wrong).
- **Confusion matrix** (All only): true × predicted label, including a `none` column. Save as a PNG.

### 5.3 B2: task recall
- **Task recall** = matched true tasks ÷ true tasks.
- **Boundary error** (appendix only): median |Δstart| and median |Δend| in minutes over matched tasks.

### 5.4 B3: task precision and invented tasks (full blocks only)
- Clip every predicted task to each full block; ignore pieces shorter than 60 s.
- A clipped predicted task is **correct** if ≥ 50% of its clipped duration overlaps true tasks with the same label. Otherwise it is **invented**.
- **Task precision** = correct ÷ (correct + invented).
- **Invented / hr** = invented ÷ total full-block hours.
- Also store raw counts ("4 invented in 4.8 h"). Both blocks are in the test set, so the values are identical for All and Test.

### 5.5 B4: step recovery (LLM judge)
- **Scope:** matched true tasks that have steps.
- **Judge input:** the true steps (numbered) and the predicted steps (numbered). The judge is **blind**: it is never told which method produced the predicted steps. Shuffle nothing; keep step order.
- **Judge output** (structured JSON, validated): for each predicted step index, the list of true step indices it covers (may be empty, may cover several). Reject indices out of range and re-ask once; if it fails again, mark the task "judge error" and exclude it, logging the count.
- Per task: **step recall** = covered true steps ÷ true steps. **Step precision** = predicted steps covering ≥ 1 true step ÷ predicted steps.
- Report the **mean over tasks** (each task weighted equally).
- **Settings:** temperature 0; fixed prompt in `benchmark/prompts/judge_v1.txt`; cached.
- **Judge check (once, before final results):** Aarush hand-labels the coverage for 10 random tasks. If the judge disagrees on more than 1 in 5 step decisions, fix the judge prompt (as `judge_v2`) and re-run all judging. The judge prompt can be changed; the methods cannot.
- **Security:** run the true steps through the same redactor before sending them to the judge. Predicted steps are already derived from redacted input.

### 5.6 B5: repeat pairs
- **True pairs:** all unordered pairs within each workflow group (§3.4).
- **Predicted pairs:** build groups by union-find over the method's `repeat_of` links. Map predicted tasks to true tasks via the §5.1 matches (unmatched predicted tasks are dropped). Every pair of matched true tasks in the same predicted group is a predicted pair. Then remove continuation pairs.
- **Precision** = |predicted ∩ true| ÷ |predicted|. **Recall** = |predicted ∩ true| ÷ |true|.
- **Test only:** keep only pairs containing at least one test task.

### 5.7 Table 1: workflow inventory (All only, one table per method; baseline excluded)
For each workflow group:
- **True instances:** the task IDs; test-set IDs shown in bold.
- **Instances linked:** the largest number of this workflow's instances that fall in one predicted group, shown as `x / n`.
- **Found as repeated?:** ✓ if instances linked ≥ 2.
- **Avg step recall:** mean B4 step recall over this workflow's matched instances that have steps.
- **Time, true vs. predicted:** sum of true durations vs. sum of the durations of their matched predicted tasks (minutes).
- **Invented workflows:** predicted groups with ≥ 2 tasks in which no task is matched to an instance of any true workflow. Report the count, plus a one-line plain-English description of up to 2 examples, written by hand from their labels and evidence titles and checked for personal info.

### 5.8 Guardrails
- **Leaks:** case-insensitive search for every line of `sensitive_strings.txt` in all logged LLM request payloads, judge inputs, and every `MethodRun` and results file. Report **the count only**. Never print the matched strings; if debugging is needed, print the line number in `sensitive_strings.txt`.
- **Cost / day:** total runtime ÷ number of days run, and for the LLM tokens × `price_table`.

---

## 6. Outputs

| File | Contents | Shareable? |
|---|---|---|
| `results/tables.md` | Table 1 (per method) and Tables 2a / 2b, generated in **exactly** the format of `BENCHMARK_PLAN.md` §0. Numbers to 2 decimals; counts as integers | Yes |
| `results/summary.json` | Every metric, both sets, plus `methods_commit`, thresholds, judge version, run timestamp | Yes |
| `results/confusion_<method>.png` | B1 confusion matrices (All) | Yes |
| `results/per_task.csv` | One row per true task per method: ID, set, label, matched predicted ID, IoU, Δstart, Δend, step recall, step precision | Yes: IDs, labels, times and scores only, **no titles, URLs or step text** |
| `results/debug/` | Anything containing titles, URLs, steps or judge outputs | **No**: gitignored, local only |

Generate the tables from `summary.json` by code, never by hand-copying numbers.

---

## 7. Test the scorer before trusting it

Unit tests in `tests/benchmark/`, on **synthetic** fixtures only (no real data in the repo):

| Test | Expected |
|---|---|
| Predictions identical to ground truth | Every metric = 1.0, invented = 0 |
| No predictions | Accuracy 0, recall 0, precision undefined (reported as n/a, not 0 and not a crash) |
| Prediction shifted by 10 min on a 60-min task | IoU = 50/70 ≈ 0.71 ⇒ matched; Δstart = Δend = 10 |
| One true task split into 3 predicted pieces | At most one match; the others become invented if inside a block |
| Wrong label, perfect times | Not matched; B1 slots all wrong |
| Task crossing midnight UTC, and one crossing midnight local time | Correct UTC conversion and durations |
| Repeat chain A → B → C | 3 true pairs |
| A continuation pair predicted as a repeat | Ignored in both precision and recall |
| Judge response with an out-of-range index | Re-asked once, then "judge error", excluded and counted |
| `FULL BLOCK START ` with a trailing space | Parsed correctly |
| Leak check with a planted string | Count = 1, string not printed |

Also run one **sanity pass on real dev data (T01–T17)** and eyeball the per-task CSV. For example, T14, T16 and T17 on Nov 23 should match closely (seen in the Streamlit demo), and the Minecraft tasks should show up as invented if they fall in a block.

---

## 8. Security checklist

- [ ] `.gitignore` covers `data/`, `outputs/`, `results/debug/`, `.cache/`, `.env`, `benchmark/data/`.
- [ ] Run `git status` before every commit: no JSON exports, CSVs with titles, or caches staged.
- [ ] API keys only from environment variables (`.env`, never committed).
- [ ] The only network calls are to the LLM provider (method and judge), always with redacted text. No other uploads or telemetry.
- [ ] Logs and console output print IDs, counts and scores, never raw titles, URLs or contact names.
- [ ] Anything shared outside (tables, demo screenshots, examples in the write-up) is checked by eye for names, emails and URLs before sharing.
- [ ] `sensitive_strings.txt` stays local and is never sent anywhere (it's a list of exactly what must not leak).

---

## 9. Run order (once the task log is final)

1. Export a fresh `aw-buckets-export.json` and `task_log.csv` into `data/`.
2. Fill in `test_ids` and `workflow_names` (real Orcapo task IDs) in `benchmark/config.yaml`.
3. Validate the task log (§3.3). Fix any errors in the spreadsheet, re-export, repeat.
4. Verify the freeze (§2).
5. Run all methods on all windows (§4).
6. Run the judge check on 10 tasks (§5.5) if it hasn't been done; finalize the judge prompt.
7. Score (§5) → generate outputs (§6).
8. Run the leak check; it must be 0 before anything is shared.
9. Review `results/tables.md` against `BENCHMARK_PLAN.md` §0 and spot-check 3 tasks in `per_task.csv` by hand.
