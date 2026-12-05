# Benchmark results

**Sets:** **All** = T01–T27 (development + test). **Test** = T18–T27 only (unseen while building the methods). Methods frozen at `8b9a2f01ca59`.

## Table 1 — Workflow inventory

Scored on **All**. Test-set instances in **bold**.

### Sequence mining

| Workflow | True instances | Found as repeated? | Instances linked | Avg step recall | Time: true vs predicted (min) |
|---|---|---|---|---|---|
| Internship application | T03, T05, T08, **T21**, **T25** | ✗ | 1 / 5 | 1.00 | 101 vs 105 |
| 61A lecture review | T01, T07, T14 | ✗ | 1 / 3 | 0.88 | 101 vs 66 |
| 61A homework / project | T09, T15 | ✗ | 1 / 2 | 0.33 | 96 vs 40 |
| 61B Project 5B | T11, T12, **T18** | ✗ | 1 / 3 | 0.78 | 158 vs 174 |
| Dart (startup) work | T06, **T23** | ✗ | 0 / 2 | n/a | 138 vs 0 |
| Email / messages check | T10, **T26** | ✗ | 0 / 2 | n/a | 12 vs 0 |
| Orcapo benchmark work *(new in test)* | **T24**, **T27** | ✗ | 1 / 2 | 1.00 | 55 vs 16 |

**Invented workflows: 2** (Entertainment sessions grouped as one recurring workflow, starting with krillion.io and then using social media. 61A sessions also grouped as one recurring workflow consisting predominantly of VS Code, cs61.org)

### LLM

| Workflow | True instances | Found as repeated? | Instances linked | Avg step recall | Time: true vs predicted (min) |
|---|---|---|---|---|---|
| Internship application | T03, T05, T08, **T21**, **T25** | ✓ | 3 / 5 | 1.00 | 101 vs 117 |
| 61A lecture review | T01, T07, T14 | ✓ | 3 / 3 | 1.00 | 101 vs 109 |
| 61A homework / project | T09, T15 | ✗ | 1 / 2 | 1.00 | 96 vs 107 |
| 61B Project 5B | T11, T12, **T18** | ✓ | 3 / 3 | 0.82 | 158 vs 173 |
| Dart (startup) work | T06, **T23** | ✗ | 1 / 2 | 0.88 | 138 vs 121 |
| Email / messages check | T10, **T26** | ✗ | 0 / 2 | n/a | 12 vs 0 |
| Orcapo benchmark work *(new in test)* | **T24**, **T27** | ✓ | 2 / 2 | 1.00 | 55 vs 61 |

**Invented workflows: 2** (Entertainment sessions are split into three groups: consisting mainly of playing krillion.io, consisting mainly of watching youtube/netflix, consisting mainly of browsing social media (reddit/instagram).)

## Table 2a All

| Method | Step recall | Step precision | Repeat pairs P / R | Task precision\* | Invented / hr\* | Label acc. | Label macro-F1 | Task recall | Leaks | Cost / day |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (dominant app) | n/a | n/a | n/a | 0.80 | 2.69 | 0.62 | 0.58 | 0.00 | 0 | 0.3 s |
| Sequence mining | 0.88 | 0.84 | 0.00 / 0.00 | 0.75 | 0.41 | 0.82 | 0.67 | 0.67 | 0 | 0.2 s |
| Sequence mining + conf. filter | 0.88 | 0.84 | 0.00 / 0.00 | 0.86 | 0.21 | 0.80 | 0.68 | 0.67 | 0 | 0.2 s |
| LLM | 0.94 | 0.82 | 0.67 / 0.50 | 1.00 | 0.00 | 0.93 | 0.75 | 0.81 | 0 | $0.22 · 262.7 s |
| LLM + conf. filter | 0.94 | 0.82 | 0.67 / 0.50 | 1.00 | 0.00 | 0.93 | 0.75 | 0.81 | 0 | $0.22 · 262.7 s |

## Table 2b Test only

| Method | Step recall | Step precision | Repeat pairs P / R | Task precision\* | Invented / hr\* | Label acc. | Label macro-F1 | Task recall | Leaks | Cost / day |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (dominant app) | n/a | n/a | n/a | 0.80 | 2.69 | 0.71 | 0.68 | 0.00 | 0 | 0.3 s |
| Sequence mining | 0.83 | 0.93 | 0.00 / 0.00 | 0.75 | 0.41 | 0.84 | 0.74 | 0.70 | 0 | 0.2 s |
| Sequence mining + conf. filter | 0.83 | 0.93 | 0.00 / 0.00 | 0.86 | 0.21 | 0.81 | 0.72 | 0.70 | 0 | 0.2 s |
| LLM | 0.94 | 0.87 | 0.60 / 0.25 | 1.00 | 0.00 | 0.94 | 0.78 | 0.70 | 0 | $0.22 · 262.7 s |
| LLM + conf. filter | 0.94 | 0.87 | 0.60 / 0.25 | 1.00 | 0.00 | 0.94 | 0.78 | 0.70 | 0 | $0.22 · 262.7 s |

\* Measured only in the fully logged blocks (Nov 25, 20:27–23:27; Dec 1, 21:39–23:29).
In 2b, repeat pairs count only pairs that include at least one test task.

## Appendix

### B2 boundary error (median |Δ| minutes, matched tasks)

| Method | Set | Matched / true | Start | End |
|---|---|---|---|---|
| Baseline (dominant app) | all | 0 / 27 | n/a | n/a |
| Baseline (dominant app) | test | 0 / 10 | n/a | n/a |
| Sequence mining | all | 18 / 27 | 0.73 | 1.62 |
| Sequence mining | test | 7 / 10 | 0.60 | 0.91 |
| Sequence mining + conf. filter | all | 18 / 27 | 0.73 | 1.62 |
| Sequence mining + conf. filter | test | 7 / 10 | 0.60 | 0.91 |
| LLM | all | 22 / 27 | 0.95 | 2.91 |
| LLM | test | 7 / 10 | 1.30 | 2.20 |
| LLM + conf. filter | all | 22 / 27 | 0.95 | 2.91 |
| LLM + conf. filter | test | 7 / 10 | 1.30 | 2.20 |

### B3 raw counts (full blocks)

- Baseline (dominant app): 13 invented, 51 correct in 4.8 h
- Sequence mining: 2 invented, 6 correct in 4.8 h
- Sequence mining + conf. filter: 1 invented, 6 correct in 4.8 h
- LLM: 0 invented, 8 correct in 4.8 h
- LLM + conf. filter: 0 invented, 8 correct in 4.8 h

### Continuations (B2 note; not counted as repeats)

- Sequence mining: T15+T17 parts found [False, True]; break: T16 found; linked as repeat: no
- Sequence mining: T18+T20 parts found [True, True]; break: T19 found; linked as repeat: no
- LLM: T15+T17 parts found [True, True]; break: T16 found; linked as repeat: yes
- LLM: T18+T20 parts found [True, True]; break: T19 not found; linked as repeat: yes

### Guardrails

- **Invalid citations** (LLM): 0 of 557 steps invalid after validation (PASS); validator dropped 1 nonexistent + 0 out-of-range citations and 0 of 557 steps; 0 chunk(s) failed
- **Redaction leaks**: 0 (PASS) across 176 files (LLM requests, judge inputs, runs, results)
- **Cost** baseline: 5.5 s over 17 day(s)
- **Cost** sequence_mining: 3.8 s over 17 day(s)
- **Cost** llm: 4466.6 s over 17 day(s), 926,511 in / 816,297 out tokens

Judge: `gemini-3.8-flash`, prompt `judge_v1`, 0 judge error(s) excluded, hand-check disagreement 0.24 (16/68 step decisions, 20 tasks; ABOVE the 0.20 bar).
Confidence threshold: {'sequence_mining': 0.1, 'llm': 0.0} (chosen on the dev set).

Limitations: one person, ~27 tasks, ~5 fully logged hours.
