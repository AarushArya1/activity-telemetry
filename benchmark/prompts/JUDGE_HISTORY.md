# Judge prompt history (B4 step matching)

Judge: `gemini-3.8-flash`, one call per (task, predicted steps), cached. Hand check = the author
labels which true steps each predicted step covers; disagreement = share of predicted-step
decisions where the judge's set differs from the author's. Pre-set bar: ≤ 0.20.

| Prompt | Sample 1 (seed 7, 38 decisions) | Sample 2 (seed 8, disjoint, 30) | Both (68) | Status |
|---|---|---|---|---|
| **v1** | 9 (0.237) | 7 (0.233) | **16 (0.235)** | **final** |
| v2  | 16 (0.421) | 6 (0.200) | 22 (0.324) | rejected |
| v3a | 9 (0.237) | 8 (0.267) | 17 (0.250) | rejected |
| v3b | 15 (0.395) | 7 (0.233) | 22 (0.324) | rejected |

- v1 was written before any hand labels existed, so its 0.235 over 68 decisions is an unbiased
  estimate. v2 was written after seeing sample 1; v3a/v3b were fixed in advance as the only two
  candidates and scored on both samples. None beat v1, so v1 is final (no further prompt changes).
- Determinism: v1 and v2 were each run 3 times on sample 1 with fresh caches; 0 of 38 decisions
  changed between runs, so the differences above are due to the prompts, not sampling noise.
- Error pattern for v1 (both samples): judge marks no match where the author marks one ×6,
  subset ×3, superset ×3, different steps ×3, match where the author marks none ×1. The
  persistent "no match" cases did not respond to any prompt change; the likely cause is that the
  author labels from memory of what they actually did, which the judge cannot see.
- v1 is above the 0.20 bar, so step recall/precision (B4) are reported with this caveat.
  B1, B2, B3 and B5 do not use the judge.
