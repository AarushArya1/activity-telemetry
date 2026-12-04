"""Scrub sensitive strings from the event table before the frozen pipeline sees it.

The frozen redactor misses some personal strings (user terms are not applied to URLs, names in
search queries, handles under instagram.com/stories/, names glued to `_` in file names). Rather
than change frozen method code, the benchmark replaces every entry of data/sensitive_strings.txt
with <PERSON> in the raw events, using exactly the leak check's matching rule. All methods get the
same scrubbed input. Only counts are reported.
"""

from __future__ import annotations

import pandas as pd

from workflow_recon.load import domain_of

from .leaks import SensitiveStrings

TEXT_COLUMNS = ["app", "title", "url", "file", "project", "language"]


def scrub_events(events: pd.DataFrame, ss: SensitiveStrings | None) -> tuple[pd.DataFrame, dict[str, int]]:
    """Returns a scrubbed copy and replacement counts per column. `domain` is recomputed from the URL."""
    if ss is None or not len(ss) or events.empty:
        return events, {}
    df = events.copy()
    counts: dict[str, int] = {}
    for col in TEXT_COLUMNS:
        if col not in df:
            continue
        total = 0

        def one(v):
            nonlocal total
            if not isinstance(v, str) or not v:
                return v
            new, n = ss.scrub(v)
            total += n
            return new

        df[col] = df[col].map(one).astype(object)
        counts[col] = total
    if "url" in df and "domain" in df:
        df["domain"] = df["url"].map(lambda u: domain_of(u) if isinstance(u, str) else None)
    return df, counts
