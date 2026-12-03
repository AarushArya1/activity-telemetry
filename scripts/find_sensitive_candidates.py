"""Find candidate entries for data/sensitive_strings.txt in an ActivityWatch export.

Everything stays local. The candidates are written to a gitignored file for you to review;
the console only ever shows counts per category and the output path, never a value.

    python scripts/find_sensitive_candidates.py                  # data/aw-buckets-export.json
    python scripts/find_sensitive_candidates.py --export path/to/export.json --out data/x.txt

Categories (most frequent first within each):
  CHAT     titles of chat windows (Messages, WhatsApp, Instagram DMs, ... from config.yaml redact:)
  EMAIL    email addresses in titles, URLs and file paths
  PHONE    phone numbers in titles and URLs
  PROFILE  social profile handles (linkedin.com/in/<x>, instagram.com/<x>, ...)
  USER     account names from file paths (/Users/<x>/, /home/<x>/)
  ID       long numbers / UUIDs in titles, and URL query values with personal-looking keys
  PERSON   names found by Presidio (only if presidio-analyzer is installed)

Entries already in data/sensitive_strings.txt are left out. The output uses the same format
as sensitive_strings.txt (one string per line, `#` comments), so you can delete what is not
sensitive and paste the rest in. Not everything here is sensitive, and not everything sensitive
is here (names inside ordinary page titles are only caught with Presidio), so read it through
and add anything you know is missing.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import yaml

from workflow_recon.load import flatten_export, read_export
from workflow_recon.redact import _PROFILE_RULES, EMAIL_RE, PHONE_RE, PLACEHOLDERS, UUID_RE, presidio_detector

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES = ["CHAT", "EMAIL", "PHONE", "PROFILE", "USER", "ID", "PERSON"]
USER_PATH_RE = re.compile(r"(?:^|[\s\"'(])(?:/Users|/home)/([^/\s\"']+)")
TITLE_NUM_RE = re.compile(r"(?<![\w.])\d{6,}(?![\w.])")
PERSONAL_QUERY_KEYS = re.compile(r"order|account|acct|user|uid|member|customer|invoice|email|phone|ssn|sid",
                                 re.I)
GENERIC_CHAT_TITLES = {"messages", "chats", "inbox", "direct", "new message", "discord", "whatsapp",
                       "instagram", "messenger", "facebook", "linkedin", "telegram", "signal", "facetime",
                       "contacts"}
SKIP_USERS = {"shared", "guest", "runner", "root"}


def _strip_chat_title(title: str) -> str:
    """'(2) Jane Doe • Instagram' -> 'Jane Doe'. Removes unread counters and site suffixes."""
    t = re.sub(r"^\(\d+\)\s*", "", title.strip())
    t = re.split(r"\s+[•|\-–—]\s+(?:Instagram|LinkedIn|WhatsApp|Messenger|Facebook|Discord|Telegram)\b", t)[0]
    return t.strip()


def _keep(s: str) -> bool:
    s = s.strip()
    return len(s) >= 3 and not any(p in s for p in PLACEHOLDERS)


def collect(events, cfg: dict, use_presidio: bool = True) -> dict[str, Counter]:
    r = cfg["redact"]
    chat_apps = set(r.get("chat_apps", []))
    chat_prefixes = tuple(r.get("chat_url_prefixes", []))
    found: dict[str, Counter] = {c: Counter() for c in CATEGORIES}
    detector = presidio_detector() if use_presidio else None
    seen_titles: set[str] = set()

    for app, title, url, file, project in events[["app", "title", "url", "file", "project"]].itertuples(index=False):
        title = title if isinstance(title, str) else ""
        url = url if isinstance(url, str) else ""
        texts = [t for t in (title, url, file, project) if isinstance(t, str) and t]

        bare_url = re.sub(r"^https?://(www\.)?", "", url)
        if title and (app in chat_apps or (bare_url and bare_url.startswith(chat_prefixes))):
            t = _strip_chat_title(title)
            parts = [x.strip().lower() for x in re.split(r"\s+[•|\-–—]\s+", t) if x.strip()]
            if parts and not all(x in GENERIC_CHAT_TITLES or x == str(app).lower() for x in parts):
                found["CHAT"][t] += 1

        for t in texts:
            for m in EMAIL_RE.findall(t):
                found["EMAIL"][m.lower()] += 1
            for m in USER_PATH_RE.findall(t):
                if m.lower() not in SKIP_USERS:
                    found["USER"][m] += 1
        for t in (title, url):
            for m in PHONE_RE.findall(t):
                found["PHONE"][m.strip()] += 1

        if bare_url:
            for pat, reserved in _PROFILE_RULES:
                m = pat.match(bare_url)
                if m and m.group("h").lower() not in reserved:
                    found["PROFILE"][m.group("h")] += 1
                    break
            for k, v in parse_qsl(urlsplit(url).query):
                if PERSONAL_QUERY_KEYS.search(k) and len(v) >= 5 and not EMAIL_RE.fullmatch(v):
                    found["ID"][v] += 1

        if title:
            for m in TITLE_NUM_RE.findall(title):
                found["ID"][m] += 1
            for m in UUID_RE.findall(title):
                found["ID"][m] += 1
            if detector is not None and title not in seen_titles:
                seen_titles.add(title)
                for s, e in detector(title):
                    found["PERSON"][title[s:e]] += 1
    return {c: Counter({k: n for k, n in cnt.items() if _keep(k)}) for c, cnt in found.items()}


def existing_terms(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {l.strip().lower() for l in path.read_text().splitlines() if l.strip() and not l.strip().startswith("#")}


def render(found: dict[str, Counter], skip: set[str], presidio: bool) -> tuple[str, dict[str, int], int]:
    out = ["# Candidate sensitive strings (generated by scripts/find_sensitive_candidates.py).",
           "# LOCAL ONLY. Review every line: delete what is not sensitive, add what is missing,",
           "# then copy the rest into data/sensitive_strings.txt. Sorted most frequent first.", ""]
    counts, already = {}, 0
    emitted: set[str] = set()
    for cat in CATEGORIES:
        if cat == "PERSON" and not presidio:
            out += ["# == PERSON: skipped (pip install presidio-analyzer to find names in titles) ==", ""]
            continue
        items = []
        for k, _ in sorted(found[cat].items(), key=lambda kv: (-kv[1], kv[0].lower())):
            key = k.lower()
            if key in skip:
                already += 1
            elif key not in emitted:
                emitted.add(key)
                items.append(k)
        counts[cat] = len(items)
        out += [f"# == {cat}: {len(items)} candidate(s) =="] + items + [""]
    return "\n".join(out), counts, already


def _is_gitignored(path: Path) -> bool:
    r = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=ROOT, capture_output=True)
    return r.returncode == 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", default="data/aw-buckets-export.json")
    ap.add_argument("--out", default="data/sensitive_candidates.txt")
    ap.add_argument("--existing", default="data/sensitive_strings.txt",
                    help="entries already listed here are left out")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--no-presidio", action="store_true")
    a = ap.parse_args(argv)

    export, out, existing = (Path(p) if Path(p).is_absolute() else ROOT / p for p in (a.export, a.out, a.existing))
    if not export.exists():
        print(f"error: export not found: {a.export}", file=sys.stderr)
        return 2
    if out.resolve() == existing.resolve():
        print("error: refusing to overwrite the sensitive-strings file itself; pick another --out", file=sys.stderr)
        return 2
    if out.resolve().is_relative_to(ROOT) and not _is_gitignored(out):
        print(f"error: {a.out} is not gitignored; write inside data/ so it can never be committed", file=sys.stderr)
        return 2

    cfg = yaml.safe_load((ROOT / a.config if not Path(a.config).is_absolute() else Path(a.config)).read_text())
    events = flatten_export(read_export(export))
    found = collect(events, cfg, use_presidio=not a.no_presidio)
    presidio = (not a.no_presidio) and presidio_detector() is not None
    text, counts, already = render(found, existing_terms(existing), presidio)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    out.chmod(0o600)

    print(f"scanned {len(events)} events")
    for cat in CATEGORIES:
        if cat in counts:
            print(f"  {cat:<8} {counts[cat]}")
    print(f"  already in {a.existing}: {already}")
    print(f"wrote {a.out} (values are only in that file; review it before copying anything)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
