"""scripts/find_sensitive_candidates.py: finds candidates, prints counts only."""

import json

from scripts.find_sensitive_candidates import main


def _export(tmp_path):
    ev = lambda ts, data: {"timestamp": ts, "duration": 30, "data": data}
    raw = {"buckets": {
        "aw-watcher-window_host": {"type": "currentwindow", "events": [
            ev("2026-11-20T18:00:00Z", {"app": "Messages", "title": "Zephyrine Quayle"}),
            ev("2026-11-20T18:01:00Z", {"app": "Code", "title": "notes.md — /Users/qxuser/proj"}),
            ev("2026-11-20T18:02:00Z", {"app": "Mail", "title": "Re: order 98765432 from zq@example.org"}),
        ]},
        "aw-watcher-web-chrome_host": {"type": "web.tab.current", "events": [
            ev("2026-11-20T18:03:00Z", {"url": "https://www.linkedin.com/in/zquayle-77/", "title": "LinkedIn"}),
            ev("2026-11-20T18:04:00Z", {"url": "https://shop.example.com/track?orderId=AB12345", "title": "Track"}),
        ]},
    }}
    p = tmp_path / "export.json"
    p.write_text(json.dumps(raw))
    return p


def test_finds_candidates_and_prints_no_values(tmp_path, capsys):
    existing = tmp_path / "sensitive_strings.txt"
    existing.write_text("# mine\nzq@example.org\n")
    out = tmp_path / "cands.txt"
    rc = main(["--export", str(_export(tmp_path)), "--out", str(out), "--existing", str(existing), "--no-presidio"])
    assert rc == 0
    text = out.read_text()
    for s in ("Zephyrine Quayle", "qxuser", "98765432", "zquayle-77", "AB12345"):
        assert s in text
    assert "zq@example.org" not in text                     # already listed -> left out
    printed = capsys.readouterr()
    for s in ("Zephyrine", "qxuser", "98765432", "zquayle", "AB12345", "example.org"):
        assert s not in printed.out + printed.err
    assert "already in" in printed.out


def test_refuses_to_overwrite_sensitive_strings(tmp_path):
    existing = tmp_path / "s.txt"
    existing.write_text("x\n")
    assert main(["--export", str(_export(tmp_path)), "--out", str(existing), "--existing", str(existing)]) == 2
    assert existing.read_text() == "x\n"
