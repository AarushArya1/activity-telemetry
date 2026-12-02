"""Provider wrappers used by the benchmark. They wrap workflow_recon's providers from the
outside, so the frozen method code is never modified.

LoggingProvider (outermost wrapper):
  1. checks the exact request text against sensitive_strings.txt BEFORE it is forwarded
     (blocked requests are never sent and never written to disk);
  2. writes every request payload (system + user, plain text) to a local, gitignored
     directory so the leak check can audit exactly what was sent — cached requests included,
     because they were sent when the cache entry was created.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from workflow_recon.llm import LLMProvider, LLMResponse

from .leaks import PrivacyLeakError, SensitiveStrings


class LoggingProvider:
    def __init__(self, inner: LLMProvider, log_dir: str | Path, sensitive: SensitiveStrings | None,
                 block_on_leak: bool = True):
        self.inner = inner
        self.name = inner.name
        self.model = inner.model
        self.dir = Path(log_dir)
        self.sensitive = sensitive
        self.block_on_leak = block_on_leak
        self.context = "request"
        self.n = 0
        self.usage: dict[str, int] = {}
        self.calls = 0
        self.cached_calls = 0

    def settings(self) -> dict[str, Any]:
        return self.inner.settings()

    def generate_json(self, system: str, user: str, schema: dict, max_tokens: int) -> LLMResponse:
        text = f"=== SYSTEM ===\n{system}\n=== USER ===\n{user}\n"
        if self.sensitive is not None and self.block_on_leak:
            lines = self.sensitive.lines_hit(text)
            if lines:
                raise PrivacyLeakError(
                    f"request for {self.context} contains sensitive_strings.txt line(s) {lines}; NOT sent. "
                    "Add the term to data/redact_terms.txt (or fix redaction) and re-run.")
        self.n += 1
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / f"{self.context}_{self.n:04d}.txt").write_text(text)
        resp = self.inner.generate_json(system, user, schema, max_tokens)
        self.calls += 1
        self.cached_calls += int(resp.cached)
        for k, v in resp.usage.items():
            self.usage[k] = self.usage.get(k, 0) + int(v)
        return resp
