"""B4 step-recovery judge (BENCHMARK_IMPLEMENTATION.md §5.5).

- Blind: sees only the two numbered step lists, never the method name, label or summary.
- True steps go through the same redactor as the methods' input before being sent.
- Structured JSON output, validated; an invalid answer (out-of-range / missing / duplicate
  indices) is re-asked once with the reason appended; a second failure = "judge error".
- Responses are cached on disk (key = prompt version + model settings + exact input), so
  re-scoring is reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from workflow_recon.llm import LLMConfigError, LLMError, LLMProvider, get_provider
from workflow_recon.llm.cache import CachedProvider
from workflow_recon.redact import find_leaks, make_redactor

from .config import BENCH_DIR, rpath
from .leaks import PrivacyLeakError, SensitiveStrings
from .providers import LoggingProvider

SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["matches"],
    "properties": {"matches": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["predicted_step", "covers_true_steps"],
        "properties": {"predicted_step": {"type": "integer"},
                       "covers_true_steps": {"type": "array", "items": {"type": "integer"}}}}}}}


class JudgeError(RuntimeError):
    pass


def load_judge_prompt(version: str) -> tuple[str, str]:
    text = (BENCH_DIR / "prompts" / f"judge_{version}.txt").read_text()
    _, rest = text.split("=== SYSTEM ===", 1)
    system, user = rest.split("=== USER ===", 1)
    return system.strip(), user.strip()


def render_user(template: str, true_steps: list[str], pred_steps: list[str]) -> str:
    num = lambda xs: "\n".join(f"{i}. {s}" for i, s in enumerate(xs, 1))
    return (template.replace("{{n_true}}", str(len(true_steps))).replace("{{n_pred}}", str(len(pred_steps)))
            .replace("{{true_steps}}", num(true_steps)).replace("{{predicted_steps}}", num(pred_steps)))


def parse_coverage(data: dict, n_true: int, n_pred: int) -> list[list[int]]:
    """Validate the judge's JSON; raise ValueError with a reason the judge can act on."""
    matches = data.get("matches")
    if not isinstance(matches, list):
        raise ValueError("'matches' must be a list")
    cov: dict[int, list[int]] = {}
    for m in matches:
        i = m.get("predicted_step")
        if not isinstance(i, int) or not 1 <= i <= n_pred:
            raise ValueError(f"predicted_step {i!r} is out of range 1..{n_pred}")
        if i in cov:
            raise ValueError(f"predicted_step {i} appears more than once")
        c = m.get("covers_true_steps") or []
        bad = [j for j in c if not isinstance(j, int) or not 1 <= j <= n_true]
        if bad:
            raise ValueError(f"covers_true_steps {bad} out of range 1..{n_true} (predicted_step {i})")
        cov[i] = sorted(set(c))
    missing = [i for i in range(1, n_pred + 1) if i not in cov]
    if missing:
        raise ValueError(f"missing entries for predicted_step {missing}")
    # internally 0-based
    return [[j - 1 for j in cov[i]] for i in range(1, n_pred + 1)]


@dataclass
class Judgement:
    coverage: list[list[int]] | None     # per predicted step: covered true-step indices (0-based)
    attempts: int
    error: str | None = None


@dataclass
class Judge:
    provider: LLMProvider
    version: str
    max_tokens: int = 8000
    redact: Callable[[str], str] = lambda s: s
    memo: dict = field(default_factory=dict)
    records: list[dict] = field(default_factory=list)   # local debug only

    def __post_init__(self):
        self.system, self.template = load_judge_prompt(self.version)

    def judge(self, true_steps: list[str], pred_steps: list[str]) -> Judgement:
        true_r = [self.redact(s) or "" for s in true_steps]
        key = (tuple(true_r), tuple(pred_steps))
        if key in self.memo:
            return self.memo[key]
        user = render_user(self.template, true_r, pred_steps)
        if find_leaks(user):
            raise PrivacyLeakError("judge input still contains an email/phone after redaction; not sent")
        attempts, err, cov = 0, None, None
        for attempt in range(2):
            attempts += 1
            prompt = user if attempt == 0 else (
                user + f"\n\nYour previous answer was invalid: {err}. Use predicted step numbers "
                f"1..{len(pred_steps)} exactly once each and true step numbers 1..{len(true_r)}.")
            try:
                resp = self.provider.generate_json(self.system, prompt, SCHEMA, self.max_tokens)
                cov = parse_coverage(resp.data, len(true_r), len(pred_steps))
                err = None
                break
            except LLMConfigError:
                raise
            except (LLMError, ValueError) as e:
                err = str(e)[:200]
        j = Judgement(cov, attempts, err)
        self.memo[key] = j
        self.records.append({"true_steps": true_r, "predicted_steps": pred_steps,
                             "coverage_1based": [[x + 1 for x in c] for c in cov] if cov else None,
                             "attempts": attempts, "error": err})
        return j


def judge_settings(bcfg: dict) -> dict[str, Any]:
    name = bcfg["judge_provider"]
    s: dict[str, Any] = {"model": bcfg["judge_model"], "temperature": bcfg.get("judge_temperature")}
    if name == "anthropic":
        s.update(effort=bcfg.get("judge_effort"), server_fallbacks=True)
    if name == "gemini":
        s.update(seed=0)
    return {"provider": name, name: s}


def make_judge(bcfg: dict, method_cfg: dict, sensitive: SensitiveStrings | None,
               provider: LLMProvider | None = None) -> tuple[Judge, LoggingProvider]:
    """Build the judge. `provider` replaces the real API provider (tests)."""
    v = bcfg["judge_prompt_version"]
    inner = provider or get_provider(judge_settings(bcfg))
    cached = CachedProvider(inner, rpath(bcfg["judge_cache_dir"]), f"judge_{v}")
    logged = LoggingProvider(cached, rpath(bcfg["requests_dir"]) / "judge", sensitive,
                             bcfg.get("block_on_leak", True))
    logged.context = "judge"
    terms = method_cfg["paths"].get("redact_terms_file")
    terms_path = rpath(terms) if terms else None
    redactor = make_redactor(method_cfg, terms_path if terms_path and Path(terms_path).exists() else None)
    def redact(text: str) -> str:
        if sensitive is not None and bcfg.get("scrub_sensitive", True) and isinstance(text, str):
            text = sensitive.scrub(text)[0]
        return redactor.redact_text(text)
    return Judge(logged, v, int(bcfg.get("judge_max_tokens", 8000)), redact), logged
