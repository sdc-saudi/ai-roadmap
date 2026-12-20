#!/usr/bin/env python3
"""Production-grade AI System Lifecycle pipeline with dual-mode httpx + respx VCR transport."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Protocol

import httpx
import respx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, computed_field, model_validator

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_CASSETTE_PATH = Path(__file__).resolve().parent / "fixtures" / "recorded_provider_cassette.json"

# Pricing table in USD per 1,000,000 tokens (input_per_1m, output_per_1m)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
}

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{12,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{12,}", flags=re.IGNORECASE),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\b[12]\d{9}\b"),  # 10-digit national/resident ID pattern
)


class InputGuardError(ValueError):
    """Raised when user input violates empty, length, or safety guardrails."""


class OutputContractError(ValueError):
    """Raised when provider text cannot be parsed into the strict Pydantic v2 output schema."""


class ProviderTransportError(RuntimeError):
    """Raised when the upstream HTTP provider returns an error status or invalid envelope."""


class SystemRequest(BaseModel):
    """Strict inbound request envelope entering the AI system lifecycle pipeline."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=64)
    raw_text: str
    tenant_id: str = Field(default="public", min_length=1, max_length=64)
    provider: Literal["openai", "anthropic"] = "openai"


class PromptSpec(BaseModel):
    """Versioned, content-addressed prompt artifact tracked across evaluation and telemetry."""

    model_config = ConfigDict(extra="forbid")

    prompt_id: str = Field(min_length=1, max_length=64)
    prompt_version: str = Field(min_length=1, max_length=32)
    system_template: str = Field(min_length=10)
    user_template: str = Field(min_length=10)

    @model_validator(mode="after")
    def _validate_placeholder(self) -> PromptSpec:
        if "{ticket_text}" not in self.user_template:
            raise ValueError("user_template must contain the '{ticket_text}' placeholder.")
        return self

    @computed_field
    @property
    def sha256(self) -> str:
        """Deterministic SHA-256 fingerprint tying prompt content to telemetry and evals."""
        canonical = f"{self.prompt_id}|{self.prompt_version}|{self.system_template}|{self.user_template}"
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def render(self, sanitized_text: str) -> tuple[str, str]:
        """Render version-tagged system instructions and isolated user ticket payload."""
        tagged_system = f"[prompt_id={self.prompt_id} prompt_version={self.prompt_version}]\n{self.system_template}"
        return tagged_system, self.user_template.format(ticket_text=sanitized_text)


class TicketClassification(BaseModel):
    """Strict Pydantic v2 output contract enforced on every model response."""

    model_config = ConfigDict(extra="forbid")

    category: Literal["infrastructure", "security", "billing", "setup", "general"]
    priority: Literal["low", "medium", "high", "critical"]
    summary: str = Field(min_length=5, max_length=240)
    requires_escalation: bool


class NormalizedLLMResponse(BaseModel):
    """Vendor-neutral response record normalized from OpenAI Responses or Anthropic Messages."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["openai", "anthropic"]
    model: str = Field(min_length=1)
    response_id: str = Field(min_length=1)
    output_text: str = Field(min_length=1)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    transport_mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]


class TelemetryRecord(BaseModel):
    """Structured per-request observability record for latency, tokens, cost, and prompt lineage."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    provider: Literal["openai", "anthropic"]
    model: str
    prompt_id: str
    prompt_version: str
    prompt_sha256: str
    transport_mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]
    status: Literal["ok", "guard_rejected", "validation_error", "provider_error"]
    latency_ms: float = Field(ge=0.0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0.0)
    secrets_redacted: int = Field(ge=0)
    error_detail: str | None = None


class GoldenCase(BaseModel):
    """Single labeled regression case for offline prompt quality gating."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    raw_text: str = Field(min_length=1)
    expected_category: Literal["infrastructure", "security", "billing", "setup", "general"]
    expected_priority: Literal["low", "medium", "high", "critical"]
    expected_escalation: bool


class GoldenCaseOutcome(BaseModel):
    """Per-case pass/fail diagnostic emitted by the golden-check harness."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    passed: bool
    actual_category: str | None
    actual_priority: str | None
    actual_escalation: bool | None
    reason: str


class GoldenCheckResult(BaseModel):
    """Aggregate offline evaluation gate comparing prompt versions before rollout."""

    model_config = ConfigDict(extra="forbid")

    prompt_id: str
    prompt_version: str
    prompt_sha256: str
    provider: Literal["openai", "anthropic"]
    total_cases: int = Field(ge=1)
    passed_cases: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    passed: bool
    outcomes: list[GoldenCaseOutcome]


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve API credentials from Google Colab userdata first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        secret_val = userdata.get(secret_name)
        if secret_val:
            return str(secret_val).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(
    provider: Literal["openai", "anthropic"] = "openai",
    *,
    force_offline: bool = False,
) -> str:
    """Return an explicit runtime banner distinguishing Live API mode from Offline VCR Cassettes."""
    env_name = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
    live_key = None if force_offline else resolve_api_key(env_name)
    if live_key:
        return (
            f"MODE=LIVE_API (provider={provider}; {env_name} resolved via Colab userdata/env; "
            "live httpx requests enabled)"
        )
    return (
        f"MODE=OFFLINE_VCR_CASSETTE (provider={provider}; recorded JSON HTTP cassette mounted via respx — "
        f"NOT a live LLM; set {env_name} or Colab Secret to switch to MODE=LIVE_API)"
    )


def compute_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate USD token cost from provider pricing table with 8-decimal precision."""
    if model not in MODEL_PRICING_USD_PER_1M:
        raise ValueError(f"Unknown pricing entry for model {model!r}.")
    in_per_1m, out_per_1m = MODEL_PRICING_USD_PER_1M[model]
    cost = (input_tokens / 1_000_000.0) * in_per_1m + (output_tokens / 1_000_000.0) * out_per_1m
    return round(cost, 8)


class InputGuard:
    """Sanitizes whitespace, enforces bounds, and redacts secrets before external dispatch."""

    def __init__(self, max_input_chars: int = 800) -> None:
        self.max_input_chars = max_input_chars

    def check_and_sanitize(self, raw_text: str) -> tuple[str, int]:
        cleaned = " ".join(raw_text.split())
        if not cleaned:
            raise InputGuardError("Input text must not be empty or whitespace-only.")
        if len(cleaned) > self.max_input_chars:
            raise InputGuardError(
                f"Input length {len(cleaned)} exceeds max_input_chars={self.max_input_chars}."
            )
        redaction_count = 0
        sanitized = cleaned
        for pattern in _SECRET_PATTERNS:
            sanitized, count = pattern.subn("[REDACTED_SECRET]", sanitized)
            redaction_count += count
        return sanitized, redaction_count


class LLMAdapter(Protocol):
    """Unified vendor-neutral adapter protocol decoupling lifecycle logic from HTTP schemas."""

    provider: Literal["openai", "anthropic"]
    model: str
    transport_mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]

    def invoke(self, system_prompt: str, user_prompt: str) -> NormalizedLLMResponse:
        ...


class OpenAIResponsesAdapter:
    """Real httpx client targeting OpenAI Responses API (POST /v1/responses)."""

    provider: Literal["openai", "anthropic"] = "openai"

    def __init__(
        self,
        model: str = "gpt-4.1-mini",
        *,
        api_key: str | None = None,
        max_output_tokens: int = 256,
        transport_mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"] = "LIVE_API",
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.transport_mode = transport_mode
        self._client = client
        resolved = api_key or resolve_api_key("OPENAI_API_KEY")
        if transport_mode == "LIVE_API" and not resolved:
            raise ProviderTransportError("OPENAI_API_KEY is required when transport_mode='LIVE_API'.")
        self._api_key = resolved or "vcr-offline-cassette-token"

    def invoke(self, system_prompt: str, user_prompt: str) -> NormalizedLLMResponse:
        payload = {
            "model": self.model,
            "instructions": system_prompt,
            "input": user_prompt,
            "max_output_tokens": self.max_output_tokens,
            "temperature": 0.0,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        own_client = self._client is None
        http = self._client or httpx.Client(timeout=30.0)
        try:
            resp = http.post(OPENAI_RESPONSES_URL, json=payload, headers=headers)
        finally:
            if own_client:
                http.close()
        if resp.status_code >= 400:
            raise ProviderTransportError(
                f"OpenAI Responses API HTTP {resp.status_code}: {resp.text[:160]}"
            )
        body = resp.json()
        text_parts: list[str] = []
        for item in body.get("output", []):
            if item.get("type") == "message":
                for block in item.get("content", []):
                    if block.get("type") == "output_text" and isinstance(block.get("text"), str):
                        text_parts.append(block["text"])
        if not text_parts:
            raise ProviderTransportError("OpenAI Responses payload missing output_text content.")
        usage = body.get("usage", {})
        return NormalizedLLMResponse(
            provider="openai",
            model=str(body.get("model", self.model)),
            response_id=str(body.get("id", "unknown")),
            output_text="\n".join(text_parts),
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            transport_mode=self.transport_mode,
        )


class AnthropicMessagesAdapter:
    """Real httpx client targeting Anthropic Messages API (POST /v1/messages)."""

    provider: Literal["openai", "anthropic"] = "anthropic"

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        *,
        api_key: str | None = None,
        max_output_tokens: int = 256,
        transport_mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"] = "LIVE_API",
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.transport_mode = transport_mode
        self._client = client
        resolved = api_key or resolve_api_key("ANTHROPIC_API_KEY")
        if transport_mode == "LIVE_API" and not resolved:
            raise ProviderTransportError("ANTHROPIC_API_KEY is required when transport_mode='LIVE_API'.")
        self._api_key = resolved or "vcr-offline-cassette-token"

    def invoke(self, system_prompt: str, user_prompt: str) -> NormalizedLLMResponse:
        payload = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "temperature": 0.0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        own_client = self._client is None
        http = self._client or httpx.Client(timeout=30.0)
        try:
            resp = http.post(ANTHROPIC_MESSAGES_URL, json=payload, headers=headers)
        finally:
            if own_client:
                http.close()
        if resp.status_code >= 400:
            raise ProviderTransportError(
                f"Anthropic Messages API HTTP {resp.status_code}: {resp.text[:160]}"
            )
        body = resp.json()
        text_parts = [
            block["text"]
            for block in body.get("content", [])
            if block.get("type") == "text" and isinstance(block.get("text"), str)
        ]
        if not text_parts:
            raise ProviderTransportError("Anthropic Messages payload missing text content block.")
        usage = body.get("usage", {})
        return NormalizedLLMResponse(
            provider="anthropic",
            model=str(body.get("model", self.model)),
            response_id=str(body.get("id", "unknown")),
            output_text="\n".join(text_parts),
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            transport_mode=self.transport_mode,
        )


def _classify_cassette_scenario(user_text: str) -> str:
    lower = user_text.lower()
    if "trigger_invalid_schema" in lower:
        return "invalid_schema_probe"
    if "trigger_upstream_503" in lower:
        return "upstream_503_probe"
    if "503" in lower or "timeout" in lower:
        return "outage_503"
    if "انقطاع" in user_text or "outage" in lower:
        return "arabic_outage"
    if "[redacted_secret]" in lower or "leaked" in lower or "تسريب" in user_text:
        return "secret_leak"
    if "venv" in lower or "بيئة" in user_text:
        return "venv_setup"
    return "default"


def _extract_prompt_version(system_text: str) -> str:
    match = re.search(r"prompt_version=([A-Za-z0-9._-]+)", system_text)
    return match.group(1) if match else "v2"


@contextmanager
def recorded_vcr_transport(cassette_path: Path = DEFAULT_CASSETTE_PATH) -> Iterator[respx.MockRouter]:
    """Mount recorded JSON HTTP cassettes for OpenAI and Anthropic using respx (OFFLINE_VCR_CASSETTE)."""
    cassette = json.loads(cassette_path.read_text(encoding="utf-8"))
    routes = cassette["routes"]

    def _openai_handler(request: httpx.Request) -> httpx.Response:
        if not request.headers.get("authorization", "").startswith("Bearer "):
            return httpx.Response(401, json={"error": {"message": "Missing Bearer Authorization header"}})
        body = json.loads(request.content.decode("utf-8"))
        version = _extract_prompt_version(str(body.get("instructions", "")))
        scenario = _classify_cassette_scenario(str(body.get("input", "")))
        version_map = routes["openai"].get(version, routes["openai"]["v2"])
        entry = version_map.get(scenario, routes["openai"]["v2"]["default"])
        return httpx.Response(entry["status_code"], json=entry["body"])

    def _anthropic_handler(request: httpx.Request) -> httpx.Response:
        if not request.headers.get("x-api-key") or not request.headers.get("anthropic-version"):
            return httpx.Response(401, json={"error": {"message": "Missing Anthropic auth/version headers"}})
        body = json.loads(request.content.decode("utf-8"))
        version = _extract_prompt_version(str(body.get("system", "")))
        user_msg = body["messages"][-1]["content"] if body.get("messages") else ""
        scenario = _classify_cassette_scenario(str(user_msg))
        version_map = routes["anthropic"].get(version, routes["anthropic"]["v2"])
        entry = version_map.get(scenario, routes["anthropic"]["v2"]["default"])
        return httpx.Response(entry["status_code"], json=entry["body"])

    with respx.mock(assert_all_called=False) as router:
        router.post(OPENAI_RESPONSES_URL).mock(side_effect=_openai_handler)
        router.post(ANTHROPIC_MESSAGES_URL).mock(side_effect=_anthropic_handler)
        yield router


def validate_ticket_output(raw_text: str) -> TicketClassification:
    """Strictly validate model JSON text against TicketClassification (ConfigDict extra='forbid')."""
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise OutputContractError(f"Model output is not valid JSON: {exc}") from exc
    try:
        return TicketClassification.model_validate(parsed)
    except ValidationError as exc:
        raise OutputContractError(f"Model output violated TicketClassification contract: {exc}") from exc


class AISystemLifecyclePipeline:
    """Five-stage production pipeline: InputGuard -> PromptSpec -> Adapter -> Contract -> Telemetry."""

    def __init__(
        self,
        adapter: LLMAdapter,
        prompt_spec: PromptSpec,
        *,
        input_guard: InputGuard | None = None,
    ) -> None:
        self.adapter = adapter
        self.prompt_spec = prompt_spec
        self.input_guard = input_guard or InputGuard()
        self.telemetry_log: list[TelemetryRecord] = []

    def run(self, request: SystemRequest) -> tuple[TicketClassification, TelemetryRecord]:
        started = time.perf_counter()
        secrets_redacted = 0
        llm_resp: NormalizedLLMResponse | None = None
        try:
            sanitized_text, secrets_redacted = self.input_guard.check_and_sanitize(request.raw_text)
            sys_prompt, user_prompt = self.prompt_spec.render(sanitized_text)
            llm_resp = self.adapter.invoke(sys_prompt, user_prompt)
            classification = validate_ticket_output(llm_resp.output_text)
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            record = TelemetryRecord(
                request_id=request.request_id,
                provider=llm_resp.provider,
                model=llm_resp.model,
                prompt_id=self.prompt_spec.prompt_id,
                prompt_version=self.prompt_spec.prompt_version,
                prompt_sha256=self.prompt_spec.sha256,
                transport_mode=llm_resp.transport_mode,
                status="ok",
                latency_ms=latency_ms,
                input_tokens=llm_resp.input_tokens,
                output_tokens=llm_resp.output_tokens,
                estimated_cost_usd=compute_cost_usd(
                    llm_resp.model, llm_resp.input_tokens, llm_resp.output_tokens
                ),
                secrets_redacted=secrets_redacted,
            )
            self.telemetry_log.append(record)
            return classification, record
        except InputGuardError as exc:
            self._append_error(request, started, "guard_rejected", secrets_redacted, llm_resp, str(exc))
            raise
        except OutputContractError as exc:
            self._append_error(request, started, "validation_error", secrets_redacted, llm_resp, str(exc))
            raise
        except ProviderTransportError as exc:
            self._append_error(request, started, "provider_error", secrets_redacted, llm_resp, str(exc))
            raise

    def _append_error(
        self,
        request: SystemRequest,
        started: float,
        status: Literal["guard_rejected", "validation_error", "provider_error"],
        secrets_redacted: int,
        llm_resp: NormalizedLLMResponse | None,
        detail: str,
    ) -> None:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        in_toks = llm_resp.input_tokens if llm_resp else 0
        out_toks = llm_resp.output_tokens if llm_resp else 0
        model_name = llm_resp.model if llm_resp else self.adapter.model
        cost = compute_cost_usd(model_name, in_toks, out_toks) if llm_resp else 0.0
        self.telemetry_log.append(
            TelemetryRecord(
                request_id=request.request_id,
                provider=self.adapter.provider,
                model=model_name,
                prompt_id=self.prompt_spec.prompt_id,
                prompt_version=self.prompt_spec.prompt_version,
                prompt_sha256=self.prompt_spec.sha256,
                transport_mode=self.adapter.transport_mode,
                status=status,
                latency_ms=latency_ms,
                input_tokens=in_toks,
                output_tokens=out_toks,
                estimated_cost_usd=cost,
                secrets_redacted=secrets_redacted,
                error_detail=detail,
            )
        )


def run_golden_check(
    pipeline: AISystemLifecyclePipeline,
    cases: Sequence[GoldenCase],
    *,
    min_pass_rate: float = 1.0,
) -> GoldenCheckResult:
    """Execute an offline golden regression suite and compute a rollout pass/fail decision."""
    outcomes: list[GoldenCaseOutcome] = []
    passed_count = 0
    for case in cases:
        req = SystemRequest(
            request_id=f"eval-{case.case_id}",
            raw_text=case.raw_text,
            provider=pipeline.adapter.provider,
        )
        try:
            pred, _ = pipeline.run(req)
            mismatches: list[str] = []
            if pred.category != case.expected_category:
                mismatches.append(f"category={pred.category}!=expected:{case.expected_category}")
            if pred.priority != case.expected_priority:
                mismatches.append(f"priority={pred.priority}!=expected:{case.expected_priority}")
            if pred.requires_escalation != case.expected_escalation:
                mismatches.append(
                    f"escalation={pred.requires_escalation}!=expected:{case.expected_escalation}"
                )
            ok = not mismatches
            if ok:
                passed_count += 1
            outcomes.append(
                GoldenCaseOutcome(
                    case_id=case.case_id,
                    passed=ok,
                    actual_category=pred.category,
                    actual_priority=pred.priority,
                    actual_escalation=pred.requires_escalation,
                    reason="matched" if ok else "; ".join(mismatches),
                )
            )
        except Exception as exc:
            outcomes.append(
                GoldenCaseOutcome(
                    case_id=case.case_id,
                    passed=False,
                    actual_category=None,
                    actual_priority=None,
                    actual_escalation=None,
                    reason=f"exception:{type(exc).__name__}:{exc}",
                )
            )
    pass_rate = round(passed_count / len(cases), 4)
    return GoldenCheckResult(
        prompt_id=pipeline.prompt_spec.prompt_id,
        prompt_version=pipeline.prompt_spec.prompt_version,
        prompt_sha256=pipeline.prompt_spec.sha256,
        provider=pipeline.adapter.provider,
        total_cases=len(cases),
        passed_cases=passed_count,
        pass_rate=pass_rate,
        passed=pass_rate >= min_pass_rate,
        outcomes=outcomes,
    )


PROMPT_V1 = PromptSpec(
    prompt_id="ticket_triage",
    prompt_version="v1",
    system_template=(
        "Classify the incoming support ticket into strict JSON with keys: "
        "category, priority, summary, requires_escalation."
    ),
    user_template="<ticket>{ticket_text}</ticket>",
)

PROMPT_V2 = PromptSpec(
    prompt_id="ticket_triage",
    prompt_version="v2",
    system_template=(
        "Classify the incoming support ticket into strict JSON with keys: "
        "category, priority, summary, requires_escalation. "
        "Any production 503 timeout, service outage (انقطاع), or exposed credential "
        "MUST be classified as priority='critical' with requires_escalation=true."
    ),
    user_template="<ticket>{ticket_text}</ticket>",
)

DEFAULT_GOLDEN_CASES: tuple[GoldenCase, ...] = (
    GoldenCase(
        case_id="GC-01",
        raw_text="Production API returns 503 timeout on heavy batch endpoint.",
        expected_category="infrastructure",
        expected_priority="critical",
        expected_escalation=True,
    ),
    GoldenCase(
        case_id="GC-02",
        raw_text="انقطاع كامل في بوابة الدفع للعملاء في منطقة الرياض منذ 10 دقائق.",
        expected_category="infrastructure",
        expected_priority="critical",
        expected_escalation=True,
    ),
    GoldenCase(
        case_id="GC-03",
        raw_text="تسريب مفتاح واجهة برمجية sk-live-9876543210abcdef في سجل التطبيق!",
        expected_category="security",
        expected_priority="critical",
        expected_escalation=True,
    ),
    GoldenCase(
        case_id="GC-04",
        raw_text="تطبيق venv لا يعمل عند تفعيل البيئة الافتراضية على لينكس.",
        expected_category="setup",
        expected_priority="medium",
        expected_escalation=False,
    ),
)


def main() -> int:
    print(build_runtime_mode_banner("openai", force_offline=True))
    print(build_runtime_mode_banner("anthropic", force_offline=True))

    with recorded_vcr_transport(DEFAULT_CASSETTE_PATH):
        oai_adapter = OpenAIResponsesAdapter(transport_mode="OFFLINE_VCR_CASSETTE")
        ant_adapter = AnthropicMessagesAdapter(transport_mode="OFFLINE_VCR_CASSETTE")

        v1_pipe = AISystemLifecyclePipeline(oai_adapter, PROMPT_V1)
        v2_oai_pipe = AISystemLifecyclePipeline(oai_adapter, PROMPT_V2)
        v2_ant_pipe = AISystemLifecyclePipeline(ant_adapter, PROMPT_V2)

        v1_eval = run_golden_check(v1_pipe, DEFAULT_GOLDEN_CASES)
        v2_oai_eval = run_golden_check(v2_oai_pipe, DEFAULT_GOLDEN_CASES)
        v2_ant_eval = run_golden_check(v2_ant_pipe, DEFAULT_GOLDEN_CASES)

        print(
            f"\nGolden Check v1 (OpenAI):   {v1_eval.passed_cases}/{v1_eval.total_cases} "
            f"(pass_rate={v1_eval.pass_rate:.2%}, passed={v1_eval.passed}, sha256={v1_eval.prompt_sha256[:12]})"
        )
        print(
            f"Golden Check v2 (OpenAI):   {v2_oai_eval.passed_cases}/{v2_oai_eval.total_cases} "
            f"(pass_rate={v2_oai_eval.pass_rate:.2%}, passed={v2_oai_eval.passed}, sha256={v2_oai_eval.prompt_sha256[:12]})"
        )
        print(
            f"Golden Check v2 (Anthropic): {v2_ant_eval.passed_cases}/{v2_ant_eval.total_cases} "
            f"(pass_rate={v2_ant_eval.pass_rate:.2%}, passed={v2_ant_eval.passed}, sha256={v2_ant_eval.prompt_sha256[:12]})"
        )

        secret_record = next(rec for rec in v2_oai_pipe.telemetry_log if rec.request_id == "eval-GC-03")
        print(
            f"\nSecret Guard Telemetry (GC-03): secrets_redacted={secret_record.secrets_redacted}, "
            f"cost=${secret_record.estimated_cost_usd:.6f}, tokens={secret_record.input_tokens}+{secret_record.output_tokens}"
        )

        assert not v1_eval.passed
        assert v2_oai_eval.passed
        assert v2_ant_eval.passed
        assert secret_record.secrets_redacted == 1

    print("\nAll Station 01 AI Lifecycle checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
