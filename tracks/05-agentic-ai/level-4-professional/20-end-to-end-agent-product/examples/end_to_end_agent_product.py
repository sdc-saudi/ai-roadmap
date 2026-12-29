#!/usr/bin/env python3
"""Track 05 / Station 20: End-to-End Bilingual Operations Agent Product.

Production-pattern FastAPI agent service integrating six real production layers:
1. Real `FastMCP` tool server (`examples/mcp_ops_server.py`) over `stdio` subprocess
   (`mcp.ClientSession` + `stdio_client` + `ToolAnnotations` + `ops://policies/refunds` resource).
2. Dual-Mode LLM planner (`httpx` + `respx` VCR cassette vs `LIVE_API` via `resolve_api_key` and
   `google.colab.userdata`) with recursive OpenAI `strict: true` JSON Schema helper.
3. Durable `SQLite WAL` HITL approval store (`SQLiteHITLApprovalStore`) with canonical SHA-256
   TOCTOU parameter binding for `destructiveHint=True` MCP tools + injectable monotonic clock TTL.
4. `tiktoken` (`o200k_base`) token/cost & latency budget governor accounting for cached and
   reasoning tokens with hard circuit-breaking (`BUDGET_CIRCUIT_OPEN`).
5. Real `opentelemetry-sdk` GenAI parent-child tracing (`gen_ai.*` semconv) with hex-safe pre-export
   Saudi PDPL PII & hyphenated API-secret redaction (`PIIRedactingSpanProcessor`).
6. Persisted `HMAC-SHA256` signed JSONL audit ledger (`SignedProductAuditLedger`) recording
   `acting_human_id -> delegating_agent_id -> tool_name` attribution with tamper verification.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import sqlite3
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from collections.abc import Callable

import httpx
import respx
import tiktoken
from fastapi import FastAPI, HTTPException
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel, ConfigDict, Field

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-5.4-mini"
GENESIS_HASH = "0" * 64
EXAMPLES_DIR = Path(__file__).resolve().parent
DEFAULT_CASSETTE_PATH = EXAMPLES_DIR / "fixtures" / "recorded_e2e_agent_cassette.json"
DEFAULT_MCP_SERVER_PATH = EXAMPLES_DIR / "mcp_ops_server.py"


# ---------------------------------------------------------------------------
# Injectable Deterministic Clock
# ---------------------------------------------------------------------------


class DeterministicClock:
    """Controllable monotonic clock for zero-sleep deterministic tests."""

    def __init__(self, start_seconds: float = 10_000.0) -> None:
        self._now = float(start_seconds)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("Clock advance must be non-negative")
        self._now += float(seconds)
        return self._now


# ---------------------------------------------------------------------------
# Hex-Safe Saudi PDPL PII & Hyphenated Secret Sanitizer
# ---------------------------------------------------------------------------


_PII_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "[REDACTED_SECRET]",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:sk-proj-|sk-ant-|sk-|ghp_|hf_)[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_])"
        ),
    ),
    (
        "[REDACTED_EMAIL]",
        re.compile(
            r"(?<![A-Za-z0-9_])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9_])"
        ),
    ),
    (
        "[REDACTED_IBAN]",
        re.compile(r"(?<![A-Za-z0-9_])SA\d{2}[A-Z0-9]{20}(?![A-Za-z0-9_])"),
    ),
    (
        "[REDACTED_PHONE]",
        re.compile(r"(?<![A-Za-z0-9_])(?:\+9665|009665|05)\d{8}(?![A-Za-z0-9_])"),
    ),
    (
        "[REDACTED_NATIONAL_ID]",
        re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])"),
    ),
)


def redact_pii_and_secrets(text: str) -> str:
    """Redact Saudi PDPL PII and hyphenated API secrets while keeping 32/64-hex hashes intact."""
    redacted = text
    for placeholder, pattern in _PII_SECRET_RULES:
        redacted = pattern.sub(placeholder, redacted)
    return redacted


# ---------------------------------------------------------------------------
# Dual-Mode API Key Resolver & Recursive OpenAI `strict: true` Schema Helper
# ---------------------------------------------------------------------------


def resolve_api_key(env_var: str = "OPENAI_API_KEY") -> tuple[str | None, str]:
    """Resolve an API key from environment or Google Colab userdata secrets."""
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return env_val, f"env:{env_var}"
    if "google.colab" in sys.modules or bool(os.environ.get("COLAB_RELEASE_TAG")):
        try:
            from google.colab import userdata  # type: ignore[import-not-found]

            secret = userdata.get(env_var)
            if secret and str(secret).strip():
                return str(secret).strip(), f"colab_userdata:{env_var}"
        except Exception:
            pass
    return None, "vcr_cassette"


def _enforce_strict_node(node: Any) -> Any:
    if isinstance(node, list):
        return [_enforce_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    cleaned: dict[str, Any] = {}
    for k, v in node.items():
        if k == "default":
            continue
        cleaned[k] = _enforce_strict_node(v)
    if cleaned.get("type") == "object" or "properties" in cleaned:
        props = cleaned.get("properties", {})
        if isinstance(props, dict):
            cleaned["additionalProperties"] = False
            cleaned["required"] = list(props.keys())
    return cleaned


def build_openai_strict_schema(model_cls: type[BaseModel], schema_name: str) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "name": schema_name,
        "strict": True,
        "schema": _enforce_strict_node(model_cls.model_json_schema()),
    }


# ---------------------------------------------------------------------------
# Structured Agent Plan, Request & Approval Schemas
# ---------------------------------------------------------------------------


class AgentPlan(BaseModel):
    """Structured LLM plan returned under OpenAI `strict: true`."""

    model_config = ConfigDict(extra="forbid")

    intent: Literal["read_order_status", "issue_refund"]
    tool_name: Literal["get_order_status", "issue_customer_refund"]
    order_id: str = Field(pattern=r"^ORD-\d{4,6}$")
    amount_sar: float = Field(ge=0.0, le=10_000.0)
    reason: str = Field(min_length=4, max_length=240)
    assistant_reply: str = Field(min_length=4, max_length=400)


class AgentRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    acting_human_id: str = Field(min_length=2, max_length=80)
    user_message: str = Field(min_length=2, max_length=2000)
    vcr_turn_key: str = Field(default="read_order_ar", min_length=2, max_length=80)


class ApprovalDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approver_id: str = Field(min_length=2, max_length=80)
    decision: Literal["APPROVE", "REJECT"]
    note: str = Field(default="", max_length=240)
    override_amount_sar: float | None = Field(default=None, ge=0.0)


# ---------------------------------------------------------------------------
# `tiktoken` Token/Cost & Latency Budget Governor
# ---------------------------------------------------------------------------


class BudgetExceededError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


@dataclass(frozen=True)
class BudgetSnapshot:
    prompt_tokens_counted: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    estimated_cost_usd: float
    elapsed_ms: float


class TokenCostBudgetGovernor:
    """Accounts for input, cached, output, and reasoning tokens using `tiktoken` (`o200k_base`)."""

    # Late-2026 representative rates ($ per 1M tokens)
    INPUT_RATE = 0.40
    CACHED_INPUT_RATE = 0.10
    OUTPUT_RATE = 1.60
    REASONING_RATE = 2.40

    def __init__(
        self,
        *,
        max_cost_usd: float = 0.02,
        max_latency_ms: float = 5_000.0,
    ) -> None:
        self.max_cost_usd = max_cost_usd
        self.max_latency_ms = max_latency_ms
        self._encoding = tiktoken.get_encoding("o200k_base")

    def count_tokens(self, text: str) -> int:
        return len(self._encoding.encode(text))

    def evaluate_usage(
        self,
        *,
        prompt_text: str,
        usage: dict[str, Any],
        elapsed_ms: float,
    ) -> BudgetSnapshot:
        counted = self.count_tokens(prompt_text)
        input_tokens = int(usage.get("input_tokens", counted))
        cached_tokens = int(usage.get("input_tokens_details", {}).get("cached_tokens", 0))
        billable_input = max(0, input_tokens - cached_tokens)
        output_tokens = int(usage.get("output_tokens", 0))
        reasoning_tokens = int(usage.get("output_tokens_details", {}).get("reasoning_tokens", 0))
        standard_output = max(0, output_tokens - reasoning_tokens)

        cost_usd = (
            (billable_input * self.INPUT_RATE)
            + (cached_tokens * self.CACHED_INPUT_RATE)
            + (standard_output * self.OUTPUT_RATE)
            + (reasoning_tokens * self.REASONING_RATE)
        ) / 1_000_000.0

        snap = BudgetSnapshot(
            prompt_tokens_counted=counted,
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            estimated_cost_usd=round(cost_usd, 6),
            elapsed_ms=round(elapsed_ms, 2),
        )
        if snap.estimated_cost_usd > self.max_cost_usd:
            raise BudgetExceededError(
                "BUDGET_CIRCUIT_OPEN",
                f"Estimated cost ${snap.estimated_cost_usd:.6f} exceeds cap ${self.max_cost_usd:.6f}",
            )
        if snap.elapsed_ms > self.max_latency_ms:
            raise BudgetExceededError(
                "LATENCY_SLA_EXCEEDED",
                f"Elapsed latency {snap.elapsed_ms:.2f}ms exceeds SLA {self.max_latency_ms:.2f}ms",
            )
        return snap


# ---------------------------------------------------------------------------
# Real `opentelemetry-sdk` GenAI Tracing + Hex-Safe Pre-Export PII Redaction
# ---------------------------------------------------------------------------


class PIIRedactingSpanProcessor(SpanProcessor):
    """Wraps a downstream SpanProcessor and redacts Saudi PDPL PII & secrets BEFORE export."""

    def __init__(self, next_processor: SpanProcessor) -> None:
        self._next = next_processor

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        self._next.on_start(span, parent_context)

    def on_end(self, span: ReadableSpan) -> None:
        clean_attrs: dict[str, Any] = {}
        for key, value in (span.attributes or {}).items():
            clean_attrs[key] = redact_pii_and_secrets(value) if isinstance(value, str) else value
        sanitized = ReadableSpan(
            name=span.name,
            context=span.context,
            parent=span.parent,
            resource=span.resource,
            attributes=clean_attrs,
            events=span.events,
            links=span.links,
            kind=span.kind,
            instrumentation_scope=span.instrumentation_scope,
            status=span.status,
            start_time=span.start_time,
            end_time=span.end_time,
        )
        self._next.on_end(sanitized)

    def shutdown(self) -> None:
        self._next.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self._next.force_flush(timeout_millis)


class ProductTelemetry:
    """Self-contained OTel TracerProvider emitting parent-child `gen_ai.*` spans."""

    def __init__(self) -> None:
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(
            PIIRedactingSpanProcessor(SimpleSpanProcessor(self.exporter))
        )
        self.tracer = self.provider.get_tracer("sdc.t05.s20.agent_product", "1.0.0")

    def finished_spans(self) -> list[ReadableSpan]:
        return list(self.exporter.get_finished_spans())

    def clear(self) -> None:
        self.exporter.clear()


# ---------------------------------------------------------------------------
# Durable `SQLite WAL` HITL Approval Store with SHA-256 TOCTOU Binding
# ---------------------------------------------------------------------------


def canonical_args_digest(tool_name: str, args: dict[str, Any]) -> str:
    payload = json.dumps({"tool": tool_name, "args": args}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SQLiteHITLApprovalStore:
    """Durable SQLite WAL approval gate binding destructive MCP tool arguments via SHA-256."""

    def __init__(
        self,
        db_path: Path,
        *,
        clock: Callable[[], float] = time.monotonic,
        ttl_seconds: float = 300.0,
    ) -> None:
        self.db_path = db_path
        self.clock = clock
        self.ttl_seconds = ttl_seconds
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hitl_approvals (
                    approval_id TEXT PRIMARY KEY,
                    acting_human_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    args_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    approver_id TEXT,
                    decision_note TEXT
                )
                """
            )

    def create_pending(
        self,
        *,
        acting_human_id: str,
        tool_name: str,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        now = self.clock()
        digest = canonical_args_digest(tool_name, args)
        with self._connect() as conn:
            count = int(conn.execute("SELECT COUNT(*) FROM hitl_approvals").fetchone()[0])
            approval_id = f"APR-{count + 1:04d}-{digest[:6].upper()}"
            conn.execute(
                """
                INSERT INTO hitl_approvals (
                    approval_id, acting_human_id, tool_name, args_json, args_sha256,
                    status, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, 'PENDING', ?, ?)
                """,
                (
                    approval_id,
                    acting_human_id,
                    tool_name,
                    json.dumps(args, sort_keys=True),
                    digest,
                    now,
                    now + self.ttl_seconds,
                ),
            )
        return {
            "approval_id": approval_id,
            "tool_name": tool_name,
            "args_sha256": digest,
            "status": "PENDING",
            "expires_at": now + self.ttl_seconds,
        }

    def get(self, approval_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM hitl_approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def resolve(
        self,
        approval_id: str,
        *,
        approver_id: str,
        decision: Literal["APPROVE", "REJECT"],
        note: str = "",
        expected_args: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        record = self.get(approval_id)
        if record is None:
            raise KeyError(f"Unknown approval_id: {approval_id}")
        if record["status"] != "PENDING":
            raise ValueError(f"Approval {approval_id} already finalized as {record['status']}")
        if self.clock() > float(record["expires_at"]):
            with self._connect() as conn:
                conn.execute(
                    "UPDATE hitl_approvals SET status = 'EXPIRED' WHERE approval_id = ?",
                    (approval_id,),
                )
            raise TimeoutError(f"Approval {approval_id} expired before decision")

        stored_args = json.loads(record["args_json"])
        check_args = expected_args if expected_args is not None else stored_args
        actual_digest = canonical_args_digest(record["tool_name"], check_args)
        if not hmac.compare_digest(actual_digest, record["args_sha256"]):
            raise PermissionError("HITL_TOCTOU_MISMATCH: tool arguments modified after approval request")

        new_status = "APPROVED" if decision == "APPROVE" else "REJECTED"
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE hitl_approvals
                SET status = ?, approver_id = ?, decision_note = ?
                WHERE approval_id = ?
                """,
                (new_status, approver_id, redact_pii_and_secrets(note), approval_id),
            )
        updated = self.get(approval_id)
        assert updated is not None
        return updated


# ---------------------------------------------------------------------------
# Persisted `HMAC-SHA256` Signed JSONL Audit Ledger
# ---------------------------------------------------------------------------


class SignedProductAuditLedger:
    """Append-only JSONL ledger with SHA-256 chain + HMAC-SHA256 signature & attribution."""

    def __init__(
        self,
        ledger_path: Path,
        *,
        hmac_key: bytes = b"sdc-s20-audit-hmac-key-v1",
        key_id: str = "k-s20-2026",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ledger_path = ledger_path
        self.hmac_key = hmac_key
        self.key_id = key_id
        self.clock = clock
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def _read_lines(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        lines = [ln for ln in self.ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [json.loads(ln) for ln in lines]

    @staticmethod
    def _canonical_payload(record: dict[str, Any]) -> str:
        body = {k: v for k, v in record.items() if k not in {"entry_hash", "hmac_sig"}}
        return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def append(
        self,
        *,
        acting_human_id: str,
        delegating_agent_id: str,
        tool_name: str,
        outcome: str,
        summary: str,
        trace_id: str,
    ) -> dict[str, Any]:
        existing = self._read_lines()
        seq = len(existing) + 1
        prev_hash = existing[-1]["entry_hash"] if existing else GENESIS_HASH

        record: dict[str, Any] = {
            "seq": seq,
            "timestamp": round(self.clock(), 3),
            "acting_human_id": acting_human_id,
            "delegating_agent_id": delegating_agent_id,
            "tool_name": tool_name,
            "outcome": outcome,
            "summary": redact_pii_and_secrets(summary),
            "trace_id": trace_id,
            "key_id": self.key_id,
            "prev_hash": prev_hash,
        }
        canonical = self._canonical_payload(record)
        entry_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        sig = hmac.new(
            self.hmac_key,
            f"{canonical}|{entry_hash}".encode(),
            hashlib.sha256,
        ).hexdigest()
        record["entry_hash"] = entry_hash
        record["hmac_sig"] = sig

        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        return record

    def verify(self) -> tuple[bool, str | None, int]:
        records = self._read_lines()
        prev_hash = GENESIS_HASH
        for idx, rec in enumerate(records, start=1):
            if rec.get("seq") != idx:
                return False, "SEQUENCE_GAP", len(records)
            if rec.get("prev_hash") != prev_hash:
                return False, "PREV_HASH_MISMATCH", len(records)
            canonical = self._canonical_payload(rec)
            expected_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if not hmac.compare_digest(expected_hash, str(rec.get("entry_hash", ""))):
                return False, "HASH_MISMATCH", len(records)
            expected_sig = hmac.new(
                self.hmac_key,
                f"{canonical}|{expected_hash}".encode(),
                hashlib.sha256,
            ).hexdigest()
            if not hmac.compare_digest(expected_sig, str(rec.get("hmac_sig", ""))):
                return False, "HMAC_MISMATCH", len(records)
            prev_hash = expected_hash
        return True, None, len(records)


# ---------------------------------------------------------------------------
# Real `FastMCP` Stdio Client Bridge
# ---------------------------------------------------------------------------


class FastMCPStdioBridge:
    """Connects to `examples/mcp_ops_server.py` over real `stdio` subprocess transport."""

    def __init__(self, server_script: Path = DEFAULT_MCP_SERVER_PATH) -> None:
        self.server_script = server_script.resolve()

    def _server_params(self) -> StdioServerParameters:
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return StdioServerParameters(
            command=sys.executable,
            args=[str(self.server_script)],
            env=env,
        )

    async def discover_capabilities(self) -> dict[str, Any]:
        async with (
            stdio_client(self._server_params()) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            tools_resp = await session.list_tools()
            res_resp = await session.read_resource("ops://policies/refunds")
            policy_text = ""
            if res_resp.contents:
                policy_text = getattr(res_resp.contents[0], "text", "") or ""
            tools_map: dict[str, dict[str, Any]] = {}
            for tool in tools_resp.tools:
                ann = tool.annotations
                tools_map[tool.name] = {
                    "description": tool.description or "",
                    "input_schema": tool.inputSchema,
                    "read_only": bool(ann.readOnlyHint) if ann else False,
                    "destructive": bool(ann.destructiveHint) if ann else False,
                }
            return {"tools": tools_map, "refund_policy": policy_text}

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        async with (
            stdio_client(self._server_params()) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            raw_text = result.content[0].text if result.content else "{}"
            return json.loads(raw_text)


# ---------------------------------------------------------------------------
# Dual-Mode Planner + End-to-End Orchestrator
# ---------------------------------------------------------------------------


class DualModeProductPlanner:
    """Dual-mode OpenAI Responses API client (`httpx` + `respx` VCR vs `LIVE_API`)."""

    def __init__(
        self,
        *,
        mode: Literal["VCR", "LIVE_API"] = "VCR",
        cassette_path: Path = DEFAULT_CASSETTE_PATH,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
    ) -> None:
        self.mode = mode
        self.model = model
        self.cassette = json.loads(cassette_path.read_text(encoding="utf-8"))
        resolved_key, key_source = resolve_api_key("OPENAI_API_KEY")
        self.api_key = api_key or resolved_key
        self.key_source = key_source
        self.last_request_payload: dict[str, Any] | None = None

    async def plan(
        self,
        *,
        user_message: str,
        policy_context: str,
        vcr_turn_key: str,
    ) -> tuple[AgentPlan, dict[str, Any]]:
        strict_format = build_openai_strict_schema(AgentPlan, "e2e_agent_plan")
        payload: dict[str, Any] = {
            "model": self.model,
            "input": [
                {
                    "role": "system",
                    "content": f"Bilingual SDC Operations Agent.\nPolicy:\n{policy_context}",
                },
                {"role": "user", "content": user_message},
            ],
            "text": {"format": strict_format},
        }
        self.last_request_payload = payload

        if self.mode == "LIVE_API":
            if not self.api_key:
                raise RuntimeError("LIVE_API mode requires OPENAI_API_KEY in env or Colab userdata.")
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    OPENAI_RESPONSES_URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                )
                resp.raise_for_status()
                raw = resp.json()
        else:
            turn = self.cassette["turns"][vcr_turn_key]
            with respx.mock(assert_all_called=True) as router:
                router.post(OPENAI_RESPONSES_URL).mock(
                    return_value=httpx.Response(200, json=turn["response"])
                )
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(OPENAI_RESPONSES_URL, json=payload)
                    resp.raise_for_status()
                    raw = resp.json()

        plan = AgentPlan.model_validate_json(raw["output"][0]["content"][0]["text"])
        return plan, raw.get("usage", {})


class EndToEndAgentProductService:
    """Orchestrates MCP discovery/tools, Dual-Mode planning, budget, HITL, OTel, and HMAC audit."""

    AGENT_ID = "sdc-bilingual-ops-agent-v1"

    def __init__(
        self,
        *,
        state_dir: Path,
        mode: Literal["VCR", "LIVE_API"] = "VCR",
        clock: Callable[[], float] = time.monotonic,
        max_cost_usd: float = 0.02,
        max_latency_ms: float = 5_000.0,
        hitl_ttl_seconds: float = 300.0,
    ) -> None:
        self.state_dir = state_dir
        self.clock = clock
        self.mcp_bridge = FastMCPStdioBridge()
        self.planner = DualModeProductPlanner(mode=mode)
        self.budget = TokenCostBudgetGovernor(
            max_cost_usd=max_cost_usd,
            max_latency_ms=max_latency_ms,
        )
        self.hitl_store = SQLiteHITLApprovalStore(
            state_dir / "hitl_approvals.sqlite3",
            clock=clock,
            ttl_seconds=hitl_ttl_seconds,
        )
        self.audit = SignedProductAuditLedger(
            state_dir / "audit_ledger.jsonl",
            clock=clock,
        )
        self.telemetry = ProductTelemetry()
        self.capabilities: dict[str, Any] = {}

    async def startup(self) -> None:
        self.capabilities = await self.mcp_bridge.discover_capabilities()

    async def handle_run(self, req: AgentRunRequest) -> dict[str, Any]:
        if not self.capabilities:
            await self.startup()

        t0 = self.clock()
        with self.telemetry.tracer.start_as_current_span("agent.run") as root_span:
            trace_id = f"{root_span.get_span_context().trace_id:032x}"
            root_span.set_attribute("gen_ai.operation.name", "invoke_agent")
            root_span.set_attribute("gen_ai.agent.name", self.AGENT_ID)
            root_span.set_attribute("enduser.id", req.acting_human_id)
            root_span.set_attribute("app.user_message", req.user_message)

            with self.telemetry.tracer.start_as_current_span("gen_ai.plan") as plan_span:
                plan_span.set_attribute("gen_ai.system", "openai")
                plan_span.set_attribute("gen_ai.request.model", self.planner.model)
                plan, usage = await self.planner.plan(
                    user_message=req.user_message,
                    policy_context=self.capabilities.get("refund_policy", ""),
                    vcr_turn_key=req.vcr_turn_key,
                )
                elapsed_ms = max(0.0, (self.clock() - t0) * 1000.0)
                plan_span.set_attribute("gen_ai.usage.input_tokens", int(usage.get("input_tokens", 0)))
                plan_span.set_attribute("gen_ai.usage.output_tokens", int(usage.get("output_tokens", 0)))

            try:
                budget_snap = self.budget.evaluate_usage(
                    prompt_text=req.user_message + self.capabilities.get("refund_policy", ""),
                    usage=usage,
                    elapsed_ms=elapsed_ms,
                )
            except BudgetExceededError as exc:
                self.audit.append(
                    acting_human_id=req.acting_human_id,
                    delegating_agent_id=self.AGENT_ID,
                    tool_name=plan.tool_name,
                    outcome=exc.code,
                    summary=str(exc),
                    trace_id=trace_id,
                )
                return {
                    "status": "BLOCKED",
                    "code": exc.code,
                    "trace_id": trace_id,
                    "detail": str(exc),
                }

            tool_meta = self.capabilities["tools"].get(plan.tool_name)
            if tool_meta is None:
                raise HTTPException(status_code=400, detail=f"Unknown MCP tool: {plan.tool_name}")

            if tool_meta["destructive"]:
                tool_args = {
                    "order_id": plan.order_id,
                    "amount_sar": plan.amount_sar,
                    "reason": plan.reason,
                }
                pending = self.hitl_store.create_pending(
                    acting_human_id=req.acting_human_id,
                    tool_name=plan.tool_name,
                    args=tool_args,
                )
                self.audit.append(
                    acting_human_id=req.acting_human_id,
                    delegating_agent_id=self.AGENT_ID,
                    tool_name=plan.tool_name,
                    outcome="HITL_PENDING",
                    summary=f"Paused destructive refund {plan.order_id} ({plan.amount_sar} SAR) user={req.user_message}",
                    trace_id=trace_id,
                )
                return {
                    "status": "PENDING_APPROVAL",
                    "approval_id": pending["approval_id"],
                    "args_sha256": pending["args_sha256"],
                    "tool_name": plan.tool_name,
                    "assistant_reply": plan.assistant_reply,
                    "trace_id": trace_id,
                    "budget": budget_snap.__dict__,
                }

            with self.telemetry.tracer.start_as_current_span("mcp.tool_call") as tool_span:
                tool_span.set_attribute("gen_ai.operation.name", "execute_tool")
                tool_span.set_attribute("gen_ai.tool.name", plan.tool_name)
                tool_result = await self.mcp_bridge.call_tool(
                    plan.tool_name, {"order_id": plan.order_id}
                )

            self.audit.append(
                acting_human_id=req.acting_human_id,
                delegating_agent_id=self.AGENT_ID,
                tool_name=plan.tool_name,
                outcome="EXECUTED",
                summary=f"Read order {plan.order_id} for message={req.user_message}",
                trace_id=trace_id,
            )
            return {
                "status": "COMPLETED",
                "tool_name": plan.tool_name,
                "tool_result": tool_result,
                "assistant_reply": plan.assistant_reply,
                "trace_id": trace_id,
                "budget": budget_snap.__dict__,
            }

    async def handle_approval_decision(
        self, approval_id: str, decision_req: ApprovalDecisionRequest
    ) -> dict[str, Any]:
        existing = self.hitl_store.get(approval_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Unknown approval_id: {approval_id}")

        expected_args = json.loads(existing["args_json"])
        if decision_req.override_amount_sar is not None:
            expected_args = {**expected_args, "amount_sar": decision_req.override_amount_sar}

        with self.telemetry.tracer.start_as_current_span("hitl.decision") as span:
            trace_id = f"{span.get_span_context().trace_id:032x}"
            span.set_attribute("gen_ai.operation.name", "human_approval")
            span.set_attribute("hitl.approval_id", approval_id)
            span.set_attribute("hitl.approver_id", decision_req.approver_id)

            try:
                resolved = self.hitl_store.resolve(
                    approval_id,
                    approver_id=decision_req.approver_id,
                    decision=decision_req.decision,
                    note=decision_req.note,
                    expected_args=expected_args,
                )
            except TimeoutError as exc:
                raise HTTPException(status_code=410, detail=str(exc)) from exc
            except PermissionError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc

            if resolved["status"] == "REJECTED":
                self.audit.append(
                    acting_human_id=decision_req.approver_id,
                    delegating_agent_id=self.AGENT_ID,
                    tool_name=resolved["tool_name"],
                    outcome="HITL_REJECTED",
                    summary=f"Rejected {approval_id}: {decision_req.note}",
                    trace_id=trace_id,
                )
                return {
                    "status": "REJECTED",
                    "approval_id": approval_id,
                    "trace_id": trace_id,
                }

            args = json.loads(resolved["args_json"])
            with self.telemetry.tracer.start_as_current_span("mcp.tool_call") as tool_span:
                tool_span.set_attribute("gen_ai.operation.name", "execute_tool")
                tool_span.set_attribute("gen_ai.tool.name", resolved["tool_name"])
                tool_result = await self.mcp_bridge.call_tool(
                    resolved["tool_name"],
                    {**args, "approval_id": approval_id},
                )

            self.audit.append(
                acting_human_id=decision_req.approver_id,
                delegating_agent_id=self.AGENT_ID,
                tool_name=resolved["tool_name"],
                outcome="HITL_APPROVED_EXECUTED",
                summary=f"Approved & executed {resolved['tool_name']} for {args['order_id']}",
                trace_id=trace_id,
            )
            return {
                "status": "EXECUTED",
                "approval_id": approval_id,
                "tool_result": tool_result,
                "trace_id": trace_id,
            }


# ---------------------------------------------------------------------------
# FastAPI Service Factory (`lifespan`, `/health`, `/v1/agent/run`, `/v1/approvals/...`)
# ---------------------------------------------------------------------------


def create_app(
    *,
    state_dir: Path | None = None,
    mode: Literal["VCR", "LIVE_API"] = "VCR",
    clock: Callable[[], float] = time.monotonic,
    max_cost_usd: float = 0.02,
    max_latency_ms: float = 5_000.0,
    hitl_ttl_seconds: float = 300.0,
) -> FastAPI:
    resolved_state = state_dir or Path(tempfile.mkdtemp(prefix="sdc_s20_state_"))
    service = EndToEndAgentProductService(
        state_dir=resolved_state,
        mode=mode,
        clock=clock,
        max_cost_usd=max_cost_usd,
        max_latency_ms=max_latency_ms,
        hitl_ttl_seconds=hitl_ttl_seconds,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await service.startup()
        yield

    app = FastAPI(
        title="SDC End-to-End Bilingual Operations Agent Product",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.service = service

    @app.get("/health")
    async def health() -> dict[str, Any]:
        audit_ok, audit_err, entries = service.audit.verify()
        return {
            "status": "ok",
            "mode": service.planner.mode,
            "mcp_tools": sorted(service.capabilities.get("tools", {}).keys()),
            "audit_verified": audit_ok,
            "audit_error": audit_err,
            "audit_entries": entries,
        }

    @app.post("/v1/agent/run")
    async def run_agent(req: AgentRunRequest) -> dict[str, Any]:
        return await service.handle_run(req)

    @app.post("/v1/approvals/{approval_id}/decision")
    async def decide_approval(approval_id: str, req: ApprovalDecisionRequest) -> dict[str, Any]:
        return await service.handle_approval_decision(approval_id, req)

    return app


async def run_demo() -> dict[str, Any]:
    """Run an end-to-end ASGI + FastMCP stdio demo with zero external API keys."""
    clock = DeterministicClock(10_000.0)
    with tempfile.TemporaryDirectory(prefix="sdc_s20_demo_") as tmp:
        app = create_app(state_dir=Path(tmp), mode="VCR", clock=clock)
        await app.state.service.startup()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            health = (await client.get("/health")).json()
            read_res = (
                await client.post(
                    "/v1/agent/run",
                    json={
                        "acting_human_id": "agent-ops-01",
                        "user_message": "تحقق من حالة الطلب ORD-9001",
                        "vcr_turn_key": "read_order_ar",
                    },
                )
            ).json()
            refund_pending = (
                await client.post(
                    "/v1/agent/run",
                    json={
                        "acting_human_id": "agent-ops-01",
                        "user_message": "Refund ORD-9001 for 450 SAR",
                        "vcr_turn_key": "refund_order_en",
                    },
                )
            ).json()
            approved = (
                await client.post(
                    f"/v1/approvals/{refund_pending['approval_id']}/decision",
                    json={"approver_id": "finance-mgr-02", "decision": "APPROVE", "note": "Verified damage"},
                )
            ).json()

        audit_ok, _, audit_count = app.state.service.audit.verify()
        spans = app.state.service.telemetry.finished_spans()
        return {
            "mcp_tools": health["mcp_tools"],
            "read_status": read_res["status"],
            "refund_paused_status": refund_pending["status"],
            "refund_approved_status": approved["status"],
            "audit_verified": audit_ok,
            "audit_entries": audit_count,
            "otel_spans": len(spans),
        }


if __name__ == "__main__":
    # Explicitly import opentelemetry.trace for static contract clarity
    _ = otel_trace
    print(json.dumps(asyncio.run(run_demo()), indent=2, ensure_ascii=False))
