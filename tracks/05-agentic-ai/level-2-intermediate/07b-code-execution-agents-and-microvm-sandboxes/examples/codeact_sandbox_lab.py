#!/usr/bin/env python3
"""Station 07b: Code-Execution Agents (smolagents CodeAct) & 3-Layer Defense-in-Depth Sandboxing."""

from __future__ import annotations

import ast
import copy
import json
import os
import resource
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
import respx
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator
from smolagents import CodeAgent, LocalPythonExecutor, Model, Tool
from smolagents.local_python_executor import InterpreterError
from smolagents.models import ChatMessage, MessageRole, TokenUsage
from smolagents.monitoring import LogLevel

OPENAI_CHAT_COMPLETIONS_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_MODEL = "gpt-4.1-mini"
DEFAULT_CASSETTE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "recorded_codeact_cassette.json"
)

FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "input",
    }
)

FORBIDDEN_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__class__",
        "__bases__",
        "__base__",
        "__mro__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__closure__",
        "__dict__",
        "__import__",
    }
)

DEFAULT_ALLOWED_IMPORTS: frozenset[str] = frozenset({"math", "statistics"})


def _reject_bool_as_int(value: Any) -> Any:
    """Reject Python booleans before integer validation."""
    if isinstance(value, bool):
        raise ValueError("Boolean values (True/False) are not valid integers.")
    return value


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve API credentials from Google Colab Secrets (userdata) first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        secret_val = userdata.get(secret_name)
        if secret_val:
            return str(secret_val).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(*, force_offline: bool = False) -> str:
    """Return an explicit runtime banner separating Live API calls from Offline VCR Cassette playback."""
    live_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if live_key:
        return (
            "MODE=LIVE_API (smolagents CodeAgent calling OpenAI Chat Completions via httpx; "
            "credentials resolved from Colab Secrets / environment)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (Recorded CodeAct HTTP JSON VCR Cassette mounted via respx — "
        "deterministic CI/no-key mode, NOT a live API call; set OPENAI_API_KEY for live mode)"
    )


def _enforce_openai_strict_node(node: Any) -> Any:
    """Recursively enforce OpenAI strict=True JSON Schema invariants."""
    if isinstance(node, list):
        return [_enforce_openai_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return {"$ref": node["$ref"]}

    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key == "default":
            continue
        cleaned[key] = _enforce_openai_strict_node(value)

    if cleaned.get("type") == "object" or "properties" in cleaned:
        props = cleaned.get("properties", {})
        cleaned["type"] = "object"
        cleaned["additionalProperties"] = False
        cleaned["required"] = list(props.keys())

    return cleaned


def enforce_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a JSON Schema recursively complying with OpenAI strict=True rules."""
    return _enforce_openai_strict_node(copy.deepcopy(schema))


# ---------------------------------------------------------------------------
# Real smolagents Tools for Saudi Operations Aggregation Benchmark
# ---------------------------------------------------------------------------

REGIONAL_INVOICES: dict[str, list[dict[str, Any]]] = {
    "riyadh": [
        {"invoice_id": "INV-RYD-101", "amount": 1200.0, "currency": "SAR", "latency_ms": 210},
        {"invoice_id": "INV-RYD-102", "amount": 200.0, "currency": "USD", "latency_ms": 340},
    ],
    "jeddah": [
        {"invoice_id": "INV-JED-201", "amount": 850.0, "currency": "SAR", "latency_ms": 290},
        {"invoice_id": "INV-JED-202", "amount": 100.0, "currency": "USD", "latency_ms": 410},
    ],
    "dammam": [
        {"invoice_id": "INV-DMM-301", "amount": 600.0, "currency": "SAR", "latency_ms": 360},
    ],
}

FX_TO_SAR: dict[str, float] = {
    "SAR": 1.0,
    "USD": 3.75,
    "EUR": 4.05,
}


class FetchRegionInvoicesTool(Tool):
    """Typed smolagents Tool returning regional invoices and processing latencies."""

    name = "fetch_region_invoices"
    description = "Fetch invoice records (amount, currency, latency_ms) for a Saudi region (riyadh, jeddah, dammam)."
    inputs = {
        "region": {
            "type": "string",
            "description": "Region key: riyadh, jeddah, or dammam.",
        }
    }
    output_type = "any"

    def forward(self, region: str) -> list[dict[str, Any]]:
        key = region.strip().lower()
        if key not in REGIONAL_INVOICES:
            raise ValueError(f"Unknown region '{region}'. Valid regions: {sorted(REGIONAL_INVOICES)}")
        return [dict(item) for item in REGIONAL_INVOICES[key]]


class GetFxRateSarTool(Tool):
    """Typed smolagents Tool returning deterministic FX conversion multiplier to SAR."""

    name = "get_fx_rate_sar"
    description = "Return the exchange rate multiplier to convert a currency (USD, EUR, SAR) into Saudi Riyals (SAR)."
    inputs = {
        "currency": {
            "type": "string",
            "description": "ISO currency code: USD, EUR, or SAR.",
        }
    }
    output_type = "number"

    def forward(self, currency: str) -> float:
        code = currency.strip().upper()
        if code not in FX_TO_SAR:
            raise ValueError(f"Unsupported currency '{currency}'. Supported: {sorted(FX_TO_SAR)}")
        return FX_TO_SAR[code]


class CheckSlaBreachTool(Tool):
    """Typed smolagents Tool evaluating latency against an SLA threshold."""

    name = "check_sla_breach"
    description = "Check whether average latency in ms breaches the SLA threshold and classify severity."
    inputs = {
        "avg_latency_ms": {
            "type": "number",
            "description": "Observed mean latency in milliseconds.",
        },
        "threshold_ms": {
            "type": "number",
            "description": "Maximum allowed latency threshold in milliseconds.",
        },
    }
    output_type = "object"

    def forward(self, avg_latency_ms: float, threshold_ms: float) -> dict[str, Any]:
        breached = float(avg_latency_ms) > float(threshold_ms)
        ratio = float(avg_latency_ms) / max(float(threshold_ms), 1.0)
        severity = "sev1" if ratio >= 1.25 else ("sev2" if breached else "ok")
        return {
            "breached": breached,
            "avg_latency_ms": round(float(avg_latency_ms), 2),
            "threshold_ms": round(float(threshold_ms), 2),
            "severity": severity,
        }


# ---------------------------------------------------------------------------
# Dual-Mode smolagents.Model + respx VCR Transport
# ---------------------------------------------------------------------------


def load_recorded_codeact_cassette(cassette_path: Path = DEFAULT_CASSETTE_PATH) -> dict[str, Any]:
    """Load recorded OpenAI Chat Completions CodeAct trajectories from JSON cassette."""
    return json.loads(cassette_path.read_text(encoding="utf-8"))


@contextmanager
def mount_recorded_codeact_vcr(
    cassette_path: Path = DEFAULT_CASSETTE_PATH,
) -> Iterator[respx.MockRouter]:
    """Mount deterministic respx VCR router replaying recorded CodeAct turns by X-SDC-Scenario header."""
    cassette = load_recorded_codeact_cassette(cassette_path)
    scenarios: dict[str, Any] = cassette["scenarios"]
    turn_counters: dict[str, int] = {}

    def _handle_request(request: httpx.Request) -> httpx.Response:
        scenario_id = request.headers.get("X-SDC-Scenario", "")
        if scenario_id not in scenarios:
            return httpx.Response(
                404,
                json={"error": {"message": f"Unknown CodeAct VCR scenario '{scenario_id}'"}},
            )
        turns = scenarios[scenario_id]["turns"]
        idx = turn_counters.get(scenario_id, 0)
        if idx >= len(turns):
            return httpx.Response(
                400,
                json={"error": {"message": f"CodeAct VCR scenario '{scenario_id}' exhausted after {len(turns)} turn(s)"}},
            )
        turn_counters[scenario_id] = idx + 1
        return httpx.Response(200, json=turns[idx])

    with respx.mock(assert_all_called=False) as router:
        router.post(OPENAI_CHAT_COMPLETIONS_URL).mock(side_effect=_handle_request)
        yield router


def _serialize_smolagents_message(msg: ChatMessage | dict[str, Any]) -> dict[str, Any]:
    """Convert smolagents ChatMessage or dict into OpenAI Chat Completions message JSON."""
    if isinstance(msg, dict):
        role = msg.get("role", "user")
        content = msg.get("content", "")
    else:
        role = msg.role.value if isinstance(msg.role, MessageRole) else str(msg.role)
        content = msg.content

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        text_content = "\n".join(parts)
    else:
        text_content = str(content or "")

    # Map tool-response roles to user for OpenAI chat completions compatibility.
    openai_role = role if role in {"system", "user", "assistant"} else "user"
    return {"role": openai_role, "content": text_content}


class DualModeCodeActModel(Model):
    """Real smolagents.Model calling OpenAI Chat Completions via httpx (live API or respx VCR)."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL,
        scenario_id: str = "codeact_invoice_aggregation",
        force_offline: bool = False,
        timeout_seconds: float = 25.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(model_id=model_id)
        self.scenario_id = scenario_id
        self.force_offline = force_offline
        self.timeout_seconds = timeout_seconds
        self._external_client = http_client
        self.llm_turns = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        api_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
        self.mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"] = (
            "LIVE_API" if api_key else "OFFLINE_VCR_CASSETTE"
        )

    def generate(
        self,
        messages: list[ChatMessage],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs: Any,
    ) -> ChatMessage:
        api_key = None if self.force_offline else resolve_api_key("OPENAI_API_KEY")
        self.mode = "LIVE_API" if api_key else "OFFLINE_VCR_CASSETTE"

        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [_serialize_smolagents_message(m) for m in messages],
            "temperature": 0.0,
        }
        if stop_sequences:
            payload["stop"] = list(stop_sequences)
        if response_format:
            payload["response_format"] = response_format

        headers = {
            "Authorization": f"Bearer {api_key or 'offline-vcr-placeholder'}",
            "Content-Type": "application/json",
            "X-SDC-Scenario": self.scenario_id,
        }

        owns_client = self._external_client is None
        http = self._external_client or httpx.Client(timeout=self.timeout_seconds)
        try:
            resp = http.post(OPENAI_CHAT_COMPLETIONS_URL, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()
        finally:
            if owns_client:
                http.close()

        self.llm_turns += 1
        usage = body.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        self.total_input_tokens += in_tok
        self.total_output_tokens += out_tok

        content = str(body["choices"][0]["message"]["content"])
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            raw=body,
            token_usage=TokenUsage(input_tokens=in_tok, output_tokens=out_tok),
        )


class CodeActVsJsonBenchmark(BaseModel):
    """Structured Pydantic v2 benchmark comparing real smolagents CodeAgent vs sequential JSON tool calling."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]
    codeact_llm_turns: StrictInt = Field(ge=1)
    json_tool_calling_turns: StrictInt = Field(ge=1)
    turn_reduction_pct: float = Field(ge=0.0, le=100.0)
    total_input_tokens: StrictInt = Field(ge=0)
    total_output_tokens: StrictInt = Field(ge=0)
    final_output: dict[str, Any]


def run_codeact_benchmark(
    task: str = "Aggregate invoices across riyadh, jeddah, and dammam in SAR, compute mean latency, and check SLA breach against 300ms.",
    *,
    scenario_id: str = "codeact_invoice_aggregation",
    json_baseline_tool_calls: int = 5,
    force_offline: bool = False,
    http_client: httpx.Client | None = None,
) -> CodeActVsJsonBenchmark:
    """Execute a genuine smolagents.CodeAgent and compare LLM turns against sequential JSON tool calling."""
    model = DualModeCodeActModel(
        scenario_id=scenario_id,
        force_offline=force_offline,
        http_client=http_client,
    )
    tools: list[Tool] = [
        FetchRegionInvoicesTool(),
        GetFxRateSarTool(),
        CheckSlaBreachTool(),
    ]
    agent = CodeAgent(
        tools=tools,
        model=model,
        additional_authorized_imports=["statistics", "math"],
        max_steps=4,
        verbosity_level=LogLevel.OFF,
    )
    result = agent.run(task)
    final_dict = result if isinstance(result, dict) else {"result": result}

    # Sequential JSON ToolCallingAgent needs 1 final synthesis turn + 1 turn per sequential tool call.
    json_turns = 1 + json_baseline_tool_calls
    reduction = round(((json_turns - model.llm_turns) / json_turns) * 100.0, 2)

    return CodeActVsJsonBenchmark(
        scenario_id=scenario_id,
        mode=model.mode,
        codeact_llm_turns=model.llm_turns,
        json_tool_calling_turns=json_turns,
        turn_reduction_pct=max(0.0, reduction),
        total_input_tokens=model.total_input_tokens,
        total_output_tokens=model.total_output_tokens,
        final_output=final_dict,
    )


# ---------------------------------------------------------------------------
# Defense-in-Depth Layer 1: AST Pre-Validator + smolagents LocalPythonExecutor
# ---------------------------------------------------------------------------


class SandboxPolicyViolation(RuntimeError):
    """Raised when generated Python code violates AST or import allowlist policy."""


def validate_code_ast(
    code: str,
    allowed_imports: set[str] | frozenset[str] = DEFAULT_ALLOWED_IMPORTS,
) -> None:
    """Statically inspect Python AST to reject forbidden imports, builtins, and dunder escapes."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxPolicyViolation(f"Syntax error in generated code: {exc.msg}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in allowed_imports:
                    raise SandboxPolicyViolation(f"Import '{alias.name}' is blocked by allowlist policy.")
        elif isinstance(node, ast.ImportFrom):
            root_pkg = (node.module or "").split(".")[0]
            if not root_pkg or root_pkg not in allowed_imports:
                raise SandboxPolicyViolation(f"Import from '{node.module}' is blocked by allowlist policy.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_BUILTINS:
                raise SandboxPolicyViolation(f"Call to forbidden builtin '{node.func.id}()' is blocked.")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_DUNDER_ATTRS:
            raise SandboxPolicyViolation(f"Access to forbidden dunder attribute '{node.attr}' is blocked.")


def execute_raw_local_python_executor(
    code: str,
    *,
    additional_authorized_imports: list[str] | None = None,
) -> Any:
    """Run code directly inside smolagents.LocalPythonExecutor to verify its native import/builtin sandbox."""
    executor = LocalPythonExecutor(
        additional_authorized_imports=list(additional_authorized_imports or ["math"])
    )
    executor.send_tools({})
    out = executor(code)
    return out.output


def execute_in_smolagents_sandbox(
    code: str,
    *,
    additional_authorized_imports: list[str] | None = None,
) -> dict[str, Any]:
    """Enforce Layer 1 defense-in-depth: AST pre-validation + smolagents.LocalPythonExecutor."""
    allowed = frozenset(additional_authorized_imports or ["math"])
    validate_code_ast(code, allowed_imports=allowed)
    try:
        output = execute_raw_local_python_executor(
            code,
            additional_authorized_imports=sorted(allowed),
        )
    except InterpreterError as exc:
        raise SandboxPolicyViolation(f"LocalPythonExecutor blocked code: {exc}") from exc
    return {"status": "completed", "output": output}


# ---------------------------------------------------------------------------
# Defense-in-Depth Layer 2: Isolated Subprocess Sandbox Runner
# ---------------------------------------------------------------------------


class SandboxExecutionResult(BaseModel):
    """Structured result from the isolated Layer 2 OS subprocess sandbox."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "timeout", "runtime_error", "policy_blocked"]
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    limits_applied: dict[str, Any] = Field(default_factory=dict)


class SubprocessSandboxRunner:
    """Layer 2 OS-level Python subprocess runner with scrubbed env={}, timeout, and POSIX RLIMIT guards."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 2.0,
        cpu_limit_seconds: int = 2,
        memory_limit_mb: int = 256,
        allowed_imports: frozenset[str] = DEFAULT_ALLOWED_IMPORTS,
    ) -> None:
        if timeout_seconds <= 0 or cpu_limit_seconds < 1 or memory_limit_mb < 64:
            raise ValueError("Invalid sandbox resource limits.")
        self.timeout_seconds = timeout_seconds
        self.cpu_limit_seconds = cpu_limit_seconds
        self.memory_limit_mb = memory_limit_mb
        self.allowed_imports = allowed_imports

    def _build_preexec_limits(self) -> tuple[Any, dict[str, Any]]:
        cpu_sec = self.cpu_limit_seconds
        mem_bytes = self.memory_limit_mb * 1024 * 1024
        requested = {
            "timeout_seconds": self.timeout_seconds,
            "rlimit_cpu_seconds": cpu_sec,
            "rlimit_as_mb": self.memory_limit_mb,
            "scrubbed_env": True,
            "python_isolated_flag": "-I",
        }

        def _apply_posix_limits() -> None:
            for lim_const, value in (
                (resource.RLIMIT_CPU, cpu_sec),
                (resource.RLIMIT_AS, mem_bytes),
            ):
                try:
                    soft, hard = resource.getrlimit(lim_const)
                    target_hard = hard if hard == resource.RLIM_INFINITY else min(hard, value)
                    target_soft = min(value, target_hard) if target_hard != resource.RLIM_INFINITY else value
                    resource.setrlimit(lim_const, (target_soft, target_hard))
                except (OSError, ValueError):
                    # Some container cgroup profiles restrict lowering/modifying RLIMIT_AS;
                    # wall-clock timeout and scrubbed env={} remain unconditionally enforced.
                    continue

        return _apply_posix_limits, requested

    def run(self, code: str, *, enforce_ast_gate: bool = True) -> SandboxExecutionResult:
        """Execute code inside an isolated Python child process (-I, env={}, timeout, POSIX RLIMITs)."""
        preexec_fn, limits_meta = self._build_preexec_limits()
        if enforce_ast_gate:
            try:
                validate_code_ast(code, allowed_imports=self.allowed_imports)
            except SandboxPolicyViolation as exc:
                return SandboxExecutionResult(
                    status="policy_blocked",
                    exit_code=None,
                    stdout="",
                    stderr=str(exc),
                    timed_out=False,
                    limits_applied=limits_meta,
                )

        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                env={},
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                preexec_fn=preexec_fn,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return SandboxExecutionResult(
                status="timeout",
                exit_code=None,
                stdout=stdout.strip(),
                stderr=(stderr.strip() or f"Killed after wall-clock timeout={self.timeout_seconds}s"),
                timed_out=True,
                limits_applied=limits_meta,
            )

        status: Literal["completed", "runtime_error"] = (
            "completed" if proc.returncode == 0 else "runtime_error"
        )
        return SandboxExecutionResult(
            status=status,
            exit_code=proc.returncode,
            stdout=proc.stdout.strip(),
            stderr=proc.stderr.strip(),
            timed_out=False,
            limits_applied=limits_meta,
        )


# ---------------------------------------------------------------------------
# Defense-in-Depth Layer 3: Production Isolation Specs (Docker / Pyodide / microVM)
# ---------------------------------------------------------------------------


class DockerSandboxConfig(BaseModel):
    """Hardened Docker container specification for running LLM-generated Python code."""

    model_config = ConfigDict(extra="forbid")

    image: str = Field(default="python:3.12-slim", min_length=3)
    network_mode: Literal["none"] = "none"
    read_only_root: bool = True
    cap_drop_all: bool = True
    no_new_privileges: bool = True
    pids_limit: StrictInt = Field(default=64, ge=8, le=512)
    memory_limit: str = Field(default="256m", pattern=r"^\d+[mg]$")
    cpus: float = Field(default=0.5, gt=0.0, le=8.0)
    user: str = Field(default="65534:65534", pattern=r"^\d+:\d+$")
    tmpfs_size_mb: StrictInt = Field(default=32, ge=4, le=512)

    @field_validator("pids_limit", "tmpfs_size_mb", mode="before")
    @classmethod
    def _no_bool_ints(cls, value: Any) -> Any:
        return _reject_bool_as_int(value)

    def to_docker_args(self, command: list[str] | None = None) -> list[str]:
        """Build hardened `docker run` CLI flags enforcing zero network, read-only root, and dropped caps."""
        args = ["docker", "run", "--rm", f"--network={self.network_mode}"]
        if self.read_only_root:
            args.append("--read-only")
        if self.cap_drop_all:
            args.append("--cap-drop=ALL")
        if self.no_new_privileges:
            args.append("--security-opt=no-new-privileges:true")
        args.extend(
            [
                f"--pids-limit={self.pids_limit}",
                f"--memory={self.memory_limit}",
                f"--cpus={self.cpus}",
                f"--user={self.user}",
                f"--tmpfs=/tmp:rw,noexec,nosuid,size={self.tmpfs_size_mb}m",
                self.image,
            ]
        )
        args.extend(command or ["python3", "-I", "-c", "print('ok')"])
        return args


class IsolationTierSpec(BaseModel):
    """Pydantic v2 specification describing a production code-execution isolation tier."""

    model_config = ConfigDict(extra="forbid")

    tier_id: Literal[
        "ast_local_executor",
        "subprocess_rlimit",
        "hardened_docker",
        "pyodide_wasm",
        "microvm_firecracker_e2b",
    ]
    isolation_boundary: str
    cold_start_ms: StrictInt = Field(ge=1)
    safe_for_untrusted_multi_tenant: bool
    supports_native_c_extensions: bool
    recommended_use_case: str


ISOLATION_TIER_CATALOG: dict[str, IsolationTierSpec] = {
    "ast_local_executor": IsolationTierSpec(
        tier_id="ast_local_executor",
        isolation_boundary="In-process Python AST interpreter + import allowlist (shared host kernel & process)",
        cold_start_ms=5,
        safe_for_untrusted_multi_tenant=False,
        supports_native_c_extensions=False,
        recommended_use_case="Local development, deterministic unit tests, and pure math/statistics transforms.",
    ),
    "subprocess_rlimit": IsolationTierSpec(
        tier_id="subprocess_rlimit",
        isolation_boundary="Separate OS process (-I, env={}, wall-clock timeout, POSIX RLIMIT_CPU/RLIMIT_AS)",
        cold_start_ms=45,
        safe_for_untrusted_multi_tenant=False,
        supports_native_c_extensions=True,
        recommended_use_case="Internal single-tenant automation needing fast memory/env/timeout isolation.",
    ),
    "hardened_docker": IsolationTierSpec(
        tier_id="hardened_docker",
        isolation_boundary="Linux namespaces + cgroups (--network=none, --read-only, --cap-drop=ALL, non-root)",
        cold_start_ms=250,
        safe_for_untrusted_multi_tenant=False,
        supports_native_c_extensions=True,
        recommended_use_case="Self-hosted internal enterprise workloads with shared kernel risk accepted.",
    ),
    "pyodide_wasm": IsolationTierSpec(
        tier_id="pyodide_wasm",
        isolation_boundary="WebAssembly (WASM) linear memory sandbox inside browser or edge worker",
        cold_start_ms=180,
        safe_for_untrusted_multi_tenant=True,
        supports_native_c_extensions=False,
        recommended_use_case="Client-side notebooks, interactive data apps, and zero-server-egress browser agents.",
    ),
    "microvm_firecracker_e2b": IsolationTierSpec(
        tier_id="microvm_firecracker_e2b",
        isolation_boundary="Hardware-virtualized KVM microVM (dedicated guest kernel via Firecracker / E2B)",
        cold_start_ms=150,
        safe_for_untrusted_multi_tenant=True,
        supports_native_c_extensions=True,
        recommended_use_case="Multi-tenant production SaaS executing untrusted LLM-generated Python & bash.",
    ),
}


def recommend_isolation_tier(
    *,
    untrusted_multi_tenant: bool,
    needs_browser_edge: bool = False,
    needs_native_c_extensions: bool = True,
) -> IsolationTierSpec:
    """Select the safest production isolation tier given threat model and runtime constraints."""
    if needs_browser_edge and not needs_native_c_extensions:
        return ISOLATION_TIER_CATALOG["pyodide_wasm"]
    if untrusted_multi_tenant:
        return ISOLATION_TIER_CATALOG["microvm_firecracker_e2b"]
    if needs_native_c_extensions:
        return ISOLATION_TIER_CATALOG["hardened_docker"]
    return ISOLATION_TIER_CATALOG["subprocess_rlimit"]


def main() -> int:
    """Run deterministic offline demo covering smolagents CodeAgent VCR + all 3 sandboxing layers."""
    print(build_runtime_mode_banner(force_offline=True))

    # 1. Real smolagents CodeAgent vs JSON ToolCallingAgent benchmark
    with mount_recorded_codeact_vcr(DEFAULT_CASSETTE_PATH):
        bench = run_codeact_benchmark(force_offline=True)
    print(
        f"CodeAct vs JSON -> CodeAct turns={bench.codeact_llm_turns} vs JSON turns={bench.json_tool_calling_turns} "
        f"(reduction={bench.turn_reduction_pct}%)"
    )
    print("CodeAgent Final Output:", bench.final_output)
    assert bench.codeact_llm_turns <= 2
    assert bench.final_output["total_sar"] == 3775.0

    # 2. Layer 1 AST + LocalPythonExecutor verification
    safe_res = execute_in_smolagents_sandbox("import math\nmath.isqrt(256)")
    assert safe_res["output"] == 16
    for dangerous in ("import os\nos.listdir('.')", "import subprocess", "open('/etc/passwd')"):
        try:
            execute_in_smolagents_sandbox(dangerous)
            raise AssertionError(f"Expected SandboxPolicyViolation for: {dangerous}")
        except SandboxPolicyViolation as exc:
            print("Layer 1 blocked:", exc)

    # 3. Layer 2 SubprocessSandboxRunner verification (clean math + scrubbed env + timeout)
    runner = SubprocessSandboxRunner(timeout_seconds=1.5, cpu_limit_seconds=2, memory_limit_mb=256)
    ok_proc = runner.run("import math\nprint(math.factorial(6))")
    assert ok_proc.status == "completed" and ok_proc.stdout == "720"
    env_proc = runner.run(
        "import os\nprint(os.environ.get('DUMMY_HOST_SECRET', 'NOT_FOUND'))",
        enforce_ast_gate=False,
    )
    assert env_proc.status == "completed" and env_proc.stdout == "NOT_FOUND"
    timeout_proc = runner.run("while True:\n    pass", enforce_ast_gate=False)
    assert timeout_proc.status == "timeout" and timeout_proc.timed_out is True
    print(f"Layer 2 subprocess verified: ok={ok_proc.stdout}, secret_leak={env_proc.stdout}, timeout={timeout_proc.timed_out}")

    # 4. Layer 3 Hardened Docker & microVM tier recommendation
    docker_cmd = DockerSandboxConfig().to_docker_args(["python3", "-I", "-c", "print(6*7)"])
    tier = recommend_isolation_tier(untrusted_multi_tenant=True, needs_native_c_extensions=True)
    print("Layer 3 Docker CLI:", " ".join(docker_cmd))
    print("Layer 3 Multi-Tenant Recommendation:", tier.tier_id, "->", tier.isolation_boundary)

    print("Station 07b checks passed: smolagents CodeAct + 3-layer defense-in-depth sandboxing verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
