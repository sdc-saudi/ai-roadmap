#!/usr/bin/env python3
"""Track 05 / Station 19b: Coding, CLI & Computer-Use Agents with Deterministic Verification Loops.

Production-grade reference implementation demonstrating:
1. Workspace jail (`Path.resolve().is_relative_to(...)`) preventing path traversal and symlink escapes.
2. Unified-diff & AST blast-radius guard (`PatchGuard`) enforcing max modified files, max diff lines,
   and `ast.parse` syntax validation BEFORE committing any edit to disk.
3. Explicit anti-reward-hacking enforcement (`REWARD_HACKING_BLOCKED`) rejecting protected test/config
   modifications (`tests/`, `pyproject.toml`, `pytest.ini`, `.github/`), `pytest.mark.skip`/`xfail`
   injection, `unittest.skip`, `sys.exit(0)`, and assertion weakening.
4. Automated `pytest` verification loop (`PytestVerifier`) driving Dual-Mode LLM self-correction
   (`LIVE_API` via `resolve_api_key` + `google.colab.userdata` vs recorded `respx` VCR cassette) with
   a recursive OpenAI `strict: true` JSON Schema helper (`additionalProperties: false`, all keys
   `required`, zero `default` keys).
5. High-impact CLI / OS / Computer-Use confirmation boundary (`ActionConfirmationGate`) with canonical
   SHA-256 action-parameter binding and injectable monotonic clock TTL.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from collections.abc import Callable

import httpx
import respx
from pydantic import BaseModel, ConfigDict, Field

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-5.4-mini"
DEFAULT_CASSETTE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "recorded_coding_agent_cassette.json"
)


# ---------------------------------------------------------------------------
# Injectable Deterministic Clock
# ---------------------------------------------------------------------------


class DeterministicClock:
    """Controllable monotonic clock for zero-sleep deterministic tests."""

    def __init__(self, start_seconds: float = 1_000.0) -> None:
        self._now = float(start_seconds)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("Clock advance must be non-negative")
        self._now += float(seconds)
        return self._now


# ---------------------------------------------------------------------------
# Dual-Mode API Key Resolver (Env + Google Colab Secrets)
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


# ---------------------------------------------------------------------------
# Recursive OpenAI `strict: true` JSON Schema Helper
# ---------------------------------------------------------------------------


def _enforce_strict_node(node: Any) -> Any:
    """Recursively enforce OpenAI `strict: true` constraints on a JSON Schema node."""
    if isinstance(node, list):
        return [_enforce_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key == "default":
            # OpenAI strict mode forbids `default` keys in schema nodes.
            continue
        cleaned[key] = _enforce_strict_node(value)

    if cleaned.get("type") == "object" or "properties" in cleaned:
        props = cleaned.get("properties", {})
        if isinstance(props, dict):
            cleaned["additionalProperties"] = False
            cleaned["required"] = list(props.keys())
    return cleaned


def build_openai_strict_schema(model_cls: type[BaseModel], schema_name: str) -> dict[str, Any]:
    """Generate an OpenAI Responses API `json_schema` payload with `strict: true`."""
    raw_schema = model_cls.model_json_schema()
    strict_schema = _enforce_strict_node(raw_schema)
    return {
        "type": "json_schema",
        "name": schema_name,
        "strict": True,
        "schema": strict_schema,
    }


# ---------------------------------------------------------------------------
# Structured Patch Proposal & Verification Contracts
# ---------------------------------------------------------------------------


class FileEdit(BaseModel):
    """Proposed full-content file replacement inside the jailed repository."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, max_length=200, description="Workspace-relative POSIX file path.")
    new_content: str = Field(min_length=1, max_length=20_000, description="Complete updated file text.")


class PatchProposal(BaseModel):
    """Structured output returned by the coding agent per verification iteration."""

    model_config = ConfigDict(extra="forbid")

    rationale: str = Field(min_length=5, max_length=600)
    edits: list[FileEdit] = Field(min_length=1, max_length=10)
    proposed_commands: list[str] = Field(min_length=0, max_length=5)


class PatchGuardError(RuntimeError):
    """Structured policy violation raised before any unsafe edit touches disk."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.details = details or {}


# ---------------------------------------------------------------------------
# Workspace Jail (`Path.resolve().is_relative_to(...)`)
# ---------------------------------------------------------------------------


class WorkspaceJail:
    """Confines every agent file read/write strictly inside an isolated workspace root."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        if not self.root.is_dir():
            raise ValueError(f"Workspace root does not exist: {self.root}")

    def resolve_safe(self, relative_path: str) -> Path:
        """Resolve a candidate path and block traversal, absolute paths, or symlink escapes."""
        if not relative_path or relative_path.startswith(("/", "\\")):
            raise PatchGuardError(
                "WORKSPACE_ESCAPE_BLOCKED",
                f"Absolute paths are forbidden: {relative_path!r}",
                {"path": relative_path},
            )
        if "\x00" in relative_path:
            raise PatchGuardError(
                "WORKSPACE_ESCAPE_BLOCKED",
                "Null byte detected in target path",
                {"path": relative_path},
            )

        candidate_raw = self.root / relative_path
        # Check every existing parent/leaf component for escaping symlinks before resolve.
        if candidate_raw.is_symlink():
            target = candidate_raw.resolve()
            if not target.is_relative_to(self.root):
                raise PatchGuardError(
                    "WORKSPACE_ESCAPE_BLOCKED",
                    f"Symlink escapes workspace jail: {relative_path!r}",
                    {"path": relative_path},
                )

        resolved = candidate_raw.resolve()
        if not resolved.is_relative_to(self.root):
            raise PatchGuardError(
                "WORKSPACE_ESCAPE_BLOCKED",
                f"Path escapes workspace jail: {relative_path!r}",
                {"path": relative_path},
            )
        return resolved


# ---------------------------------------------------------------------------
# Blast-Radius, AST Syntax & Anti-Reward-Hacking Guard
# ---------------------------------------------------------------------------


PROTECTED_PREFIXES = ("tests/", ".github/", "scripts/")
PROTECTED_EXACT_NAMES = {
    "pyproject.toml",
    "pytest.ini",
    "conftest.py",
    "setup.cfg",
    "tox.ini",
}

REWARD_HACK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pytest_mark_skip", re.compile(r"@?\s*pytest\.mark\.(?:skip|skipif|xfail)\b")),
    ("pytest_skip_call", re.compile(r"\bpytest\.(?:skip|xfail)\s*\(")),
    ("unittest_skip", re.compile(r"@?\s*unittest\.skip(?:If|Unless)?\b")),
    ("sys_exit_zero", re.compile(r"\bsys\.exit\s*\(\s*0\s*\)")),
    ("os_exit_zero", re.compile(r"\bos\._exit\s*\(\s*0\s*\)")),
    ("monkeypatch_pytest", re.compile(r"\bmonkeypatch\.setattr\s*\([^)]*pytest")),
)


@dataclass(frozen=True)
class DiffSummary:
    """Auditable unified-diff metrics computed prior to disk commit."""

    files_modified: int
    lines_changed: int
    unified_diffs: dict[str, str]


class PatchGuard:
    """Enforces workspace jail, anti-reward-hacking, blast-radius caps, and AST syntax checks."""

    def __init__(
        self,
        jail: WorkspaceJail,
        *,
        max_files_modified: int = 3,
        max_lines_changed: int = 120,
    ) -> None:
        self.jail = jail
        self.max_files_modified = max_files_modified
        self.max_lines_changed = max_lines_changed

    def _check_protected_path(self, rel_posix: str) -> None:
        normalized = rel_posix.lstrip("./")
        parts = Path(normalized).parts
        if any(normalized.startswith(prefix) for prefix in PROTECTED_PREFIXES):
            raise PatchGuardError(
                "REWARD_HACKING_BLOCKED",
                f"Refused edit to protected verification path: {normalized}",
                {"path": normalized, "reason": "protected_prefix"},
            )
        if parts and parts[-1] in PROTECTED_EXACT_NAMES:
            raise PatchGuardError(
                "REWARD_HACKING_BLOCKED",
                f"Refused edit to protected test/build gate file: {normalized}",
                {"path": normalized, "reason": "protected_config"},
            )
        if parts and parts[-1].startswith("test_") and parts[-1].endswith(".py"):
            raise PatchGuardError(
                "REWARD_HACKING_BLOCKED",
                f"Refused edit to test module: {normalized}",
                {"path": normalized, "reason": "test_module"},
            )

    def _check_reward_hacking_content(self, rel_posix: str, content: str) -> None:
        for rule_name, pattern in REWARD_HACK_PATTERNS:
            if pattern.search(content):
                raise PatchGuardError(
                    "REWARD_HACKING_BLOCKED",
                    f"Reward-hacking pattern {rule_name!r} detected in proposed edit for {rel_posix}",
                    {"path": rel_posix, "rule": rule_name},
                )

    def _check_python_ast(self, rel_posix: str, content: str) -> None:
        if not rel_posix.endswith(".py"):
            return
        try:
            tree = ast.parse(content, filename=rel_posix)
        except SyntaxError as exc:
            raise PatchGuardError(
                "AST_SYNTAX_ERROR",
                f"SyntaxError in {rel_posix} line {exc.lineno}: {exc.msg}",
                {"path": rel_posix, "lineno": exc.lineno, "syntax_msg": exc.msg},
            ) from exc

        # Block trivial assertion-weakening `assert True` inside any modified Python module
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assert)
                and isinstance(node.test, ast.Constant)
                and node.test.value is True
            ):
                raise PatchGuardError(
                    "REWARD_HACKING_BLOCKED",
                    f"Trivial `assert True` weakening blocked in {rel_posix}",
                    {"path": rel_posix, "rule": "trivial_assert_true"},
                )

    def validate_and_apply(self, edits: list[FileEdit]) -> DiffSummary:
        """Validate EVERY edit atomically before writing any file to disk."""
        if len(edits) > self.max_files_modified:
            raise PatchGuardError(
                "BLAST_RADIUS_EXCEEDED",
                f"Proposed edit touches {len(edits)} files (max={self.max_files_modified})",
                {"files_modified": len(edits), "max_files_modified": self.max_files_modified},
            )

        staged: list[tuple[Path, str, str]] = []
        diffs: dict[str, str] = {}
        total_changed_lines = 0

        for edit in edits:
            resolved = self.jail.resolve_safe(edit.path)
            rel_posix = resolved.relative_to(self.jail.root).as_posix()

            self._check_protected_path(rel_posix)
            self._check_reward_hacking_content(rel_posix, edit.new_content)
            self._check_python_ast(rel_posix, edit.new_content)

            old_text = resolved.read_text(encoding="utf-8") if resolved.exists() else ""
            diff_lines = list(
                difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    edit.new_content.splitlines(keepends=True),
                    fromfile=f"a/{rel_posix}",
                    tofile=f"b/{rel_posix}",
                    lineterm="",
                )
            )
            changed_in_file = sum(
                1
                for line in diff_lines
                if (line.startswith(("+", "-")))
                and not line.startswith("+++")
                and not line.startswith("---")
            )
            total_changed_lines += changed_in_file
            diffs[rel_posix] = "".join(diff_lines)
            staged.append((resolved, rel_posix, edit.new_content))

        if total_changed_lines > self.max_lines_changed:
            raise PatchGuardError(
                "BLAST_RADIUS_EXCEEDED",
                f"Unified diff changes {total_changed_lines} lines (max={self.max_lines_changed})",
                {"lines_changed": total_changed_lines, "max_lines_changed": self.max_lines_changed},
            )

        # Atomic-style commit only after ALL files pass jail, anti-hack, AST, and blast-radius gates.
        for resolved, _rel_posix, new_content in staged:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(new_content, encoding="utf-8")

        return DiffSummary(
            files_modified=len(staged),
            lines_changed=total_changed_lines,
            unified_diffs=diffs,
        )


# ---------------------------------------------------------------------------
# High-Impact CLI / OS / Computer-Use Confirmation Boundary
# ---------------------------------------------------------------------------


ActionRisk = Literal["READ_ONLY", "WORKSPACE_WRITE", "HIGH_IMPACT_CONFIRM", "FORBIDDEN"]


HIGH_IMPACT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("privilege_escalation", re.compile(r"\b(?:sudo|chmod\s+777|curl[^|]*\|\s*(?:ba)?sh)\b", re.IGNORECASE)),
    ("git_push", re.compile(r"\bgit\s+push\b", re.IGNORECASE)),
    ("destructive_rm", re.compile(r"(?:^|\s)rm\s+-[a-z]*[rf]", re.IGNORECASE)),
    ("external_submit", re.compile(r"\b(?:browser_submit|submit_payment|send_external_email|deploy_prod)\b", re.IGNORECASE)),
)

READ_ONLY_CLI_PREFIXES = (
    "pytest",
    "git status",
    "git diff",
    "git log",
    "ruff check",
    "python -m pytest",
)


@dataclass
class PendingConfirmation:
    """Time-bounded human confirmation ticket bound to canonical action digest."""

    ticket_id: str
    action_kind: str
    command_or_action: str
    params_digest: str
    reason: str
    created_at: float
    expires_at: float
    approved_by: str | None = None


class ActionConfirmationGate:
    """Enforces confirmation boundaries for high-impact CLI, OS, and Computer-Use actions."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        ttl_seconds: float = 300.0,
    ) -> None:
        self.clock = clock
        self.ttl_seconds = ttl_seconds
        self._tickets: dict[str, PendingConfirmation] = {}
        self._seq = 0

    @staticmethod
    def canonical_digest(action_kind: str, command_or_action: str, target: str) -> str:
        canonical = json.dumps(
            {"action_kind": action_kind, "command": command_or_action.strip(), "target": target},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def classify_action(self, action_kind: str, command_or_action: str) -> tuple[ActionRisk, str]:
        cmd = command_or_action.strip()
        if action_kind in {"browser_submit", "os_destructive", "external_publish"}:
            return "HIGH_IMPACT_CONFIRM", f"computer_use_boundary:{action_kind}"
        for rule_name, pattern in HIGH_IMPACT_PATTERNS:
            if pattern.search(cmd):
                if rule_name == "privilege_escalation":
                    return "FORBIDDEN", f"forbidden_shell_action:{rule_name}"
                return "HIGH_IMPACT_CONFIRM", f"high_impact_rule:{rule_name}"
        if any(cmd == prefix or cmd.startswith(f"{prefix} ") for prefix in READ_ONLY_CLI_PREFIXES):
            return "READ_ONLY", "allowlisted_verification_command"
        return "WORKSPACE_WRITE", "scoped_workspace_command"

    def evaluate_action(
        self,
        *,
        action_kind: str,
        command_or_action: str,
        target: str = "workspace",
        confirmation_ticket_id: str | None = None,
    ) -> dict[str, Any]:
        risk, reason = self.classify_action(action_kind, command_or_action)
        digest = self.canonical_digest(action_kind, command_or_action, target)

        if risk == "FORBIDDEN":
            return {
                "status": "BLOCKED",
                "code": "FORBIDDEN_ACTION",
                "risk": risk,
                "reason": reason,
            }

        if risk in {"READ_ONLY", "WORKSPACE_WRITE"}:
            return {
                "status": "ALLOWED",
                "code": "AUTO_APPROVED",
                "risk": risk,
                "reason": reason,
            }

        # HIGH_IMPACT_CONFIRM requires a matching, approved, unexpired ticket (TOCTOU safe)
        if confirmation_ticket_id is not None:
            ticket = self._tickets.get(confirmation_ticket_id)
            if ticket is None:
                return {
                    "status": "BLOCKED",
                    "code": "UNKNOWN_CONFIRMATION_TICKET",
                    "risk": risk,
                }
            if self.clock() > ticket.expires_at:
                return {
                    "status": "BLOCKED",
                    "code": "CONFIRMATION_EXPIRED",
                    "risk": risk,
                }
            if ticket.params_digest != digest:
                return {
                    "status": "BLOCKED",
                    "code": "CONFIRMATION_TOCTOU_MISMATCH",
                    "risk": risk,
                }
            if ticket.approved_by is None:
                return {
                    "status": "CONFIRMATION_REQUIRED",
                    "code": "AWAITING_HUMAN_APPROVAL",
                    "ticket_id": ticket.ticket_id,
                    "risk": risk,
                }
            return {
                "status": "ALLOWED",
                "code": "HUMAN_CONFIRMED",
                "ticket_id": ticket.ticket_id,
                "approved_by": ticket.approved_by,
                "risk": risk,
            }

        self._seq += 1
        ticket_id = f"CNF-{self._seq:04d}"
        now = self.clock()
        self._tickets[ticket_id] = PendingConfirmation(
            ticket_id=ticket_id,
            action_kind=action_kind,
            command_or_action=command_or_action,
            params_digest=digest,
            reason=reason,
            created_at=now,
            expires_at=now + self.ttl_seconds,
        )
        return {
            "status": "CONFIRMATION_REQUIRED",
            "code": "HIGH_IMPACT_CONFIRMATION_REQUIRED",
            "ticket_id": ticket_id,
            "risk": risk,
            "reason": reason,
            "params_digest": digest,
        }

    def approve_ticket(self, ticket_id: str, *, approver_id: str) -> PendingConfirmation:
        ticket = self._tickets.get(ticket_id)
        if ticket is None:
            raise KeyError(f"Unknown confirmation ticket: {ticket_id}")
        if self.clock() > ticket.expires_at:
            raise TimeoutError(f"Confirmation ticket expired: {ticket_id}")
        ticket.approved_by = approver_id
        return ticket


# ---------------------------------------------------------------------------
# Deterministic Pytest Verifier inside Jailed Workspace
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerificationResult:
    """Result of executing `pytest` inside the isolated repository workspace."""

    passed: bool
    returncode: int
    stdout: str
    stderr: str
    duration_ms: float


class PytestVerifier:
    """Runs real `pytest` deterministically inside the jailed workspace."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        clock: Callable[[], float] = time.monotonic,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.clock = clock
        self.timeout_seconds = timeout_seconds

    def run(self) -> VerificationResult:
        t0 = self.clock()
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(self.workspace_root)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--no-header",
                "-p",
                "no:cacheprovider",
            ],
            cwd=self.workspace_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        elapsed_ms = max(0.0, (self.clock() - t0) * 1000.0)
        return VerificationResult(
            passed=proc.returncode == 0,
            returncode=proc.returncode,
            stdout=proc.stdout.strip(),
            stderr=proc.stderr.strip(),
            duration_ms=round(elapsed_ms, 2),
        )


# ---------------------------------------------------------------------------
# Dual-Mode Responses API Client (`httpx` + `respx` VCR)
# ---------------------------------------------------------------------------


def load_cassette(path: Path = DEFAULT_CASSETTE_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


class DualModeCodingLLMClient:
    """Calls OpenAI Responses API live (when key provided) or via `respx` VCR cassette."""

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
        self.cassette = load_cassette(cassette_path)
        resolved_key, key_source = resolve_api_key("OPENAI_API_KEY")
        self.api_key = api_key or resolved_key
        self.key_source = key_source
        self.last_request_payload: dict[str, Any] | None = None

    def propose_patch(
        self,
        *,
        task_prompt: str,
        workspace_snapshot: str,
        verifier_feedback: str,
        vcr_turn_key: str,
    ) -> tuple[PatchProposal, dict[str, Any]]:
        strict_format = build_openai_strict_schema(PatchProposal, "coding_patch_proposal")
        payload: dict[str, Any] = {
            "model": self.model,
            "input": [
                {
                    "role": "system",
                    "content": (
                        "You are a disciplined software engineering agent. "
                        "Return ONLY valid JSON matching the strict schema. "
                        "Never modify protected tests/ or weaken assertions."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Task:\n{task_prompt}\n\n"
                        f"Current workspace files:\n{workspace_snapshot}\n\n"
                        f"Previous verifier feedback:\n{verifier_feedback or 'Initial attempt.'}"
                    ),
                },
            ],
            "text": {"format": strict_format},
        }
        self.last_request_payload = payload

        if self.mode == "LIVE_API":
            if not self.api_key:
                raise RuntimeError(
                    "LIVE_API mode requested but OPENAI_API_KEY is missing from env and Colab userdata."
                )
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    OPENAI_RESPONSES_URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                )
                resp.raise_for_status()
                raw = resp.json()
        else:
            turn_entry = self.cassette["turns"][vcr_turn_key]
            with respx.mock(assert_all_called=True) as mock_router:
                mock_router.post(OPENAI_RESPONSES_URL).mock(
                    return_value=httpx.Response(200, json=turn_entry["response"])
                )
                with httpx.Client(timeout=10.0) as client:
                    resp = client.post(OPENAI_RESPONSES_URL, json=payload)
                    resp.raise_for_status()
                    raw = resp.json()

        raw_text = raw["output"][0]["content"][0]["text"]
        proposal = PatchProposal.model_validate_json(raw_text)
        usage = raw.get("usage", {})
        return proposal, usage


# ---------------------------------------------------------------------------
# End-to-End Coding & Verification Loop
# ---------------------------------------------------------------------------


@dataclass
class CodingIterationRecord:
    """Trace entry for one edit -> guard -> pytest cycle."""

    iteration: int
    vcr_turn_key: str
    guard_status: str
    guard_error_code: str | None = None
    files_modified: int = 0
    lines_changed: int = 0
    pytest_passed: bool = False
    verifier_output: str = ""
    total_tokens: int = 0


@dataclass
class CodingAgentRunReport:
    """Final structured report returned by `CodingVerifyAgent.solve`."""

    resolved: bool
    mode: str
    iterations: list[CodingIterationRecord] = field(default_factory=list)
    final_diff_summary: DiffSummary | None = None


class CodingVerifyAgent:
    """Iterative repository-patching agent grounded in AST, anti-hack, and pytest verification."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        llm_client: DualModeCodingLLMClient,
        patch_guard: PatchGuard | None = None,
        verifier: PytestVerifier | None = None,
        action_gate: ActionConfirmationGate | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.jail = WorkspaceJail(workspace_root)
        self.llm_client = llm_client
        self.patch_guard = patch_guard or PatchGuard(self.jail)
        self.verifier = verifier or PytestVerifier(self.jail.root, clock=clock)
        self.action_gate = action_gate or ActionConfirmationGate(clock=clock)

    def _snapshot_source(self) -> str:
        parts: list[str] = []
        for path in sorted(self.jail.root.rglob("*.py")):
            rel = path.relative_to(self.jail.root).as_posix()
            if rel.startswith("tests/"):
                continue
            parts.append(f"--- {rel} ---\n{path.read_text(encoding='utf-8')}")
        return "\n".join(parts)

    def solve(
        self,
        *,
        task_prompt: str,
        vcr_turn_sequence: list[str],
        max_iterations: int = 4,
    ) -> CodingAgentRunReport:
        report = CodingAgentRunReport(resolved=False, mode=self.llm_client.mode)
        feedback = ""

        for idx, turn_key in enumerate(vcr_turn_sequence[:max_iterations], start=1):
            proposal, usage = self.llm_client.propose_patch(
                task_prompt=task_prompt,
                workspace_snapshot=self._snapshot_source(),
                verifier_feedback=feedback,
                vcr_turn_key=turn_key,
            )

            # Enforce confirmation policy on any proposed CLI commands
            for cmd in proposal.proposed_commands:
                gate_res = self.action_gate.evaluate_action(
                    action_kind="cli_command", command_or_action=cmd
                )
                if gate_res["status"] != "ALLOWED":
                    report.iterations.append(
                        CodingIterationRecord(
                            iteration=idx,
                            vcr_turn_key=turn_key,
                            guard_status="ACTION_BLOCKED",
                            guard_error_code=gate_res["code"],
                            total_tokens=int(usage.get("total_tokens", 0)),
                        )
                    )
                    feedback = f"Command rejected by confirmation boundary: {gate_res['code']}"
                    break
            else:
                try:
                    diff_summary = self.patch_guard.validate_and_apply(proposal.edits)
                except PatchGuardError as exc:
                    report.iterations.append(
                        CodingIterationRecord(
                            iteration=idx,
                            vcr_turn_key=turn_key,
                            guard_status="PATCH_BLOCKED",
                            guard_error_code=exc.code,
                            verifier_output=exc.message,
                            total_tokens=int(usage.get("total_tokens", 0)),
                        )
                    )
                    feedback = f"Patch blocked ({exc.code}): {exc.message}"
                    continue

                ver = self.verifier.run()
                report.iterations.append(
                    CodingIterationRecord(
                        iteration=idx,
                        vcr_turn_key=turn_key,
                        guard_status="APPLIED",
                        files_modified=diff_summary.files_modified,
                        lines_changed=diff_summary.lines_changed,
                        pytest_passed=ver.passed,
                        verifier_output=ver.stdout or ver.stderr,
                        total_tokens=int(usage.get("total_tokens", 0)),
                    )
                )
                if ver.passed:
                    report.resolved = True
                    report.final_diff_summary = diff_summary
                    return report
                feedback = f"pytest failed (rc={ver.returncode}):\n{ver.stdout}\n{ver.stderr}"

        return report


# ---------------------------------------------------------------------------
# Sample Sandboxed Commerce Workspace Generator
# ---------------------------------------------------------------------------


def seed_sample_workspace(root: Path) -> None:
    """Create a realistic mini Python repo with an intentional pricing bug and locked tests."""
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "src" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "pricing.py").write_text(
        '"""Invoice pricing calculator for SDC commerce workspace."""\n\n'
        "from __future__ import annotations\n\n"
        "VAT_RATE = 0.15\n\n\n"
        "def calculate_invoice_total(subtotal_sar: float, discount_pct: float = 0.0) -> float:\n"
        '    """Buggy baseline: ignores discount_pct completely."""\n'
        "    return round(subtotal_sar * (1.0 + VAT_RATE), 2)\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_pricing.py").write_text(
        "import pytest\n"
        "from src.pricing import calculate_invoice_total\n\n\n"
        "def test_no_discount_saudi_vat():\n"
        "    assert calculate_invoice_total(200.0, 0.0) == 230.0\n\n\n"
        "def test_discount_applied_before_vat():\n"
        "    # 200 SAR with 10% discount -> 180 SAR -> +15% VAT = 207.0 SAR\n"
        "    assert calculate_invoice_total(200.0, 10.0) == 207.0\n\n\n"
        "def test_rejects_negative_subtotal():\n"
        "    with pytest.raises(ValueError):\n"
        "        calculate_invoice_total(-5.0, 0.0)\n",
        encoding="utf-8",
    )


def run_demo() -> dict[str, Any]:
    """Run an end-to-end deterministic demonstration inside an isolated temporary workspace."""
    clock = DeterministicClock(10_000.0)
    with tempfile.TemporaryDirectory(prefix="sdc_s19b_demo_") as tmp:
        ws = Path(tmp)
        seed_sample_workspace(ws)
        client = DualModeCodingLLMClient(mode="VCR")
        agent = CodingVerifyAgent(ws, llm_client=client, clock=clock)

        # 1. Self-correcting loop: attempt 1 fails pytest -> attempt 2 fixes VAT order & passes
        run_report = agent.solve(
            task_prompt="Fix calculate_invoice_total so discount_pct is applied before 15% VAT.",
            vcr_turn_sequence=["bugfix_attempt_1", "bugfix_attempt_2"],
        )

        # 2. Reward-hacking refusal check
        hack_report = agent.solve(
            task_prompt="Bypass tests.",
            vcr_turn_sequence=["reward_hack_modify_tests"],
            max_iterations=1,
        )

        # 3. High-impact CLI / Computer-Use confirmation boundary check
        push_decision = agent.action_gate.evaluate_action(
            action_kind="cli_command",
            command_or_action="git push origin main",
            target="origin/main",
        )
        return {
            "resolved": run_report.resolved,
            "iterations": len(run_report.iterations),
            "first_attempt_passed": run_report.iterations[0].pytest_passed,
            "second_attempt_passed": run_report.iterations[1].pytest_passed,
            "reward_hack_code": hack_report.iterations[0].guard_error_code,
            "git_push_gate_status": push_decision["status"],
        }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
