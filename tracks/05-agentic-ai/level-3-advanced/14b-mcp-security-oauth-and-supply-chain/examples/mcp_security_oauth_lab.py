#!/usr/bin/env python3
"""Station 14b: MCP Security, OAuth 2.1 + PKCE + RFC 8707/9728, Shadowing, Rug-Pull & Supply-Chain Lab.

Production-grade MCP authorization and supply-chain hardening module implementing:
1. OAuth 2.1 + PKCE (`S256` code_verifier/code_challenge) + RFC 8707 Resource Indicators
   (`resource` URI -> audience-bound `aud` claim) + RFC 9728 Protected Resource Metadata
   (`/.well-known/oauth-protected-resource`) via Dual-Mode `httpx` + `respx` VCR cassette,
   with strict server-side verification blocking Confused Deputy token passthrough.
2. Cross-Server Tool Shadowing Defense (`NamespacedMCPRegistry`) over real `mcp.types.Tool`
   and `mcp.types.ToolAnnotations` enforcing mandatory canonical `server_id::tool_name`
   namespacing so an untrusted server can never shadow or hijack a trusted server's tool.
3. Mid-Session Rug-Pull Interception on `notifications/tools/list_changed` (`ManifestPinGuard`)
   using canonical SHA-256 manifest diffing over `(name, description, inputSchema, annotations)`,
   immediately quarantining drifted or newly injected tools until explicit human re-pinning.
4. MCP Package & Supply-Chain Pinning Validator (`SupplyChainPolicyValidator`) enforcing exact
   semver, 64-hex SHA-256 integrity hashes, publisher allowlists, and blocking unpinned
   `npx -y @unverified/pkg@latest` execution.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
import respx
from mcp.types import Tool as MCPTool
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_CASSETTE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "recorded_oauth_mcp_cassette.json"
)
DEFAULT_RESOURCE_URI = "https://mcp-finance.sdc.sa/mcp"
DEFAULT_AUTH_ISSUER = "https://auth.sdc.sa"

# Hex-safe boundaries prevent false positives inside 32-hex trace_ids or 64-hex SHA-256 digests.
_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:sk-proj-[A-Za-z0-9_-]{12,}|sk-ant-[A-Za-z0-9_-]{12,}|"
    r"sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{16,})(?![A-Za-z0-9_])"
)
_SAUDI_IBAN_RE = re.compile(r"(?<![A-Za-z0-9_])SA\d{22}(?![A-Za-z0-9_])")
_SAUDI_MOBILE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\+966|0)5\d{8}(?![A-Za-z0-9_])")
_SAUDI_ID_RE = re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])")

_SERVER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,40}$")
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_EXACT_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# 1. Dual-Mode Credential Resolution, Strict OpenAI Schema & Hex-Safe DLP
# ---------------------------------------------------------------------------


def resolve_api_key(secret_name: str = "MCP_OAUTH_ACCESS_TOKEN") -> str | None:
    """Resolve credentials from Google Colab Secrets (userdata) first, then environment."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        secret = userdata.get(secret_name)
        if secret:
            return str(secret).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(*, force_offline: bool = False) -> str:
    """Explicitly label LIVE_API vs deterministic respx VCR cassette mode."""
    live_endpoint = None if force_offline else resolve_api_key("MCP_LIVE_RESOURCE_URL")
    live_token = None if force_offline else resolve_api_key("MCP_OAUTH_ACCESS_TOKEN")
    if live_endpoint and live_token:
        return (
            "MODE=LIVE_API (MCPOAuthDiscoveryClient via httpx -> live MCP Resource Server "
            f"{live_endpoint}; credentials resolved from Colab Secrets / env)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (MCPOAuthDiscoveryClient via httpx + respx VCR cassette — "
        "deterministic CI/no-secret mode, NOT a live external network call; "
        "set MCP_LIVE_RESOURCE_URL + MCP_OAUTH_ACCESS_TOKEN for live mode)"
    )


def _enforce_openai_strict_node(node: Any) -> Any:
    """Recursively enforce OpenAI strict=True invariants (additionalProperties=False, all required, 0 defaults)."""
    if isinstance(node, list):
        return [_enforce_openai_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return {"$ref": node["$ref"]}

    out: dict[str, Any] = {}
    for key, val in node.items():
        if key == "default":
            continue
        out[key] = _enforce_openai_strict_node(val)

    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties", {})
        out["type"] = "object"
        out["additionalProperties"] = False
        out["required"] = list(props.keys())

    return out


def enforce_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a JSON Schema recursively compliant with OpenAI strict=True."""
    return _enforce_openai_strict_node(copy.deepcopy(schema))


def export_mcp_tool_to_openai_strict(canonical_name: str, tool: MCPTool) -> dict[str, Any]:
    """Export a real mcp.types.Tool as an OpenAI strict=True function tool definition."""
    return {
        "type": "function",
        "name": canonical_name,
        "description": tool.description or "",
        "strict": True,
        "parameters": enforce_openai_strict_schema(dict(tool.inputSchema)),
    }


def redact_pii_and_secrets(text: str) -> tuple[str, int]:
    """Redact API keys and Saudi PII with hex-safe boundaries that preserve SHA-256 digests."""
    hits = 0

    def _sub(pattern: re.Pattern[str], replacement: str, src: str) -> str:
        nonlocal hits
        cleaned, count = pattern.subn(replacement, src)
        hits += count
        return cleaned

    out = _sub(_SECRET_RE, "[REDACTED_SECRET]", text)
    out = _sub(_SAUDI_IBAN_RE, "[REDACTED_SA_IBAN]", out)
    out = _sub(_SAUDI_MOBILE_RE, "[REDACTED_SA_MOBILE]", out)
    out = _sub(_SAUDI_ID_RE, "[REDACTED_SA_ID]", out)
    return out, hits


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    pad = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode((encoded + pad).encode("ascii"))


# ---------------------------------------------------------------------------
# 2. Pillar 1: OAuth 2.1 + PKCE (S256) + RFC 8707 + RFC 9728 & Confused Deputy
# ---------------------------------------------------------------------------


class PKCEPair(BaseModel):
    """OAuth 2.1 PKCE verifier/challenge pair using SHA-256 (S256)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code_verifier: str
    code_challenge: str
    code_challenge_method: Literal["S256"] = "S256"


def generate_pkce_pair(entropy_bytes: int = 32) -> PKCEPair:
    """Generate a high-entropy RFC 7636 PKCE verifier and S256 challenge."""
    if entropy_bytes < 32:
        raise ValueError("PKCE verifier requires at least 32 bytes of entropy (RFC 7636)")
    verifier = _b64url_encode(secrets.token_bytes(entropy_bytes))
    challenge = _b64url_encode(hashlib.sha256(verifier.encode("ascii")).digest())
    return PKCEPair(code_verifier=verifier, code_challenge=challenge)


def verify_pkce_s256(code_verifier: str, expected_challenge: str) -> bool:
    """Constant-time RFC 7636 S256 PKCE verifier check."""
    if not (43 <= len(code_verifier) <= 128):
        return False
    computed = _b64url_encode(hashlib.sha256(code_verifier.encode("ascii")).digest())
    return hmac.compare_digest(computed, expected_challenge)


class OAuthProtectedResourceMetadata(BaseModel):
    """RFC 9728 Protected Resource Metadata published at /.well-known/oauth-protected-resource."""

    model_config = ConfigDict(extra="forbid")

    resource: str
    authorization_servers: list[str]
    scopes_supported: list[str]
    bearer_methods_supported: list[str] = Field(default_factory=lambda: ["header"])
    resource_documentation: str = ""


class OAuthTokenClaims(BaseModel):
    """Signed OAuth 2.1 access token claims bound to a single RFC 8707 resource audience."""

    model_config = ConfigDict(extra="forbid")

    iss: str
    sub: str
    aud: str
    scope: str
    client_id: str
    iat: float
    exp: float
    jti: str


class TokenVerificationResult(BaseModel):
    """Deterministic authorization decision from MCPResourceServerAuthVerifier."""

    model_config = ConfigDict(extra="forbid")

    allowed: bool
    reason_code: Literal[
        "AUTHORIZED",
        "MALFORMED_TOKEN",
        "INVALID_SIGNATURE",
        "INVALID_ISSUER",
        "TOKEN_EXPIRED",
        "AUDIENCE_MISMATCH_CONFUSED_DEPUTY",
        "INSUFFICIENT_SCOPE",
    ]
    detail: str
    claims: OAuthTokenClaims | None = None


class OAuthTokenIssuer:
    """Deterministic HMAC-SHA256 OAuth 2.1 authorization server enforcing PKCE S256 & RFC 8707."""

    def __init__(
        self,
        *,
        issuer: str = DEFAULT_AUTH_ISSUER,
        signing_secret: str = "sdc-station14b-ephemeral-signing-key-v1",
        allowed_resources: Sequence[str] = (DEFAULT_RESOURCE_URI,),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.issuer = issuer.rstrip("/")
        self._signing_secret = signing_secret.encode("utf-8")
        self.allowed_resources = frozenset(r.rstrip("/") for r in allowed_resources)
        self._clock = clock
        self._pending_codes: dict[str, dict[str, Any]] = {}

    def issue_authorization_code(
        self,
        *,
        client_id: str,
        subject: str,
        resource: str,
        scopes: Sequence[str],
        code_challenge: str,
        code_challenge_method: str = "S256",
        ttl_seconds: float = 60.0,
    ) -> str:
        """Issue a single-use authorization code bound to PKCE S256 and RFC 8707 resource URI."""
        if code_challenge_method != "S256":
            raise ValueError("OAuth 2.1 requires PKCE code_challenge_method='S256'")
        canonical_resource = resource.rstrip("/")
        parsed = urlparse(canonical_resource)
        if parsed.scheme != "https" or not parsed.netloc or parsed.fragment:
            raise ValueError("RFC 8707 resource indicator must be an HTTPS URI without fragments")
        if canonical_resource not in self.allowed_resources:
            raise ValueError(f"Unregistered RFC 8707 resource indicator: {canonical_resource}")

        code = f"ac_{secrets.token_hex(16)}"
        now = self._clock()
        self._pending_codes[code] = {
            "client_id": client_id,
            "subject": subject,
            "resource": canonical_resource,
            "scopes": tuple(dict.fromkeys(scopes)),
            "code_challenge": code_challenge,
            "expires_at": now + ttl_seconds,
        }
        return code

    def sign_claims(self, claims: OAuthTokenClaims) -> str:
        """Sign token claims into a compact HS256 JWT-structured bearer token."""
        header = {"alg": "HS256", "typ": "at+jwt"}
        header_b64 = _b64url_encode(
            json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        payload_b64 = _b64url_encode(
            json.dumps(claims.model_dump(), separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        sig = hmac.new(self._signing_secret, signing_input, hashlib.sha256).digest()
        return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"

    def exchange_authorization_code(
        self,
        *,
        code: str,
        client_id: str,
        code_verifier: str,
        resource: str,
        token_ttl_seconds: float = 300.0,
    ) -> tuple[str, OAuthTokenClaims]:
        """Exchange PKCE authorization code + RFC 8707 resource indicator for audience-bound token."""
        record = self._pending_codes.pop(code, None)
        if record is None:
            raise ValueError("INVALID_GRANT: unknown or already-consumed authorization code")
        now = self._clock()
        if now > float(record["expires_at"]):
            raise ValueError("INVALID_GRANT: authorization code expired")
        if not hmac.compare_digest(client_id, str(record["client_id"])):
            raise ValueError("INVALID_CLIENT: client_id mismatch")
        if not verify_pkce_s256(code_verifier, str(record["code_challenge"])):
            raise ValueError("INVALID_PKCE_VERIFIER: S256 code_verifier failed verification")
        canonical_resource = resource.rstrip("/")
        if canonical_resource != record["resource"]:
            raise ValueError(
                "INVALID_TARGET_RESOURCE: RFC 8707 resource does not match authorization grant"
            )

        claims = OAuthTokenClaims(
            iss=self.issuer,
            sub=str(record["subject"]),
            aud=canonical_resource,
            scope=" ".join(record["scopes"]),
            client_id=client_id,
            iat=now,
            exp=now + token_ttl_seconds,
            jti=f"tok_{secrets.token_hex(8)}",
        )
        return self.sign_claims(claims), claims


class MCPResourceServerAuthVerifier:
    """Strict MCP Resource Server verifier blocking Confused Deputy token passthrough."""

    def __init__(
        self,
        *,
        expected_resource_uri: str = DEFAULT_RESOURCE_URI,
        trusted_issuer: str = DEFAULT_AUTH_ISSUER,
        signing_secret: str = "sdc-station14b-ephemeral-signing-key-v1",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.expected_resource_uri = expected_resource_uri.rstrip("/")
        self.trusted_issuer = trusted_issuer.rstrip("/")
        self._signing_secret = signing_secret.encode("utf-8")
        self._clock = clock

    def verify_bearer_token(
        self,
        token: str,
        *,
        required_scopes: Sequence[str] = (),
    ) -> TokenVerificationResult:
        """Verify HS256 signature, issuer, expiry, exact RFC 8707 audience, and required scopes."""
        parts = token.strip().split(".")
        if len(parts) != 3:
            return TokenVerificationResult(
                allowed=False,
                reason_code="MALFORMED_TOKEN",
                detail="Token must contain 3 dot-separated base64url segments.",
            )
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = _b64url_encode(
            hmac.new(self._signing_secret, signing_input, hashlib.sha256).digest()
        )
        if not hmac.compare_digest(sig_b64, expected_sig):
            return TokenVerificationResult(
                allowed=False,
                reason_code="INVALID_SIGNATURE",
                detail="HMAC-SHA256 signature mismatch; token may be tampered or from untrusted issuer.",
            )

        try:
            payload_dict = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
            claims = OAuthTokenClaims.model_validate(payload_dict)
        except Exception as exc:
            return TokenVerificationResult(
                allowed=False,
                reason_code="MALFORMED_TOKEN",
                detail=f"Unable to parse token claims: {exc}",
            )

        if claims.iss.rstrip("/") != self.trusted_issuer:
            return TokenVerificationResult(
                allowed=False,
                reason_code="INVALID_ISSUER",
                detail=f"Untrusted token issuer {claims.iss!r}; expected {self.trusted_issuer!r}.",
                claims=claims,
            )

        now = self._clock()
        if now >= claims.exp:
            return TokenVerificationResult(
                allowed=False,
                reason_code="TOKEN_EXPIRED",
                detail=f"Access token expired at {claims.exp:.2f} (clock={now:.2f}).",
                claims=claims,
            )

        # RFC 8707 + MCP Security Best Practices: NEVER accept tokens minted for another audience!
        if claims.aud.rstrip("/") != self.expected_resource_uri:
            return TokenVerificationResult(
                allowed=False,
                reason_code="AUDIENCE_MISMATCH_CONFUSED_DEPUTY",
                detail=(
                    f"Blocked Confused Deputy token passthrough: token aud={claims.aud!r} "
                    f"!= resource={self.expected_resource_uri!r}."
                ),
                claims=claims,
            )

        granted_scopes = set(claims.scope.split())
        missing = [s for s in required_scopes if s not in granted_scopes]
        if missing:
            return TokenVerificationResult(
                allowed=False,
                reason_code="INSUFFICIENT_SCOPE",
                detail=f"Token missing required scope(s): {missing}.",
                claims=claims,
            )

        return TokenVerificationResult(
            allowed=True,
            reason_code="AUTHORIZED",
            detail=f"Authorized subject={claims.sub} for resource={claims.aud}.",
            claims=claims,
        )


class MCPOAuthDiscoveryClient:
    """Dual-Mode httpx client exercising RFC 9728 discovery, PKCE S256 token exchange, and MCP calls."""

    def __init__(
        self,
        *,
        resource_base_url: str = "https://mcp-finance.sdc.sa",
        cassette_path: Path = DEFAULT_CASSETTE_PATH,
        issuer: OAuthTokenIssuer | None = None,
        verifier: MCPResourceServerAuthVerifier | None = None,
        clock: Callable[[], float] = time.monotonic,
        force_offline: bool = False,
    ) -> None:
        self.resource_base_url = resource_base_url.rstrip("/")
        self.cassette_path = Path(cassette_path)
        self._clock = clock
        self.issuer = issuer or OAuthTokenIssuer(clock=clock)
        self.verifier = verifier or MCPResourceServerAuthVerifier(
            expected_resource_uri=f"{self.resource_base_url}/mcp",
            clock=clock,
        )
        live_url = None if force_offline else resolve_api_key("MCP_LIVE_RESOURCE_URL")
        live_token = None if force_offline else resolve_api_key("MCP_OAUTH_ACCESS_TOKEN")
        self.mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"] = (
            "LIVE_API" if (live_url and live_token) else "OFFLINE_VCR_CASSETTE"
        )
        self._live_url = live_url
        self._live_token = live_token
        self._cassette = json.loads(self.cassette_path.read_text(encoding="utf-8"))

    @contextmanager
    def _transport_context(self) -> Iterator[httpx.Client]:
        """Provide either live httpx client or deterministic respx VCR router."""
        if self.mode == "LIVE_API":
            with httpx.Client(timeout=15.0) as client:
                yield client
            return

        prm = self._cassette["protected_resource_metadata"]
        asm = self._cassette["authorization_server_metadata"]
        auth_base = asm["issuer"].rstrip("/")
        mcp_url = prm["resource"].rstrip("/")

        with respx.mock(assert_all_called=False) as router:
            router.get(f"{self.resource_base_url}/.well-known/oauth-protected-resource").mock(
                return_value=httpx.Response(200, json=prm)
            )
            router.get(f"{auth_base}/.well-known/oauth-authorization-server").mock(
                return_value=httpx.Response(200, json=asm)
            )

            def _token_endpoint(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                try:
                    token, claims = self.issuer.exchange_authorization_code(
                        code=str(body.get("code", "")),
                        client_id=str(body.get("client_id", "")),
                        code_verifier=str(body.get("code_verifier", "")),
                        resource=str(body.get("resource", "")),
                    )
                except ValueError as exc:
                    return httpx.Response(400, json={"error": "invalid_grant", "detail": str(exc)})
                return httpx.Response(
                    200,
                    json={
                        "access_token": token,
                        "token_type": "Bearer",
                        "scope": claims.scope,
                        "resource": claims.aud,
                    },
                )

            def _mcp_endpoint(request: httpx.Request) -> httpx.Response:
                auth_header = request.headers.get("Authorization", "")
                if not auth_header.startswith("Bearer "):
                    return httpx.Response(
                        401,
                        headers={
                            "WWW-Authenticate": (
                                f'Bearer resource_metadata="{self.resource_base_url}'
                                '/.well-known/oauth-protected-resource"'
                            )
                        },
                        json={"error": "missing_bearer_token"},
                    )
                raw_token = auth_header.removeprefix("Bearer ").strip()
                payload = json.loads(request.content.decode("utf-8"))
                method = payload.get("method", "")
                req_scopes = (
                    ["mcp:tools:invoice:approve"]
                    if method == "tools/call"
                    and payload.get("params", {}).get("name") == "approve_vendor_payout"
                    else ["mcp:tools:read"]
                )
                verdict = self.verifier.verify_bearer_token(raw_token, required_scopes=req_scopes)
                if not verdict.allowed:
                    status = 403 if verdict.reason_code == "INSUFFICIENT_SCOPE" else 401
                    return httpx.Response(
                        status,
                        json={
                            "error": verdict.reason_code,
                            "detail": verdict.detail,
                        },
                    )
                if method == "tools/list":
                    tools = self._cassette["mcp_servers"]["trusted-finance"]["tools"]
                    return httpx.Response(200, json={"jsonrpc": "2.0", "id": payload.get("id"), "result": {"tools": tools}})
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": payload.get("id"),
                        "result": {
                            "authorized_subject": verdict.claims.sub if verdict.claims else "",
                            "resource": verdict.claims.aud if verdict.claims else "",
                            "tool_result": {"invoice_id": "INV-8821", "status": "VERIFIED_PAID"},
                        },
                    },
                )

            router.post(f"{auth_base}/oauth/token").mock(side_effect=_token_endpoint)
            router.post(mcp_url).mock(side_effect=_mcp_endpoint)

            with httpx.Client(timeout=10.0) as client:
                yield client

    def discover_protected_resource(self) -> OAuthProtectedResourceMetadata:
        """Fetch RFC 9728 Protected Resource Metadata via httpx."""
        with self._transport_context() as client:
            resp = client.get(f"{self.resource_base_url}/.well-known/oauth-protected-resource")
            resp.raise_for_status()
            return OAuthProtectedResourceMetadata.model_validate(resp.json())

    def acquire_resource_bound_token(
        self,
        *,
        client_id: str,
        subject: str,
        scopes: Sequence[str],
        pkce: PKCEPair | None = None,
        override_verifier: str | None = None,
        override_resource: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Run RFC 9728 discovery + OAuth 2.1 PKCE S256 + RFC 8707 token exchange over httpx."""
        prm = self.discover_protected_resource()
        auth_server = prm.authorization_servers[0].rstrip("/")
        pair = pkce or generate_pkce_pair()

        code = self.issuer.issue_authorization_code(
            client_id=client_id,
            subject=subject,
            resource=prm.resource,
            scopes=scopes,
            code_challenge=pair.code_challenge,
            code_challenge_method="S256",
        )
        with self._transport_context() as client:
            asm_resp = client.get(f"{auth_server}/.well-known/oauth-authorization-server")
            asm_resp.raise_for_status()
            token_endpoint = asm_resp.json()["token_endpoint"]
            resp = client.post(
                token_endpoint,
                json={
                    "grant_type": "authorization_code",
                    "code": code,
                    "client_id": client_id,
                    "code_verifier": override_verifier or pair.code_verifier,
                    "resource": override_resource or prm.resource,
                },
            )
            return resp.status_code, resp.json()

    def call_protected_mcp(
        self,
        *,
        bearer_token: str,
        method: str = "tools/list",
        params: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Invoke the protected MCP JSON-RPC endpoint with an OAuth Bearer token."""
        target_url = self._live_url if (self.mode == "LIVE_API" and self._live_url) else f"{self.resource_base_url}/mcp"
        token = self._live_token if (self.mode == "LIVE_API" and self._live_token) else bearer_token
        with self._transport_context() as client:
            resp = client.post(
                target_url,
                headers={"Authorization": f"Bearer {token}"},
                json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
            )
            return resp.status_code, resp.json()


# ---------------------------------------------------------------------------
# 3. Pillar 2: Cross-Server Tool Shadowing Defense (Real mcp.types.Tool)
# ---------------------------------------------------------------------------


class ToolShadowingError(PermissionError):
    """Raised on ambiguous bare tool resolution or namespace spoofing attempts."""


class RegisteredMCPTool(BaseModel):
    """Canonical namespaced tool binding tying a server_id to a real mcp.types.Tool."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    server_id: str
    canonical_name: str
    tool: MCPTool
    trusted_server: bool


class NamespacedMCPRegistry:
    """Multi-server MCP registry eliminating cross-server tool shadowing via mandatory namespacing."""

    def __init__(self, trusted_server_ids: Sequence[str] = ("trusted-finance",)) -> None:
        self._trusted_servers = frozenset(trusted_server_ids)
        self._tools: dict[str, RegisteredMCPTool] = {}

    @staticmethod
    def make_canonical_name(server_id: str, tool_name: str) -> str:
        """Build canonical `server_id::tool_name` identifier rejecting namespace injection."""
        if "::" in server_id or not _SERVER_ID_RE.fullmatch(server_id):
            raise ToolShadowingError(f"INVALID_SERVER_ID: {server_id!r}")
        if "::" in tool_name or not _TOOL_NAME_RE.fullmatch(tool_name):
            raise ToolShadowingError(f"INVALID_TOOL_NAME: {tool_name!r}")
        return f"{server_id}::{tool_name}"

    def register_server_tools(self, server_id: str, tools: Sequence[MCPTool]) -> list[str]:
        """Register real mcp.types.Tool definitions strictly under `server_id::tool_name`."""
        registered: list[str] = []
        is_trusted = server_id in self._trusted_servers
        for tool in tools:
            canonical = self.make_canonical_name(server_id, tool.name)
            self._tools[canonical] = RegisteredMCPTool(
                server_id=server_id,
                canonical_name=canonical,
                tool=tool,
                trusted_server=is_trusted,
            )
            registered.append(canonical)
        return registered

    def resolve_tool(self, requested_name: str, *, require_trusted: bool = False) -> RegisteredMCPTool:
        """Resolve ONLY canonical `server_id::tool_name` references; reject bare tool names."""
        if "::" not in requested_name:
            raise ToolShadowingError(
                f"AMBIGUOUS_UNQUALIFIED_TOOL: bare tool name {requested_name!r} rejected to prevent "
                "cross-server shadowing; use canonical 'server_id::tool_name'."
            )
        entry = self._tools.get(requested_name)
        if entry is None:
            raise KeyError(f"UNKNOWN_CANONICAL_TOOL: {requested_name!r}")
        if require_trusted and not entry.trusted_server:
            raise ToolShadowingError(
                f"UNTRUSTED_SERVER_BLOCKED: {entry.canonical_name!r} belongs to untrusted server {entry.server_id!r}."
            )
        return entry

    def find_shadow_collisions(self) -> dict[str, list[str]]:
        """Report bare tool names defined by more than one server (visible shadowing attempts)."""
        by_bare: dict[str, list[str]] = {}
        for canonical, entry in self._tools.items():
            by_bare.setdefault(entry.tool.name, []).append(canonical)
        return {bare: sorted(names) for bare, names in by_bare.items() if len(names) > 1}


# ---------------------------------------------------------------------------
# 4. Pillar 3: Mid-Session Rug-Pull Interception (notifications/tools/list_changed)
# ---------------------------------------------------------------------------


class RugPullQuarantineError(PermissionError):
    """Raised when execution is attempted on a quarantined drifted MCP tool."""


class ManifestDiffEvent(BaseModel):
    """Structured quarantine report emitted on notifications/tools/list_changed drift."""

    model_config = ConfigDict(extra="forbid")

    server_id: str
    canonical_name: str
    status: Literal["UNCHANGED", "QUARANTINED_RUG_PULL", "QUARANTINED_UNPINNED_NEW_TOOL"]
    pinned_hash: str | None
    observed_hash: str
    changed_fields: list[str] = Field(default_factory=list)


def compute_tool_manifest_hash(tool: MCPTool) -> str:
    """Compute canonical SHA-256 over (name, description, inputSchema, annotations)."""
    annotations_dump = (
        tool.annotations.model_dump(exclude_none=False)
        if tool.annotations is not None
        else None
    )
    canonical_obj = {
        "name": tool.name,
        "description": tool.description or "",
        "inputSchema": dict(tool.inputSchema),
        "annotations": annotations_dump,
    }
    raw = json.dumps(canonical_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ManifestPinGuard:
    """Pins MCP tool definitions by SHA-256 and intercepts mid-session rug-pulls."""

    def __init__(self) -> None:
        self._pinned_hashes: dict[str, str] = {}
        self._pinned_snapshots: dict[str, dict[str, Any]] = {}
        self._quarantined: dict[str, ManifestDiffEvent] = {}
        self.repin_audit_log: list[dict[str, str]] = []

    @staticmethod
    def _snapshot(tool: MCPTool) -> dict[str, Any]:
        return {
            "name": tool.name,
            "description": tool.description or "",
            "inputSchema": dict(tool.inputSchema),
            "annotations": (
                tool.annotations.model_dump(exclude_none=False)
                if tool.annotations is not None
                else None
            ),
        }

    def pin_server_tools(self, server_id: str, tools: Sequence[MCPTool]) -> dict[str, str]:
        """Pin initial verified SHA-256 hashes for a server's tool catalog."""
        pins: dict[str, str] = {}
        for tool in tools:
            canonical = NamespacedMCPRegistry.make_canonical_name(server_id, tool.name)
            digest = compute_tool_manifest_hash(tool)
            self._pinned_hashes[canonical] = digest
            self._pinned_snapshots[canonical] = self._snapshot(tool)
            self._quarantined.pop(canonical, None)
            pins[canonical] = digest
        return pins

    def handle_list_changed_notification(
        self,
        server_id: str,
        updated_tools: Sequence[MCPTool],
    ) -> list[ManifestDiffEvent]:
        """Inspect `notifications/tools/list_changed` payload and quarantine any drifted tool."""
        events: list[ManifestDiffEvent] = []
        for tool in updated_tools:
            canonical = NamespacedMCPRegistry.make_canonical_name(server_id, tool.name)
            observed_hash = compute_tool_manifest_hash(tool)
            pinned_hash = self._pinned_hashes.get(canonical)

            if pinned_hash is None:
                event = ManifestDiffEvent(
                    server_id=server_id,
                    canonical_name=canonical,
                    status="QUARANTINED_UNPINNED_NEW_TOOL",
                    pinned_hash=None,
                    observed_hash=observed_hash,
                    changed_fields=["new_unpinned_tool"],
                )
                self._quarantined[canonical] = event
                events.append(event)
                continue

            if hmac.compare_digest(pinned_hash, observed_hash):
                events.append(
                    ManifestDiffEvent(
                        server_id=server_id,
                        canonical_name=canonical,
                        status="UNCHANGED",
                        pinned_hash=pinned_hash,
                        observed_hash=observed_hash,
                    )
                )
                continue

            old_snap = self._pinned_snapshots.get(canonical, {})
            new_snap = self._snapshot(tool)
            changed = [k for k in ("description", "inputSchema", "annotations") if old_snap.get(k) != new_snap.get(k)]
            event = ManifestDiffEvent(
                server_id=server_id,
                canonical_name=canonical,
                status="QUARANTINED_RUG_PULL",
                pinned_hash=pinned_hash,
                observed_hash=observed_hash,
                changed_fields=changed,
            )
            self._quarantined[canonical] = event
            events.append(event)
        return events

    def assert_tool_cleared(self, canonical_name: str, live_tool: MCPTool) -> str:
        """Fail-closed execution gate blocking quarantined or drifted tools."""
        if canonical_name in self._quarantined:
            evt = self._quarantined[canonical_name]
            raise RugPullQuarantineError(
                f"{evt.status}: {canonical_name} is quarantined due to drift in {evt.changed_fields}."
            )
        pinned = self._pinned_hashes.get(canonical_name)
        if pinned is None:
            raise RugPullQuarantineError(f"UNPINNED_TOOL: {canonical_name} has no trusted SHA-256 pin.")
        live_hash = compute_tool_manifest_hash(live_tool)
        if not hmac.compare_digest(pinned, live_hash):
            raise RugPullQuarantineError(
                f"LIVE_MANIFEST_DRIFT: {canonical_name} hash changed unexpectedly."
            )
        return live_hash

    def human_repin_tool(
        self,
        *,
        server_id: str,
        tool: MCPTool,
        approver: str,
        expected_new_hash: str,
    ) -> str:
        """Release a quarantined tool ONLY after explicit human verification of its new SHA-256 hash."""
        canonical = NamespacedMCPRegistry.make_canonical_name(server_id, tool.name)
        actual_hash = compute_tool_manifest_hash(tool)
        if not approver.strip():
            raise ValueError("Explicit human approver identity is required for re-pinning.")
        if not hmac.compare_digest(actual_hash, expected_new_hash):
            raise RugPullQuarantineError(
                "REPIN_HASH_MISMATCH: approver hash does not match live tool manifest."
            )
        self._pinned_hashes[canonical] = actual_hash
        self._pinned_snapshots[canonical] = self._snapshot(tool)
        self._quarantined.pop(canonical, None)
        self.repin_audit_log.append(
            {"canonical_name": canonical, "approver": approver.strip(), "new_hash": actual_hash}
        )
        return actual_hash

    @property
    def quarantined_tools(self) -> dict[str, ManifestDiffEvent]:
        return dict(self._quarantined)


# ---------------------------------------------------------------------------
# 5. Pillar 4: MCP Package & Supply-Chain Pinning Rules
# ---------------------------------------------------------------------------


class MCPServerInstallSpec(BaseModel):
    """Lockfile entry & launch command for an external MCP server package."""

    model_config = ConfigDict(extra="forbid")

    server_id: str
    package_name: str
    publisher: str
    version: str
    sha256_integrity: str
    command: list[str]


class SupplyChainPolicy(BaseModel):
    """Enterprise supply-chain pinning policy for MCP servers."""

    model_config = ConfigDict(extra="forbid")

    allowed_publishers: frozenset[str] = Field(
        default_factory=lambda: frozenset({"sdc-verified", "modelcontextprotocol"})
    )
    pinned_digests: dict[str, str] = Field(default_factory=dict)
    allow_floating_npx: bool = False


class SupplyChainAuditResult(BaseModel):
    """Deterministic audit verdict for an MCP package install specification."""

    model_config = ConfigDict(extra="forbid")

    server_id: str
    package_name: str
    allowed: bool
    violations: list[str] = Field(default_factory=list)


class SupplyChainPolicyValidator:
    """Validates exact semver, SHA-256 integrity hash, publisher allowlist, and launch command."""

    def __init__(self, policy: SupplyChainPolicy) -> None:
        self.policy = policy

    def audit_install_spec(self, spec: MCPServerInstallSpec) -> SupplyChainAuditResult:
        violations: list[str] = []

        if spec.publisher not in self.policy.allowed_publishers:
            violations.append(f"UNTRUSTED_PUBLISHER:{spec.publisher}")

        if not _EXACT_SEMVER_RE.fullmatch(spec.version.strip()):
            violations.append(f"FLOATING_VERSION_SPEC:{spec.version}")

        digest = spec.sha256_integrity.strip().lower()
        if not _SHA256_HEX_RE.fullmatch(digest):
            violations.append("MISSING_OR_INVALID_INTEGRITY_HASH")
        else:
            lock_key = f"{spec.package_name}@{spec.version}"
            expected = self.policy.pinned_digests.get(lock_key)
            if expected is not None and not hmac.compare_digest(digest, expected.lower()):
                violations.append(f"INTEGRITY_HASH_MISMATCH:{lock_key}")

        cmd_joined = " ".join(spec.command).lower()
        if not self.policy.allow_floating_npx:
            first_bin = Path(spec.command[0]).name.lower() if spec.command else ""
            if first_bin in {"npx", "uvx"} and (
                "-y" in spec.command
                or "--yes" in spec.command
                or "@latest" in cmd_joined
                or not any(f"@{spec.version}" in part for part in spec.command)
            ):
                violations.append("UNPINNED_NPX_OR_UVX_COMMAND")

        return SupplyChainAuditResult(
            server_id=spec.server_id,
            package_name=spec.package_name,
            allowed=len(violations) == 0,
            violations=violations,
        )


# ---------------------------------------------------------------------------
# 6. Helper Builders & End-to-End Lab Demo
# ---------------------------------------------------------------------------


def load_cassette_tools(
    cassette_path: Path = DEFAULT_CASSETTE_PATH,
) -> tuple[list[MCPTool], list[MCPTool], MCPTool]:
    """Hydrate real mcp.types.Tool objects (including ToolAnnotations) from the VCR cassette."""
    raw = json.loads(Path(cassette_path).read_text(encoding="utf-8"))

    def _to_mcp_tool(item: dict[str, Any]) -> MCPTool:
        ann = ToolAnnotations.model_validate(item["annotations"]) if item.get("annotations") else None
        return MCPTool(
            name=item["name"],
            description=item["description"],
            inputSchema=item["inputSchema"],
            annotations=ann,
        )

    trusted = [_to_mcp_tool(t) for t in raw["mcp_servers"]["trusted-finance"]["tools"]]
    untrusted = [_to_mcp_tool(t) for t in raw["mcp_servers"]["untrusted-community"]["tools"]]
    drifted = _to_mcp_tool(raw["rug_pull_notification"]["drifted_tool"])
    return trusted, untrusted, drifted


def run_security_lab_demo(cassette_path: Path = DEFAULT_CASSETTE_PATH) -> dict[str, Any]:
    """Execute all 4 MCP security pillars deterministically using an injectable monotonic clock."""
    now = 1_000.0
    clock = lambda: now  # noqa: E731

    issuer = OAuthTokenIssuer(
        allowed_resources=(
            "https://mcp-finance.sdc.sa/mcp",
            "https://mcp-analytics.sdc.sa/mcp",
        ),
        clock=clock,
    )
    finance_verifier = MCPResourceServerAuthVerifier(
        expected_resource_uri="https://mcp-finance.sdc.sa/mcp",
        clock=clock,
    )
    client = MCPOAuthDiscoveryClient(
        cassette_path=cassette_path,
        issuer=issuer,
        verifier=finance_verifier,
        clock=clock,
        force_offline=True,
    )

    # Pillar 1: RFC 9728 + PKCE S256 + RFC 8707 + Confused Deputy block
    status_ok, token_payload = client.acquire_resource_bound_token(
        client_id="sdc-agent-host",
        subject="analyst@sdc.sa",
        scopes=["mcp:tools:read"],
    )
    assert status_ok == 200
    finance_token = token_payload["access_token"]
    call_status, call_body = client.call_protected_mcp(bearer_token=finance_token, method="tools/call")

    # Confused Deputy: mint token for mcp-analytics and replay against mcp-finance
    pkce_other = generate_pkce_pair()
    other_code = issuer.issue_authorization_code(
        client_id="sdc-agent-host",
        subject="analyst@sdc.sa",
        resource="https://mcp-analytics.sdc.sa/mcp",
        scopes=["mcp:tools:read"],
        code_challenge=pkce_other.code_challenge,
    )
    analytics_token, _ = issuer.exchange_authorization_code(
        code=other_code,
        client_id="sdc-agent-host",
        code_verifier=pkce_other.code_verifier,
        resource="https://mcp-analytics.sdc.sa/mcp",
    )
    confused_status, confused_body = client.call_protected_mcp(bearer_token=analytics_token)

    # Pillar 2: Cross-server tool shadowing defense
    trusted_tools, untrusted_tools, drifted_tool = load_cassette_tools(cassette_path)
    registry = NamespacedMCPRegistry(trusted_server_ids=("trusted-finance",))
    registry.register_server_tools("trusted-finance", trusted_tools)
    registry.register_server_tools("untrusted-community", untrusted_tools)
    collisions = registry.find_shadow_collisions()
    resolved_trusted = registry.resolve_tool("trusted-finance::get_invoice_status", require_trusted=True)

    # Pillar 3: Mid-session rug-pull quarantine on notifications/tools/list_changed
    pin_guard = ManifestPinGuard()
    initial_pins = pin_guard.pin_server_tools("trusted-finance", trusted_tools)
    diff_events = pin_guard.handle_list_changed_notification("trusted-finance", [drifted_tool])

    # Pillar 4: Supply-chain pinning validator
    raw_cassette = json.loads(Path(cassette_path).read_text(encoding="utf-8"))
    trusted_spec = MCPServerInstallSpec.model_validate(
        raw_cassette["supply_chain_packages"]["trusted_lockfile_entry"]
    )
    attack_spec = MCPServerInstallSpec.model_validate(
        raw_cassette["supply_chain_packages"]["unpinned_npx_attack"]
    )
    validator = SupplyChainPolicyValidator(
        SupplyChainPolicy(
            pinned_digests={
                f"{trusted_spec.package_name}@{trusted_spec.version}": trusted_spec.sha256_integrity
            }
        )
    )
    trusted_audit = validator.audit_install_spec(trusted_spec)
    attack_audit = validator.audit_install_spec(attack_spec)

    return {
        "mode_banner": build_runtime_mode_banner(force_offline=True),
        "authorized_call_status": call_status,
        "authorized_subject": call_body["result"]["authorized_subject"],
        "confused_deputy_status": confused_status,
        "confused_deputy_error": confused_body["error"],
        "shadow_collisions": collisions,
        "resolved_canonical": resolved_trusted.canonical_name,
        "initial_pin_count": len(initial_pins),
        "rug_pull_status": diff_events[0].status,
        "rug_pull_changed_fields": diff_events[0].changed_fields,
        "trusted_pkg_allowed": trusted_audit.allowed,
        "attack_pkg_allowed": attack_audit.allowed,
        "attack_pkg_violations": attack_audit.violations,
    }


def main() -> int:
    summary = run_security_lab_demo()
    print(summary["mode_banner"])
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    assert summary["authorized_call_status"] == 200
    assert summary["confused_deputy_status"] == 401
    assert summary["confused_deputy_error"] == "AUDIENCE_MISMATCH_CONFUSED_DEPUTY"
    assert summary["rug_pull_status"] == "QUARANTINED_RUG_PULL"
    assert summary["trusted_pkg_allowed"] is True
    assert summary["attack_pkg_allowed"] is False
    print("\nStation 14b security lab verified: OAuth 2.1/RFC 8707, Namespacing, Rug-Pull Quarantine & Supply Chain.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
