#!/usr/bin/env python3
"""Station 09 Example: Model Registry lifecycle state machine with approvals, aliases & auto-rollback."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

VALID_TRANSITIONS = {
    "None": {"Staging"},
    "Staging": {"Production", "Archived"},
    "Production": {"Archived"},
    "Archived": {"Production", "Staging"},
}


@dataclass(frozen=True)
class ApprovalMetadata:
    approved_by: str
    ticket_id: str
    eval_f1: float
    ci_passed: bool


@dataclass
class RegisteredModelVersion:
    name: str
    version: int
    artifact_sha256: str
    stage: str = "None"
    approval: ApprovalMetadata | None = None


@dataclass
class ModelRegistry:
    versions: dict[tuple[str, int], RegisteredModelVersion] = field(default_factory=dict)
    aliases: dict[str, dict[str, int]] = field(default_factory=dict)
    audit_log: list[str] = field(default_factory=list)

    def register(self, name: str, artifact_sha256: str) -> RegisteredModelVersion:
        existing = [v.version for (m_name, _), v in self.versions.items() if m_name == name]
        next_ver = (max(existing) + 1) if existing else 1
        rec = RegisteredModelVersion(name=name, version=next_ver, artifact_sha256=artifact_sha256)
        self.versions[(name, next_ver)] = rec
        self.audit_log.append(f"REGISTER {name} v{next_ver} (stage=None)")
        return rec

    def _active_production(self, name: str) -> RegisteredModelVersion | None:
        for (m_name, _), rec in self.versions.items():
            if m_name == name and rec.stage == "Production":
                return rec
        return None

    def transition(
        self,
        name: str,
        version: int,
        target_stage: str,
        approval: ApprovalMetadata | None = None,
    ) -> None:
        rec = self.versions[(name, version)]
        allowed = VALID_TRANSITIONS.get(rec.stage, set())
        if target_stage not in allowed:
            raise ValueError(f"Illegal stage transition for {name} v{version}: {rec.stage} -> {target_stage}")

        if target_stage == "Production":
            if approval is None or not approval.ci_passed or not approval.approved_by.strip():
                raise PermissionError("Production promotion requires valid CI-passed ApprovalMetadata.")
            prev = self._active_production(name)
            if prev is not None and prev.version != version:
                prev.stage = "Archived"
                self.audit_log.append(f"ARCHIVE {name} v{prev.version} (superseded by v{version})")
            rec.approval = approval
            self.aliases.setdefault(name, {})["@champion"] = version

        if target_stage == "Staging":
            self.aliases.setdefault(name, {})["@challenger"] = version

        old_stage = rec.stage
        rec.stage = target_stage
        self.audit_log.append(f"TRANSITION {name} v{version}: {old_stage} -> {target_stage}")

    def resolve_alias(self, name: str, alias: str) -> RegisteredModelVersion:
        ver = self.aliases[name][alias]
        return self.versions[(name, ver)]

    def monitor_and_rollback(self, name: str, observed_error_rate: float, max_error_rate: float = 0.03) -> bool:
        if observed_error_rate <= max_error_rate:
            return False
        current = self._active_production(name)
        if current is None:
            return False
        archived = sorted(
            (v for (m_name, _), v in self.versions.items() if m_name == name and v.stage == "Archived"),
            key=lambda v: v.version,
            reverse=True,
        )
        if not archived:
            raise RuntimeError(f"No archived version available for rollback of {name}")
        target = archived[0]
        rollback_approval = ApprovalMetadata(
            approved_by="auto-rollback-watchdog",
            ticket_id="INC-AUTO-RB",
            eval_f1=target.approval.eval_f1 if target.approval else 0.0,
            ci_passed=True,
        )
        self.transition(name, target.version, "Production", approval=rollback_approval)
        self.audit_log.append(
            f"AUTO_ROLLBACK {name}: v{current.version} -> v{target.version} (err={observed_error_rate:.3f})"
        )
        return True


def main() -> int:
    reg = ModelRegistry()
    m_name = "churn-classifier"
    v1 = reg.register(m_name, "1" * 64)
    v2 = reg.register(m_name, "2" * 64)

    # Illegal direct jump None -> Production must fail
    try:
        reg.transition(m_name, v1.version, "Production", ApprovalMetadata("ops", "CHG-1", 0.87, True))
        raise AssertionError("Direct jump None -> Production should fail")
    except ValueError as exc:
        print("Blocked illegal transition:", exc)

    # Proper lifecycle promotion v1 -> Staging -> Production
    reg.transition(m_name, v1.version, "Staging")
    reg.transition(m_name, v1.version, "Production", ApprovalMetadata("lead-mlops", "CHG-101", 0.875, True))

    # Promote v2 -> Staging -> Production (v1 automatically archived)
    reg.transition(m_name, v2.version, "Staging")
    reg.transition(m_name, v2.version, "Production", ApprovalMetadata("lead-mlops", "CHG-102", 0.892, True))
    assert reg.resolve_alias(m_name, "@champion").version == 2
    assert reg.versions[(m_name, 1)].stage == "Archived"

    # Error rate spike triggers automatic rollback to v1
    rolled_back = reg.monitor_and_rollback(m_name, observed_error_rate=0.065, max_error_rate=0.03)
    champ_after = reg.resolve_alias(m_name, "@champion")

    print("\nAudit Trail:")
    for entry in reg.audit_log:
        print(" ", entry)
    print("\nFinal @champion:", json.dumps({"version": champ_after.version, "stage": champ_after.stage}))

    assert rolled_back is True
    assert champ_after.version == 1 and champ_after.stage == "Production"
    assert reg.versions[(m_name, 2)].stage == "Archived"
    print("\nAll Model Registry FSM & automated rollback checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
