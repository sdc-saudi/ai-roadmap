#!/usr/bin/env python3
"""Station 10 Example: Cloud deployment manifest validator & Blue/Green vs Rolling rollout simulator."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DeploymentManifest:
    service_name: str
    image: str
    replicas: int
    cpu_limit: str
    memory_limit_mi: int
    readiness_path: str
    liveness_path: str
    strategy: str  # "blue_green" or "rolling"
    max_unavailable: int = 0


def validate_manifest(m: DeploymentManifest) -> list[str]:
    issues: list[str] = []
    if ":latest" in m.image or ":" not in m.image:
        issues.append(f"Image tag must be pinned: {m.image}")
    if m.replicas < 2:
        issues.append(f"High availability requires replicas >= 2, got {m.replicas}")
    if m.memory_limit_mi < 256 or not m.cpu_limit:
        issues.append("Resource limits (cpu_limit & memory_limit_mi >= 256) must be defined.")
    if not m.readiness_path or not m.liveness_path:
        issues.append("Both readiness_path and liveness_path probes must be configured.")
    if m.strategy == "rolling" and m.max_unavailable >= m.replicas:
        issues.append("max_unavailable must be < replicas to preserve availability during rolling updates.")
    return issues


@dataclass
class RolloutOutcome:
    strategy: str
    active_version: str
    dropped_requests: int
    rolled_back: bool
    events: list[str]


def simulate_blue_green(
    blue_ver: str,
    green_ver: str,
    green_ready: bool,
    incoming_requests: int = 1000,
) -> RolloutOutcome:
    events = [f"Blue ({blue_ver}) serving 100% traffic", f"Provisioned Green ({green_ver}) replicas"]
    if not green_ready:
        events.append(f"Green ({green_ver}) readiness probe FAILED -> abort cutover; drain Green")
        return RolloutOutcome("blue_green", blue_ver, dropped_requests=0, rolled_back=True, events=events)

    events.append(f"Green ({green_ver}) readiness probe PASSED -> switch 100% traffic to Green")
    events.append(f"Processed {incoming_requests} requests with 0 downtime")
    return RolloutOutcome("blue_green", green_ver, dropped_requests=0, rolled_back=False, events=events)


def simulate_rolling(
    old_ver: str,
    new_ver: str,
    replicas: int,
    new_replica_ready: bool,
) -> RolloutOutcome:
    events = [f"Rolling update {old_ver} -> {new_ver} (replicas={replicas}, maxUnavailable=0)"]
    if not new_replica_ready:
        events.append("Surge replica #1 failed readinessProbe -> halt rolling update; old replicas intact")
        return RolloutOutcome("rolling", old_ver, dropped_requests=0, rolled_back=True, events=events)

    for idx in range(1, replicas + 1):
        events.append(f"Step {idx}/{replicas}: surge {new_ver} healthy -> terminate 1 {old_ver} replica")
    return RolloutOutcome("rolling", new_ver, dropped_requests=0, rolled_back=False, events=events)


def main() -> int:
    good_manifest = DeploymentManifest(
        service_name="churn-api",
        image="ghcr.io/sdc/churn-api:v1.3.0",
        replicas=3,
        cpu_limit="1000m",
        memory_limit_mi=512,
        readiness_path="/ready",
        liveness_path="/health",
        strategy="blue_green",
        max_unavailable=0,
    )
    bad_manifest = DeploymentManifest(
        service_name="churn-api",
        image="ghcr.io/sdc/churn-api:latest",
        replicas=1,
        cpu_limit="",
        memory_limit_mi=128,
        readiness_path="",
        liveness_path="/health",
        strategy="rolling",
        max_unavailable=1,
    )

    good_issues = validate_manifest(good_manifest)
    bad_issues = validate_manifest(bad_manifest)
    print("Good manifest issues:", good_issues)
    print("Bad  manifest issues:", bad_issues)

    bg_ok = simulate_blue_green("v1.2.0", "v1.3.0", green_ready=True)
    bg_fail = simulate_blue_green("v1.2.0", "v1.4.0-broken", green_ready=False)
    rl_ok = simulate_rolling("v1.2.0", "v1.3.0", replicas=3, new_replica_ready=True)
    rl_fail = simulate_rolling("v1.2.0", "v1.4.0-broken", replicas=3, new_replica_ready=False)

    for res in (bg_ok, bg_fail, rl_ok, rl_fail):
        print(f"\n[{res.strategy}] active={res.active_version} | dropped={res.dropped_requests} | aborted={res.rolled_back}")
        for ev in res.events:
            print(" ", "-", ev)

    assert good_issues == []
    assert len(bad_issues) == 5
    assert bg_ok.active_version == "v1.3.0" and bg_ok.dropped_requests == 0
    assert bg_fail.active_version == "v1.2.0" and bg_fail.rolled_back is True and bg_fail.dropped_requests == 0
    assert rl_ok.active_version == "v1.3.0" and rl_ok.dropped_requests == 0
    assert rl_fail.active_version == "v1.2.0" and rl_fail.rolled_back is True and rl_fail.dropped_requests == 0
    print("\nAll cloud deployment manifest & zero-downtime rollout checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
