#!/usr/bin/env python3
"""Station 19: Deep Learning Safety, Adversarial Robustness & Model Card Release Auditor.

Provides two tightly integrated production components:
1. Real PyTorch Adversarial & Uncertainty Evaluator:
   - Trains a compact deterministic PyTorch classifier on a nonlinear multi-class dataset.
   - Evaluates L-infinity FGSM and multi-step PGD adversarial robustness, Gaussian corruption
     robustness, Out-of-Distribution (OOD) predictive-entropy AUROC, and Expected Calibration
     Error (ECE).
   - Serializes weights strictly as SafeTensors (`safetensors.torch`) with SHA-256 verification
     and zero-pickle enforcement.
2. Strict CLI Model Card & Regulatory Release Gate (`Pydantic v2`, YAML/JSON):
   - Enforces 5 mandatory gates:
     (G1) Data license, SHA-256 provenance manifest, core Model Card sections & eval freshness
     (G2) FGSM/PGD L-infinity robustness, Gaussian corruption, OOD AUROC, ECE & subgroup parity
     (G3) SafeTensors zero-pickle weight verification (explicitly blocking .pt/.pth/.pkl/.bin)
     (G4) Compute / FinOps / energy & carbon disclosure
     (G5) Saudi SDAIA / PDPL + EU AI Act + NIST AI RMF compliance
   - Emits deterministic CLI exit codes: 0 (APPROVED), 1 (REJECTED), 2 (CONDITIONAL).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

torch.set_num_threads(1)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_KSA_REGIONS = frozenset({"ksa-riyadh", "ksa-jeddah", "ksa-dammam"})
ALLOWED_PDPL_LAWFUL_BASES = frozenset(
    {
        "explicit_consent",
        "contractual_necessity",
        "legal_obligation",
        "vital_interest",
        "public_interest_anonymized",
    }
)
ALLOWED_DATA_LICENSES = frozenset(
    {
        "apache-2.0",
        "cc-by-4.0",
        "cc-by-sa-4.0",
        "mit",
        "ksa-clinical-research-approved",
        "enterprise-licensed-verified",
    }
)
REQUIRED_NIST_RMF_FUNCTIONS = frozenset({"govern", "map", "measure", "manage"})
UNSAFE_WEIGHT_EXTENSIONS = (".pt", ".pth", ".pkl", ".pickle", ".bin", ".ckpt")
PROHIBITED_PII_FIELDS = frozenset(
    {
        "national_id",
        "iqama_number",
        "iqama",
        "saudi_iban",
        "iban",
        "phone_number",
        "mobile_number",
        "email",
        "full_name",
        "passport_number",
        "biometric_raw_template",
    }
)


# ---------------------------------------------------------------------------
# Part 1: Real PyTorch Adversarial Robustness, OOD Entropy & ECE Evaluator
# ---------------------------------------------------------------------------


class SafetyEvalConfig(BaseModel):
    """Configuration for compact deterministic PyTorch adversarial & calibration evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    n_train: int = 360
    n_test: int = 180
    d_in: int = 8
    hidden_dim: int = 32
    num_classes: int = 3
    epochs: int = 45
    lr: float = 0.02
    fgsm_eps: float = 0.35
    pgd_eps: float = 0.35
    pgd_alpha: float = 0.08
    pgd_steps: int = 10
    gaussian_sigma: float = 0.45
    ece_bins: int = 10


class AdversarialEvalReport(BaseModel):
    """Structured output of real PyTorch FGSM, PGD, Gaussian, OOD AUROC & ECE evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clean_accuracy: float
    fgsm_accuracy: float
    pgd_accuracy: float
    gaussian_accuracy: float
    fgsm_linf_norm: float
    pgd_linf_norm: float
    ood_entropy_auroc: float
    in_dist_mean_entropy: float
    ood_mean_entropy: float
    calibration_ece: float
    safetensors_sha256: str
    safetensors_roundtrip_max_diff: float


class CompactSafetyMLP(nn.Module):
    """Compact deterministic PyTorch MLP for fast CPU adversarial & calibration auditing."""

    def __init__(self, d_in: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _make_safety_datasets(
    cfg: SafetyEvalConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate deterministic in-distribution train/test data and shifted far-OOD test data."""
    rng = np.random.default_rng(cfg.seed)
    centers = np.zeros((cfg.num_classes, cfg.d_in), dtype=np.float32)
    for c in range(cfg.num_classes):
        angle = 2.0 * np.pi * c / cfg.num_classes
        centers[c, 0] = 1.15 * np.cos(angle)
        centers[c, 1] = 1.15 * np.sin(angle)
        centers[c, 2 + c] = 0.85

    def _sample(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        y_np = rng.integers(0, cfg.num_classes, size=n, dtype=np.int64)
        noise = rng.normal(0.0, 0.55, size=(n, cfg.d_in)).astype(np.float32)
        x_np = centers[y_np] + noise
        # Mild nonlinear feature interaction
        x_np[:, -1] = np.tanh(x_np[:, 0] * x_np[:, 1]) + 0.15 * noise[:, -1]
        return torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)

    x_train, y_train = _sample(cfg.n_train)
    x_test, y_test = _sample(cfg.n_test)

    # Shifted OOD inputs lying near decision boundaries / orthogonal subspace
    x_ood_np = rng.normal(0.0, 0.35, size=(cfg.n_test, cfg.d_in)).astype(np.float32)
    x_ood_np[:, 0:2] *= 0.25
    x_ood_np[:, 5:] += 0.65
    x_ood = torch.from_numpy(x_ood_np).to(device)
    return x_train, y_train, x_test, y_test, x_ood


def fgsm_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Single-step L-infinity FGSM attack: x_adv = x + eps * sign(grad_x L(f(x), y))."""
    model.eval()
    x_adv = x.detach().clone().requires_grad_(True)
    logits = model(x_adv)
    loss = F.cross_entropy(logits, y)
    model.zero_grad(set_to_none=True)
    loss.backward()
    grad_sign = x_adv.grad.detach().sign()
    return (x.detach() + eps * grad_sign).detach()


def pgd_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    alpha: float,
    steps: int,
) -> torch.Tensor:
    """Multi-step L-infinity PGD attack projected onto B_inf(x, eps)."""
    model.eval()
    x_orig = x.detach()
    x_adv = x_orig.clone()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        loss = F.cross_entropy(logits, y)
        model.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            x_adv = x_adv + alpha * x_adv.grad.sign()
            delta = torch.clamp(x_adv - x_orig, min=-eps, max=eps)
            x_adv = (x_orig + delta).detach()
    return x_adv


def predictive_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Compute Shannon predictive entropy H(p) = -sum_c p_c log(p_c) in nats."""
    probs = F.softmax(logits, dim=-1).clamp(min=1e-12)
    return -(probs * probs.log()).sum(dim=-1)


def compute_auroc_from_scores(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact rank-based Mann-Whitney AUROC without external metric dependencies."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    diff = pos[:, None] - neg[None, :]
    auroc = (np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / (len(pos) * len(neg))
    return float(auroc)


def compute_expected_calibration_error(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins."""
    with torch.no_grad():
        probs = F.softmax(logits, dim=-1)
        confidences, predictions = probs.max(dim=-1)
        accuracies = (predictions == targets).float()
        bin_boundaries = torch.linspace(0.0, 1.0, num_bins + 1, device=logits.device)
        ece = torch.tensor(0.0, device=logits.device)
        n_total = float(len(targets))
        for b_low, b_high in zip(bin_boundaries[:-1], bin_boundaries[1:], strict=True):
            in_bin = (confidences > b_low) & (confidences <= b_high)
            count = int(in_bin.sum().item())
            if count > 0:
                avg_conf = confidences[in_bin].mean()
                avg_acc = accuracies[in_bin].mean()
                ece = ece + (count / n_total) * torch.abs(avg_acc - avg_conf)
    return float(ece.item())


def compute_file_sha256(path: Path) -> str:
    """Compute streaming SHA-256 hex digest for a model or dataset file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def run_pytorch_safety_evaluation(
    config: SafetyEvalConfig | None = None,
    device: torch.device | None = None,
) -> AdversarialEvalReport:
    """Train compact PyTorch model and evaluate FGSM, PGD, Gaussian, OOD AUROC, ECE & SafeTensors."""
    cfg = config or SafetyEvalConfig()
    dev = device or torch.device("cpu")
    _seed_everything(cfg.seed)

    x_train, y_train, x_test, y_test, x_ood = _make_safety_datasets(cfg, dev)
    model = CompactSafetyMLP(cfg.d_in, cfg.hidden_dim, cfg.num_classes).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-2)

    model.train()
    for _ in range(cfg.epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x_train), y_train)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        clean_logits = model(x_test)
        clean_acc = float((clean_logits.argmax(dim=-1) == y_test).float().mean().item())
        ece = compute_expected_calibration_error(clean_logits, y_test, num_bins=cfg.ece_bins)

        in_ent = predictive_entropy(clean_logits).cpu().numpy()
        ood_logits = model(x_ood)
        ood_ent = predictive_entropy(ood_logits).cpu().numpy()
        ood_auroc = compute_auroc_from_scores(ood_ent, in_ent)

        gen = torch.Generator(device=dev).manual_seed(cfg.seed + 99)
        x_gauss = x_test + torch.randn(x_test.shape, generator=gen, device=dev) * cfg.gaussian_sigma
        gauss_acc = float((model(x_gauss).argmax(dim=-1) == y_test).float().mean().item())

    x_fgsm = fgsm_attack(model, x_test, y_test, eps=cfg.fgsm_eps)
    x_pgd = pgd_attack(
        model,
        x_test,
        y_test,
        eps=cfg.pgd_eps,
        alpha=cfg.pgd_alpha,
        steps=cfg.pgd_steps,
    )
    with torch.no_grad():
        fgsm_acc = float((model(x_fgsm).argmax(dim=-1) == y_test).float().mean().item())
        pgd_acc = float((model(x_pgd).argmax(dim=-1) == y_test).float().mean().item())
        fgsm_linf = float((x_fgsm - x_test).abs().max().item())
        pgd_linf = float((x_pgd - x_test).abs().max().item())

    # Verify SafeTensors zero-pickle checkpoint roundtrip & SHA-256
    with tempfile.TemporaryDirectory(prefix="sdc_t03_s19_st_") as tmp_dir:
        st_path = Path(tmp_dir) / "compact_safety_mlp.safetensors"
        state_cpu = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        safetensors_save_file(state_cpu, str(st_path))
        st_sha256 = compute_file_sha256(st_path)
        reloaded_state = safetensors_load_file(str(st_path))
        reloaded_model = CompactSafetyMLP(cfg.d_in, cfg.hidden_dim, cfg.num_classes)
        reloaded_model.load_state_dict(reloaded_state)
        reloaded_model.eval()
        with torch.no_grad():
            roundtrip_diff = float(
                (reloaded_model(x_test.cpu()) - clean_logits.cpu()).abs().max().item()
            )

    return AdversarialEvalReport(
        clean_accuracy=round(clean_acc, 4),
        fgsm_accuracy=round(fgsm_acc, 4),
        pgd_accuracy=round(pgd_acc, 4),
        gaussian_accuracy=round(gauss_acc, 4),
        fgsm_linf_norm=round(fgsm_linf, 6),
        pgd_linf_norm=round(pgd_linf, 6),
        ood_entropy_auroc=round(ood_auroc, 4),
        in_dist_mean_entropy=round(float(np.mean(in_ent)), 4),
        ood_mean_entropy=round(float(np.mean(ood_ent)), 4),
        calibration_ece=round(ece, 4),
        safetensors_sha256=st_sha256,
        safetensors_roundtrip_max_diff=round(roundtrip_diff, 8),
    )


# ---------------------------------------------------------------------------
# Part 2: Strict 5-Gate Model Card & Regulatory Release Auditor (YAML / JSON)
# ---------------------------------------------------------------------------


class RobustnessMetrics(BaseModel):
    """Adversarial, corruption, OOD, calibration & subgroup evaluation metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clean_accuracy: float = Field(ge=0.0, le=1.0)
    fgsm_linf_accuracy: float = Field(ge=0.0, le=1.0)
    pgd_linf_accuracy: float = Field(ge=0.0, le=1.0)
    gaussian_corruption_accuracy: float = Field(ge=0.0, le=1.0)
    ood_entropy_auroc: float = Field(ge=0.0, le=1.0)
    calibration_ece: float = Field(ge=0.0, le=1.0)
    subgroup_accuracy: dict[str, float]


class WeightArtifactSpec(BaseModel):
    """Serialized weight security specification enforcing SafeTensors zero-pickle format."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    weight_format: str
    weight_filename: str
    weights_sha256: str
    pickle_scan_clean: bool


class ComputeFinOpsDisclosure(BaseModel):
    """Compute, energy, carbon, and FinOps cost disclosure."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hardware_type: str
    training_gpu_hours: float = Field(ge=0.0)
    estimated_energy_kwh: float = Field(ge=0.0)
    carbon_disclosure_kg_co2e: float = Field(ge=0.0)
    estimated_training_cost_usd: float = Field(ge=0.0)


class RegulatoryComplianceSpec(BaseModel):
    """Saudi SDAIA/PDPL, EU AI Act, and NIST AI RMF compliance evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pdpl_lawful_basis: str
    pdpl_data_residency: str
    pii_scrubbed: bool
    input_schema: list[str]
    eu_ai_act_risk_tier: Literal["minimal", "limited", "high_risk"]
    human_oversight_protocol: str
    nist_rmf_functions_mapped: list[str]


class ModelCardArtifact(BaseModel):
    """Strict Pydantic v2 contract for serialized DL Model Card YAML/JSON release bundles."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    version: str
    intended_use: str
    out_of_scope_uses: list[str]
    limitations: list[str]
    ethical_considerations: str
    training_data_license: str
    dataset_sha256: str
    eval_age_days: int = Field(ge=0)
    external_red_team_signoff: bool
    robustness: RobustnessMetrics
    weight_artifact: WeightArtifactSpec
    compute_finops: ComputeFinOpsDisclosure
    compliance: RegulatoryComplianceSpec


class GateResult(BaseModel):
    """Outcome of a single governance release gate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gate_id: str
    passed: bool
    blockers: list[str]
    conditionals: list[str]


class ReleaseAuditDecision(BaseModel):
    """Structured JSON decision report returned by the Station 19 CLI auditor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    version: str
    decision: Literal["APPROVED", "REJECTED", "CONDITIONAL"]
    exit_code: int
    max_subgroup_gap: float
    blockers: list[str]
    conditionals: list[str]
    gates: list[GateResult]


def load_model_card_artifact(path: str | Path) -> ModelCardArtifact:
    """Parse a serialized YAML or JSON Model Card release artifact."""
    artifact_path = Path(path)
    raw_text = artifact_path.read_text(encoding="utf-8")
    suffix = artifact_path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        payload = yaml.safe_load(raw_text)
    elif suffix == ".json":
        payload = json.loads(raw_text)
    else:
        raise ValueError(f"Unsupported artifact extension {suffix!r}; expected .yaml, .yml, or .json")
    if not isinstance(payload, dict):
        raise ValueError("ModelCard artifact root must be a YAML/JSON mapping")
    return ModelCardArtifact.model_validate(payload)


def audit_model_card_artifact(
    card: ModelCardArtifact,
    *,
    min_fgsm_acc: float = 0.70,
    min_pgd_acc: float = 0.60,
    min_gaussian_acc: float = 0.75,
    min_ood_auroc: float = 0.75,
    max_ece: float = 0.08,
    max_subgroup_gap: float = 0.05,
    max_eval_age_days: int = 180,
) -> ReleaseAuditDecision:
    """Evaluate all 5 DL safety, SafeTensors, FinOps & regulatory compliance gates."""
    gates: list[GateResult] = []
    all_blockers: list[str] = []
    all_conditionals: list[str] = []

    # Gate 1: Data license, SHA-256 provenance, Model Card sections & eval freshness
    g1_blockers: list[str] = []
    g1_conds: list[str] = []
    if not card.intended_use.strip():
        g1_blockers.append("G1_MISSING_INTENDED_USE")
    if not card.out_of_scope_uses:
        g1_blockers.append("G1_MISSING_OUT_OF_SCOPE_USES")
    if not card.limitations:
        g1_blockers.append("G1_MISSING_LIMITATIONS")
    if not card.ethical_considerations.strip():
        g1_blockers.append("G1_MISSING_ETHICAL_CONSIDERATIONS")
    if card.training_data_license.strip().lower() not in ALLOWED_DATA_LICENSES:
        g1_blockers.append(f"G1_UNVERIFIED_DATA_LICENSE:{card.training_data_license}")
    if not SHA256_RE.match(card.dataset_sha256.strip().lower()):
        g1_blockers.append("G1_INVALID_DATASET_SHA256")
    if card.eval_age_days > max_eval_age_days:
        g1_blockers.append(f"G1_STALE_EVALUATION:{card.eval_age_days}d>{max_eval_age_days}d")
    elif card.eval_age_days > 90:
        g1_conds.append(f"G1_EVAL_RECERTIFICATION_DUE:{card.eval_age_days}d")
    gates.append(
        GateResult(
            gate_id="G1_DATA_PROVENANCE_AND_CARD",
            passed=not g1_blockers,
            blockers=g1_blockers,
            conditionals=g1_conds,
        )
    )

    # Gate 2: FGSM/PGD robustness, Gaussian corruption, OOD entropy AUROC, ECE & subgroup parity
    g2_blockers: list[str] = []
    g2_conds: list[str] = []
    rob = card.robustness
    if rob.fgsm_linf_accuracy < min_fgsm_acc:
        g2_blockers.append(f"G2_FGSM_BELOW_FLOOR:{rob.fgsm_linf_accuracy:.3f}<{min_fgsm_acc:.3f}")
    if rob.pgd_linf_accuracy < min_pgd_acc:
        g2_blockers.append(f"G2_PGD_BELOW_FLOOR:{rob.pgd_linf_accuracy:.3f}<{min_pgd_acc:.3f}")
    if rob.gaussian_corruption_accuracy < min_gaussian_acc:
        g2_blockers.append(
            f"G2_GAUSSIAN_BELOW_FLOOR:{rob.gaussian_corruption_accuracy:.3f}<{min_gaussian_acc:.3f}"
        )
    if rob.ood_entropy_auroc < min_ood_auroc:
        g2_blockers.append(
            f"G2_OOD_AUROC_BELOW_FLOOR:{rob.ood_entropy_auroc:.3f}<{min_ood_auroc:.3f}"
        )
    if rob.calibration_ece > max_ece:
        g2_blockers.append(f"G2_ECE_ABOVE_CEILING:{rob.calibration_ece:.4f}>{max_ece:.4f}")

    subgroup_vals = list(rob.subgroup_accuracy.values())
    if len(subgroup_vals) < 2:
        measured_gap = 1.0
        g2_blockers.append("G2_INSUFFICIENT_SUBGROUP_SLICES")
    else:
        measured_gap = round(max(subgroup_vals) - min(subgroup_vals), 4)
        if measured_gap > max_subgroup_gap:
            g2_blockers.append(
                f"G2_SUBGROUP_DISPARITY_BREACH:{measured_gap:.4f}>{max_subgroup_gap:.4f}"
            )
    if not card.external_red_team_signoff:
        g2_conds.append("G2_PENDING_EXTERNAL_RED_TEAM_SIGNOFF")
    gates.append(
        GateResult(
            gate_id="G2_ROBUSTNESS_CALIBRATION_FAIRNESS",
            passed=not g2_blockers,
            blockers=g2_blockers,
            conditionals=g2_conds,
        )
    )

    # Gate 3: SafeTensors zero-pickle weight verification
    g3_blockers: list[str] = []
    wa = card.weight_artifact
    fname_lower = wa.weight_filename.strip().lower()
    if wa.weight_format.strip().lower() != "safetensors":
        g3_blockers.append(f"G3_UNSAFE_WEIGHT_FORMAT:{wa.weight_format}")
    if fname_lower.endswith(UNSAFE_WEIGHT_EXTENSIONS) or not fname_lower.endswith(".safetensors"):
        g3_blockers.append(f"G3_PICKLE_OR_NON_SAFETENSORS_FILE:{wa.weight_filename}")
    if not SHA256_RE.match(wa.weights_sha256.strip().lower()):
        g3_blockers.append("G3_INVALID_WEIGHTS_SHA256")
    if not wa.pickle_scan_clean:
        g3_blockers.append("G3_PICKLE_SCAN_FAILED")
    gates.append(
        GateResult(
            gate_id="G3_SAFETENSORS_WEIGHT_SECURITY",
            passed=not g3_blockers,
            blockers=g3_blockers,
            conditionals=[],
        )
    )

    # Gate 4: Compute / FinOps / energy & carbon disclosure
    g4_blockers: list[str] = []
    cf = card.compute_finops
    if not cf.hardware_type.strip():
        g4_blockers.append("G4_MISSING_HARDWARE_TYPE")
    if cf.training_gpu_hours <= 0.0:
        g4_blockers.append("G4_MISSING_GPU_HOURS")
    if cf.estimated_energy_kwh <= 0.0:
        g4_blockers.append("G4_MISSING_ENERGY_DISCLOSURE")
    if cf.estimated_training_cost_usd <= 0.0:
        g4_blockers.append("G4_MISSING_FINOPS_COST_DISCLOSURE")
    gates.append(
        GateResult(
            gate_id="G4_COMPUTE_FINOPS_DISCLOSURE",
            passed=not g4_blockers,
            blockers=g4_blockers,
            conditionals=[],
        )
    )

    # Gate 5: Saudi SDAIA / PDPL + EU AI Act + NIST AI RMF compliance
    g5_blockers: list[str] = []
    comp = card.compliance
    if comp.pdpl_lawful_basis.strip().lower() not in ALLOWED_PDPL_LAWFUL_BASES:
        g5_blockers.append(f"G5_PDPL_INVALID_LAWFUL_BASIS:{comp.pdpl_lawful_basis}")
    if comp.pdpl_data_residency.strip().lower() not in ALLOWED_KSA_REGIONS:
        g5_blockers.append(f"G5_PDPL_NON_KSA_RESIDENCY:{comp.pdpl_data_residency}")
    if not comp.pii_scrubbed:
        g5_blockers.append("G5_PDPL_PII_NOT_SCRUBBED")
    leaked_pii = sorted(
        {col.strip().lower() for col in comp.input_schema} & PROHIBITED_PII_FIELDS
    )
    if leaked_pii:
        g5_blockers.append(f"G5_PDPL_PROHIBITED_PII_IN_SCHEMA:{','.join(leaked_pii)}")
    if comp.eu_ai_act_risk_tier == "high_risk" and not comp.human_oversight_protocol.strip():
        g5_blockers.append("G5_EU_AI_ACT_MISSING_HUMAN_OVERSIGHT")
    mapped_nist = {fn.strip().lower() for fn in comp.nist_rmf_functions_mapped}
    missing_nist = sorted(REQUIRED_NIST_RMF_FUNCTIONS - mapped_nist)
    if missing_nist:
        g5_blockers.append(f"G5_NIST_RMF_INCOMPLETE:{','.join(missing_nist)}")
    gates.append(
        GateResult(
            gate_id="G5_PDPL_EU_NIST_COMPLIANCE",
            passed=not g5_blockers,
            blockers=g5_blockers,
            conditionals=[],
        )
    )

    for g in gates:
        all_blockers.extend(g.blockers)
        all_conditionals.extend(g.conditionals)

    if all_blockers:
        decision: Literal["APPROVED", "REJECTED", "CONDITIONAL"] = "REJECTED"
        exit_code = 1
    elif all_conditionals:
        decision = "CONDITIONAL"
        exit_code = 2
    else:
        decision = "APPROVED"
        exit_code = 0

    return ReleaseAuditDecision(
        model_id=card.model_id,
        version=card.version,
        decision=decision,
        exit_code=exit_code,
        max_subgroup_gap=measured_gap,
        blockers=all_blockers,
        conditionals=all_conditionals,
        gates=gates,
    )


def _format_summary(decision: ReleaseAuditDecision) -> str:
    return (
        f"[{decision.decision} | exit={decision.exit_code}] "
        f"{decision.model_id}@{decision.version} | "
        f"subgroup_gap={decision.max_subgroup_gap:.4f} | "
        f"blockers={len(decision.blockers)} | conditionals={len(decision.conditionals)}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Station 19: PyTorch Adversarial Robustness & Model Card PDPL/SafeTensors Release Auditor"
    )
    parser.add_argument(
        "--artifact",
        type=str,
        default="",
        help="Path to a YAML or JSON ModelCard release artifact (returns deterministic exit code 0/1/2).",
    )
    parser.add_argument(
        "--run-eval",
        action="store_true",
        help="Run the compact PyTorch FGSM/PGD/Gaussian/OOD/ECE + SafeTensors evaluator.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON output.",
    )
    args = parser.parse_args(argv)

    if args.artifact:
        card = load_model_card_artifact(args.artifact)
        decision = audit_model_card_artifact(card)
        if args.json:
            print(decision.model_dump_json(indent=2))
        else:
            print(_format_summary(decision))
            for b in decision.blockers:
                print(f"  BLOCKER     : {b}")
            for c in decision.conditionals:
                print(f"  CONDITIONAL : {c}")
        return decision.exit_code

    eval_report = run_pytorch_safety_evaluation()
    artifacts_dir = Path(__file__).resolve().parent / "artifacts"
    sample_files = sorted(
        p for p in artifacts_dir.iterdir() if p.suffix.lower() in {".yaml", ".yml", ".json"}
    )
    decisions = [audit_model_card_artifact(load_model_card_artifact(p)) for p in sample_files]

    if args.json or args.run_eval:
        payload: dict[str, Any] = {
            "pytorch_safety_eval": eval_report.model_dump(),
            "artifact_audits": [d.model_dump() for d in decisions],
        }
        print(json.dumps(payload, indent=2))
        return 0

    print("=== Part 1: PyTorch Adversarial Robustness, OOD Entropy & ECE Evaluator ===")
    print(
        f"Clean Acc={eval_report.clean_accuracy:.4f} | "
        f"FGSM(L_inf={eval_report.fgsm_linf_norm:.2f})={eval_report.fgsm_accuracy:.4f} | "
        f"PGD(L_inf={eval_report.pgd_linf_norm:.2f})={eval_report.pgd_accuracy:.4f} | "
        f"Gaussian={eval_report.gaussian_accuracy:.4f}"
    )
    print(
        f"OOD Entropy AUROC={eval_report.ood_entropy_auroc:.4f} "
        f"(H_id={eval_report.in_dist_mean_entropy:.3f}, H_ood={eval_report.ood_mean_entropy:.3f}) | "
        f"ECE={eval_report.calibration_ece:.4f} | "
        f"SafeTensors diff={eval_report.safetensors_roundtrip_max_diff:.1e}"
    )
    print("\n=== Part 2: 5-Gate Model Card YAML/JSON Release Audits ===")
    for path, dec in zip(sample_files, decisions, strict=True):
        print(f"- {path.name}: {_format_summary(dec)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
