#!/usr/bin/env python3
"""Module 04 Engineering Tool: Strict Reproducibility, ADR, and AI Model Card Validator.

Fixes the naive `glob('*.md')` scoring trap by requiring explicit canonical files and verified sections:
- README.md: Setup, Pinning/Lockfile, Reproduction Command (with code/CLI), Expected Output & Seed
- ADR / Design Note: Metadata, Context, >= 2 Options Considered, Decision, Reproducibility/Trade-offs
- AI Model Card / System Card: Intended Use, Out-of-Scope/Limitations, Data Provenance,
  Safety/PDPL & Bias Risks, Quantitative Metrics (with numeric values), and Versioning
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
FENCED_OR_CMD_RE = re.compile(
    r"```(?:bash|sh|shell|zsh|console|python|text)?\s*\n.+?```|`[^`\n]*(?:python3?|uv|pytest|bash|pip|make)[^`\n]*`",
    re.DOTALL | re.IGNORECASE,
)
NUMERIC_METRIC_RE = re.compile(r"(?:\b\d+(?:\.\d+)?\s*(?:%|ms|s\b)|0\.\d{2,}\b|\b\d{2,}\b)")
LIST_OPTION_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+\S+", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class DocumentValidationResult:
    """Structured validation outcome for a Markdown engineering artifact (README, ADR, or Model Card)."""

    doc_type: str
    ok: bool
    matched_sections: tuple[str, ...]
    missing_sections: tuple[str, ...]
    issues: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProjectAuditResult:
    """Strict 100-point reproducibility & engineering documentation audit result."""

    project_dir: str
    score: int
    max_score: int
    passed: bool
    has_dependency_pin: bool
    has_gitignore: bool
    readme_ok: bool
    adr_ok: bool
    model_card_ok: bool
    checks: tuple[str, ...]
    failures: tuple[str, ...]


def _extract_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Parse Markdown into (heading_lower, section_body) tuples."""
    matches = list(HEADING_RE.finditer(text))
    sections: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        title = match.group(2).strip().lower()
        body_start = match.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        sections.append((title, body))
    return sections


def _find_matching_section_body(
    sections: list[tuple[str, str]],
    keywords: tuple[str, ...],
    min_chars: int = 25,
) -> str | None:
    """Return the first non-trivial section body whose heading matches any keyword."""
    for heading, body in sections:
        if any(kw in heading for kw in keywords) and len(body) >= min_chars:
            return body
    return None


def validate_readme_reproducibility(readme_text: str) -> DocumentValidationResult:
    """Validate that a README.md includes all 4 mandatory reproducibility pillars."""
    issues: list[str] = []
    if len(readme_text.strip()) < 200:
        issues.append("README.md is empty or too short (< 200 chars)")
        return DocumentValidationResult(
            doc_type="readme",
            ok=False,
            matched_sections=(),
            missing_sections=("setup", "pinning", "reproduction_command", "expected_output_and_seed"),
            issues=tuple(issues),
        )

    sections = _extract_markdown_sections(readme_text)
    lower_full = readme_text.lower()

    section_specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("setup", ("setup", "install", "quickstart", "environment", "التثبيت", "الإعداد", "التشغيل السريع")),
        ("pinning", ("pinning", "lockfile", "dependencies", "requirements", "uv.lock", "pyproject", "تثبيت الإصدارات", "الاعتماديات")),
        ("reproduction_command", ("reproduc", "run", "usage", "command", "التشغيل", "إعادة الإنتاج", "إعادة التشغيل")),
        ("expected_output_and_seed", ("expected output", "result", "evaluation", "seed", "determinism", "النتائج", "المخرجات", "التهيئة العشوائية")),
    )

    matched: list[str] = []
    missing: list[str] = []

    for key, keywords in section_specs:
        body = _find_matching_section_body(sections, keywords, min_chars=20)
        if body is None:
            missing.append(key)
            issues.append(f"README.md missing dedicated non-empty section for '{key}'")
            continue

        if key == "pinning":
            pin_tokens = ("uv.lock", "pyproject.toml", "requirements.txt", "environment.yml", "==", ">=", "lock")
            if not any(tok in body.lower() or tok in lower_full for tok in pin_tokens):
                missing.append(key)
                issues.append("README.md pinning section does not reference a lockfile or pinned dependency manifest")
                continue

        if key == "reproduction_command" and not FENCED_OR_CMD_RE.search(body):
            missing.append(key)
            issues.append("README.md reproduction section must include an executable shell/CLI command block")
            continue

        if key == "expected_output_and_seed":
            seed_tokens = ("seed", "random_state", "deterministic", "حتمي", "42", "التهيئة العشوائية")
            if not any(tok in body.lower() for tok in seed_tokens):
                missing.append(key)
                issues.append("README.md expected-output section must document fixed seed / determinism settings")
                continue

        matched.append(key)

    return DocumentValidationResult(
        doc_type="readme",
        ok=len(issues) == 0,
        matched_sections=tuple(matched),
        missing_sections=tuple(missing),
        issues=tuple(issues),
    )


def validate_adr(text: str) -> DocumentValidationResult:
    """Validate an Architecture Decision Record / Design Note document."""
    issues: list[str] = []
    if len(text.strip()) < 150:
        return DocumentValidationResult(
            doc_type="adr",
            ok=False,
            matched_sections=(),
            missing_sections=("metadata", "context", "options_considered", "decision", "consequences_and_reproducibility"),
            issues=("ADR/Design Note is empty or too short (< 150 chars)",),
        )

    lower_full = text.lower()
    sections = _extract_markdown_sections(text)
    matched: list[str] = []
    missing: list[str] = []

    has_status = any(k in lower_full for k in ("status:", "**status:**", "الحالة:"))
    has_date = any(k in lower_full for k in ("date:", "**date:**", "التاريخ:"))
    if has_status and has_date:
        matched.append("metadata")
    else:
        missing.append("metadata")
        issues.append("ADR missing Status and Date metadata header")

    adr_specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("context", ("context", "problem", "السياق", "المشكلة")),
        ("options_considered", ("options", "alternatives", "الخيارات", "البدائل")),
        ("decision", ("decision", "القرار")),
        ("consequences_and_reproducibility", ("consequence", "trade-off", "tradeoff", "reproduc", "guardrail", "المقايضات", "قابلية إعادة الإنتاج")),
    )

    for key, keywords in adr_specs:
        body = _find_matching_section_body(sections, keywords, min_chars=25)
        if body is None:
            missing.append(key)
            issues.append(f"ADR missing non-empty '{key}' section")
            continue
        if key == "options_considered" and len(LIST_OPTION_RE.findall(body)) < 2:
            missing.append(key)
            issues.append("ADR 'Options Considered' section must compare at least 2 concrete alternatives")
            continue
        matched.append(key)

    return DocumentValidationResult(
        doc_type="adr",
        ok=len(issues) == 0,
        matched_sections=tuple(matched),
        missing_sections=tuple(missing),
        issues=tuple(issues),
    )


def validate_model_card(text: str) -> DocumentValidationResult:
    """Validate a late-2026 AI Model Card / System Card against 6 mandatory governance pillars."""
    required_keys = (
        "versioning",
        "intended_use",
        "out_of_scope_and_limitations",
        "data_provenance",
        "quantitative_metrics",
        "safety_pdpl_and_bias",
    )
    if len(text.strip()) < 250:
        return DocumentValidationResult(
            doc_type="model_card",
            ok=False,
            matched_sections=(),
            missing_sections=required_keys,
            issues=("Model Card is empty or too short (< 250 chars)",),
        )

    sections = _extract_markdown_sections(text)
    matched: list[str] = []
    missing: list[str] = []
    issues: list[str] = []

    card_specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("versioning", ("version", "identity", "metadata", "changelog", "الإصدار", "هوية النموذج")),
        ("intended_use", ("intended use", "use case", "الاستخدام المقصود")),
        ("out_of_scope_and_limitations", ("out-of-scope", "out of scope", "limitation", "القيود", "خارج النطاق")),
        ("data_provenance", ("data provenance", "training", "evaluation data", "dataset", "مصدر البيانات", "بيانات التدريب")),
        ("quantitative_metrics", ("quantitative", "metrics", "benchmark", "evaluation", "المقاييس الكمية", "نتائج التقييم")),
        ("safety_pdpl_and_bias", ("safety", "privacy", "pdpl", "bias", "risk", "الأمان", "الخصوصية", "التحيز", "المخاطر")),
    )

    for key, keywords in card_specs:
        body = _find_matching_section_body(sections, keywords, min_chars=30)
        if body is None:
            missing.append(key)
            issues.append(f"Model Card missing non-empty '{key}' section")
            continue

        if key == "quantitative_metrics" and not NUMERIC_METRIC_RE.search(body):
            missing.append(key)
            issues.append("Model Card 'Quantitative Metrics' section must report concrete numeric values")
            continue

        if key == "safety_pdpl_and_bias":
            gov_tokens = ("pdpl", "privacy", "pii", "bias", "disparity", "خصوصية", "تحيز")
            if not any(tok in body.lower() for tok in gov_tokens):
                missing.append(key)
                issues.append("Model Card safety section must address privacy/PDPL and bias/disparity risks")
                continue

        matched.append(key)

    return DocumentValidationResult(
        doc_type="model_card",
        ok=len(issues) == 0,
        matched_sections=tuple(matched),
        missing_sections=tuple(missing),
        issues=tuple(issues),
    )


def _find_explicit_file(project_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    """Return the first existing non-empty file among explicit canonical relative paths (no wildcards!)."""
    for rel in candidates:
        cand = project_dir / rel
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def audit_project(project_dir: Path) -> ProjectAuditResult:
    """Audit a project directory strictly out of 100 points without wildcard `*.md` cheating."""
    score = 0
    checks: list[str] = []
    failures: list[str] = []

    # 1. Explicit README.md with 4 mandatory reproducibility sections (40 pts = 10 per pillar)
    readme_path = project_dir / "README.md"
    readme_ok = False
    if readme_path.is_file():
        readme_res = validate_readme_reproducibility(readme_path.read_text(encoding="utf-8", errors="replace"))
        pts = 10 * len(readme_res.matched_sections)
        score += pts
        readme_ok = readme_res.ok
        checks.append(f"[+{pts:2d}/40] README.md reproducibility sections ({len(readme_res.matched_sections)}/4)")
        failures.extend(readme_res.issues)
    else:
        checks.append("[ +0/40] Missing explicit README.md")
        failures.append("Missing explicit README.md at project root")

    # 2. Explicit non-empty dependency manifest / lockfile (15 pts)
    dep_file = _find_explicit_file(
        project_dir,
        ("uv.lock", "pyproject.toml", "requirements.txt", "requirements/base.txt", "environment.yml"),
    )
    has_dep = dep_file is not None
    if has_dep:
        score += 15
        checks.append(f"[+15/15] Explicit dependency manifest found ({dep_file.relative_to(project_dir).as_posix()})")
    else:
        checks.append("[ +0/15] Missing non-empty dependency manifest (pyproject.toml / uv.lock / requirements.txt)")
        failures.append("Missing non-empty dependency manifest")

    # 3. Explicit non-empty .gitignore (10 pts)
    gi_file = _find_explicit_file(project_dir, (".gitignore",))
    has_gi = gi_file is not None
    if has_gi:
        score += 10
        checks.append("[+10/10] Non-empty .gitignore present")
    else:
        checks.append("[ +0/10] Missing non-empty .gitignore")
        failures.append("Missing non-empty .gitignore")

    # 4. Explicit ADR / Design Note validated structurally (15 pts — random notes.md gets 0!)
    adr_file = _find_explicit_file(
        project_dir,
        ("DESIGN_NOTE.md", "ADR.md", "docs/DESIGN_NOTE.md", "docs/ADR.md"),
    )
    adr_ok = False
    if adr_file is not None:
        adr_res = validate_adr(adr_file.read_text(encoding="utf-8", errors="replace"))
        if adr_res.ok:
            score += 15
            adr_ok = True
            checks.append(f"[+15/15] Validated ADR/Design Note ({adr_file.relative_to(project_dir).as_posix()})")
        else:
            checks.append(f"[ +0/15] ADR failed validation ({adr_file.relative_to(project_dir).as_posix()})")
            failures.extend(adr_res.issues)
    else:
        checks.append("[ +0/15] Missing explicit DESIGN_NOTE.md / ADR.md")
        failures.append("Missing explicit DESIGN_NOTE.md or ADR.md")

    # 5. Explicit AI Model Card / System Card validated structurally (20 pts)
    mc_file = _find_explicit_file(
        project_dir,
        ("MODEL_CARD.md", "SYSTEM_CARD.md", "docs/MODEL_CARD.md", "docs/SYSTEM_CARD.md"),
    )
    mc_ok = False
    if mc_file is not None:
        mc_res = validate_model_card(mc_file.read_text(encoding="utf-8", errors="replace"))
        if mc_res.ok:
            score += 20
            mc_ok = True
            checks.append(f"[+20/20] Validated AI Model/System Card ({mc_file.relative_to(project_dir).as_posix()})")
        else:
            checks.append(f"[ +0/20] Model Card failed validation ({mc_file.relative_to(project_dir).as_posix()})")
            failures.extend(mc_res.issues)
    else:
        checks.append("[ +0/20] Missing explicit MODEL_CARD.md / SYSTEM_CARD.md")
        failures.append("Missing explicit MODEL_CARD.md or SYSTEM_CARD.md")

    passed = score >= 80 and readme_ok
    return ProjectAuditResult(
        project_dir=str(project_dir),
        score=score,
        max_score=100,
        passed=passed,
        has_dependency_pin=has_dep,
        has_gitignore=has_gi,
        readme_ok=readme_ok,
        adr_ok=adr_ok,
        model_card_ok=mc_ok,
        checks=tuple(checks),
        failures=tuple(failures),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit a project directory for reproducibility, ADR, and AI Model Card readiness."
    )
    parser.add_argument(
        "target",
        nargs="?",
        type=Path,
        default=None,
        help="Optional project directory to audit (omit to self-verify bundled ADR and Model Card examples).",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    args = parser.parse_args(argv)

    if args.target is None:
        examples_dir = Path(__file__).resolve().parent
        adr_res = validate_adr((examples_dir / "sample_design_note.md").read_text(encoding="utf-8"))
        mc_res = validate_model_card((examples_dir / "sample_model_card.md").read_text(encoding="utf-8"))
        summary = {"sample_design_note": asdict(adr_res), "sample_model_card": asdict(mc_res)}
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            print("=== Module 04 Bundled Engineering Artifact Validation ===")
            print(f"  - sample_design_note.md : {'PASS' if adr_res.ok else 'FAIL'} ({len(adr_res.matched_sections)}/5 sections)")
            print(f"  - sample_model_card.md  : {'PASS' if mc_res.ok else 'FAIL'} ({len(mc_res.matched_sections)}/6 sections)")
        return 0 if (adr_res.ok and mc_res.ok) else 1

    target_dir = args.target.resolve()
    if not target_dir.is_dir():
        print(f"ERROR: Not a directory: {target_dir}", file=sys.stderr)
        return 1

    result = audit_project(target_dir)
    if args.json:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    else:
        print(f"=== Documentation & Reproducibility Audit: {target_dir.name} ===")
        for line in result.checks:
            print(" ", line)
        print(f"Total Score: {result.score}/{result.max_score} | Status: {'PASS' if result.passed else 'FAIL'}")
        if result.failures:
            print("Actionable Failures:")
            for fail in result.failures:
                print(f"  - {fail}")

    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
