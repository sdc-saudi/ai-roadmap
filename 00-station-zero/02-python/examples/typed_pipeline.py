#!/usr/bin/env python3
"""Module 02 Engineering Example: Typed, pytest-friendly Python package pipeline & pyproject.toml validator.

Demonstrates:
- Immutable, validated `@dataclass(frozen=True, slots=True)` domain models
- Explicit domain errors (`PipelineValidationError`) and dead-letter quarantine (zero silent swallows)
- Memory-constant lazy `Iterator` / `yield` pipelines
- Safe optional defaults (zero mutable default argument bugs, zero caller-list mutation)
- Modern `pyproject.toml` package manifest inspection via stdlib `tomllib`
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

VALID_CATEGORIES: frozenset[str] = frozenset({"setup", "python", "git", "data", "security", "general"})


class PipelineValidationError(ValueError):
    """Raised when an input record or package manifest violates explicit domain invariants."""

    def __init__(self, row_index: int, field_name: str, reason: str) -> None:
        self.row_index = row_index
        self.field_name = field_name
        self.reason = reason
        super().__init__(f"Row {row_index} ({field_name}): {reason}")


@dataclass(frozen=True, slots=True)
class TicketRecord:
    """Immutable, validated representation of a cleaned bilingual support/learner ticket."""

    ticket_id: str
    text: str
    category: str
    priority: int = 2
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.ticket_id.strip():
            raise ValueError("ticket_id must be a non-empty string")
        if not self.text.strip():
            raise ValueError("text must be a non-empty string")
        if isinstance(self.priority, bool) or not isinstance(self.priority, int) or not (1 <= self.priority <= 5):
            raise ValueError(f"priority must be an integer between 1 and 5 (got {self.priority!r})")

    @property
    def word_count(self) -> int:
        return len(self.text.split())


@dataclass(frozen=True, slots=True)
class RejectedRow:
    """Explicit quarantine entry for an invalid input record."""

    row_index: int
    field_name: str
    reason: str


@dataclass(frozen=True, slots=True)
class IngestionReport:
    """Structured pipeline output separating validated records from quarantined failures."""

    valid: tuple[TicketRecord, ...]
    rejected: tuple[RejectedRow, ...]

    @property
    def acceptance_rate(self) -> float:
        total = len(self.valid) + len(self.rejected)
        return round(len(self.valid) / total, 4) if total else 1.0


@dataclass(frozen=True, slots=True)
class PackageManifestSummary:
    """Validated metadata parsed from a PEP 621 `pyproject.toml` manifest."""

    name: str
    version: str
    requires_python: str
    dependencies: tuple[str, ...]
    has_pytest_config: bool
    has_build_backend: bool


def normalize_tag_list(tags: Iterable[str] | None = None) -> tuple[str, ...]:
    """Safely normalize optional tags without mutable defaults or duplicate entries."""
    if tags is None:
        return ()
    cleaned = [str(tag).strip().lower() for tag in tags if isinstance(tag, str) and tag.strip()]
    return tuple(dict.fromkeys(cleaned))


def append_audit_tag(record_tags: Iterable[str] | None = None, new_tag: str = "reviewed") -> list[str]:
    """Return a NEW list with `new_tag` appended, never mutating the caller's list or default state."""
    tag_clean = new_tag.strip().lower()
    if not tag_clean:
        raise ValueError("new_tag must be a non-empty string")
    result = [str(t).strip().lower() for t in record_tags] if record_tags is not None else []
    if tag_clean not in result:
        result.append(tag_clean)
    return result


def _validate_and_build_record(row_index: int, row: Mapping[str, object]) -> TicketRecord:
    """Parse one raw dictionary into a validated TicketRecord or raise PipelineValidationError."""
    raw_text = row.get("text")
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise PipelineValidationError(row_index, "text", "text must be a non-empty string")

    raw_id = row.get("id")
    ticket_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else f"T-{row_index:03d}"

    raw_cat = row.get("category")
    category = str(raw_cat).strip().lower() if raw_cat is not None and str(raw_cat).strip() else "general"
    if category not in VALID_CATEGORIES:
        raise PipelineValidationError(
            row_index, "category", f"unsupported category {category!r}; allowed={sorted(VALID_CATEGORIES)}"
        )

    raw_priority = row.get("priority", 2)
    if isinstance(raw_priority, bool) or not isinstance(raw_priority, int) or not (1 <= raw_priority <= 5):
        raise PipelineValidationError(row_index, "priority", f"priority must be int in 1..5 (got {raw_priority!r})")

    raw_tags = row.get("tags")
    if raw_tags is not None and not isinstance(raw_tags, (list, tuple, set)):
        raise PipelineValidationError(row_index, "tags", "tags must be a sequence of strings or None")
    tags = normalize_tag_list(raw_tags)

    return TicketRecord(
        ticket_id=ticket_id,
        text=" ".join(raw_text.split()),
        category=category,
        priority=raw_priority,
        tags=tags,
    )


def parse_raw_records(
    raw_rows: Iterable[Mapping[str, object]],
    *,
    strict: bool = False,
) -> Iterator[TicketRecord]:
    """Lazily yield validated TicketRecord objects from raw dicts.

    When `strict=True`, invalid rows immediately raise `PipelineValidationError`.
    When `strict=False`, invalid rows are skipped cleanly (use `ingest_records_with_quarantine` to inspect them).
    """
    for idx, row in enumerate(raw_rows, start=1):
        try:
            yield _validate_and_build_record(idx, row)
        except PipelineValidationError:
            if strict:
                raise


def ingest_records_with_quarantine(raw_rows: Iterable[Mapping[str, object]]) -> IngestionReport:
    """Process a stream of raw dictionaries, separating valid records from explicit error entries."""
    valid: list[TicketRecord] = []
    rejected: list[RejectedRow] = []
    for idx, row in enumerate(raw_rows, start=1):
        try:
            valid.append(_validate_and_build_record(idx, row))
        except PipelineValidationError as exc:
            rejected.append(RejectedRow(row_index=exc.row_index, field_name=exc.field_name, reason=exc.reason))
    return IngestionReport(valid=tuple(valid), rejected=tuple(rejected))


def filter_records_by_min_words(records: Iterable[TicketRecord], min_words: int = 3) -> list[TicketRecord]:
    """Return records whose word count is >= min_words (rejecting negative thresholds)."""
    if isinstance(min_words, bool) or not isinstance(min_words, int) or min_words < 0:
        raise ValueError(f"min_words must be a non-negative integer (got {min_words!r})")
    return [rec for rec in records if rec.word_count >= min_words]


def summarize_by_category(records: Iterable[TicketRecord]) -> dict[str, dict[str, float]]:
    """Aggregate count, average word count, and max priority per category."""
    grouped: dict[str, list[TicketRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.category, []).append(rec)

    return {
        cat: {
            "count": float(len(items)),
            "avg_words": round(sum(r.word_count for r in items) / len(items), 2),
            "avg_priority": round(sum(r.priority for r in items) / len(items), 2),
        }
        for cat, items in sorted(grouped.items())
    }


def validate_pyproject_manifest(pyproject_path: Path) -> PackageManifestSummary:
    """Parse and validate a modern PEP 621 `pyproject.toml` file using stdlib `tomllib`."""
    if not pyproject_path.is_file():
        raise FileNotFoundError(f"pyproject.toml not found: {pyproject_path}")

    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise PipelineValidationError(0, "pyproject.toml", f"invalid TOML syntax: {exc}") from exc

    project = data.get("project")
    if not isinstance(project, dict):
        raise PipelineValidationError(0, "project", "missing required [project] table")

    name = project.get("name")
    version = project.get("version")
    requires_python = project.get("requires-python")
    if not isinstance(name, str) or not name.strip():
        raise PipelineValidationError(0, "project.name", "missing non-empty [project].name")
    if not isinstance(version, str) or not version.strip():
        raise PipelineValidationError(0, "project.version", "missing non-empty [project].version")
    if not isinstance(requires_python, str) or not requires_python.strip():
        raise PipelineValidationError(0, "project.requires-python", "missing [project].requires-python constraint")

    raw_deps = project.get("dependencies", [])
    if not isinstance(raw_deps, list) or not all(isinstance(d, str) for d in raw_deps):
        raise PipelineValidationError(0, "project.dependencies", "dependencies must be a list of strings")

    tool = data.get("tool", {})
    has_pytest = isinstance(tool, dict) and isinstance(tool.get("pytest"), dict)
    build_sys = data.get("build-system", {})
    has_backend = isinstance(build_sys, dict) and isinstance(build_sys.get("build-backend"), str)

    return PackageManifestSummary(
        name=name.strip(),
        version=version.strip(),
        requires_python=requires_python.strip(),
        dependencies=tuple(raw_deps),
        has_pytest_config=has_pytest,
        has_build_backend=has_backend,
    )


def main() -> int:
    sample_rows: list[dict[str, object]] = [
        {
            "id": "101",
            "text": "  How to configure   pyproject.toml with uv? ",
            "category": "Setup",
            "priority": 1,
            "tags": ["uv", "Packaging", "uv"],
        },
        {"id": "102", "text": "   ", "category": "Setup", "priority": 2},
        {
            "id": "103",
            "text": "شرح الفرق بين List و Generator في بايثون الحديثة",
            "category": "Python",
            "priority": 2,
            "tags": ["arabic", "typing"],
        },
        {
            "id": "104",
            "text": "Git merge conflict resolution strategy",
            "category": "Git",
            "priority": 3,
            "tags": [],
        },
        {
            "id": "105",
            "text": "Invalid boolean priority trap",
            "category": "Python",
            "priority": True,
        },
    ]

    report = ingest_records_with_quarantine(sample_rows)
    summary = summarize_by_category(report.valid)
    manifest = validate_pyproject_manifest(Path(__file__).with_name("sample_pyproject.toml"))

    print(f"Valid records parsed : {len(report.valid)} (acceptance_rate={report.acceptance_rate:.0%})")
    for rec in report.valid:
        print(f"  - {rec.ticket_id} [{rec.category}] p={rec.priority} ({rec.word_count} words) tags={rec.tags}")

    print(f"Quarantined rows     : {len(report.rejected)}")
    for rej in report.rejected:
        print(f"  - row {rej.row_index} ({rej.field_name}): {rej.reason}")

    print("Category Summary     :", summary)
    print(f"Package Manifest     : {manifest.name}=={manifest.version} (python {manifest.requires_python})")

    assert len(report.valid) == 3
    assert len(report.rejected) == 2
    assert report.valid[0].tags == ("uv", "packaging")
    assert manifest.has_build_backend and manifest.has_pytest_config
    print("All Module 02 typed pipeline assertions passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
