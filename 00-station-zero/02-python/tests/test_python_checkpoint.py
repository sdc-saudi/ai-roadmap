"""Proof-of-Build Checkpoint tests for Station Zero / Module 02 (Modern Python & Packaging)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest


def test_append_audit_tag_has_no_mutable_default_or_caller_mutation(pipeline_mod: Any) -> None:
    first = pipeline_mod.append_audit_tag()
    second = pipeline_mod.append_audit_tag()
    assert first == ["reviewed"]
    assert second == ["reviewed"]
    assert first is not second

    original = ["python"]
    updated = pipeline_mod.append_audit_tag(original, "Verified")
    assert original == ["python"]
    assert updated == ["python", "verified"]

    with pytest.raises(ValueError):
        pipeline_mod.append_audit_tag(original, "   ")


def test_ticket_record_is_immutable_and_rejects_bool_priority(pipeline_mod: Any) -> None:
    rec = pipeline_mod.TicketRecord(ticket_id="T-1", text="Typed Python model", category="python", priority=1)
    assert rec.word_count == 3

    with pytest.raises(FrozenInstanceError):
        rec.category = "git"

    with pytest.raises(ValueError, match="priority"):
        pipeline_mod.TicketRecord(ticket_id="T-2", text="Bool trap", category="python", priority=True)

    with pytest.raises(ValueError, match="priority"):
        pipeline_mod.TicketRecord(ticket_id="T-3", text="Range trap", category="python", priority=9)


def test_parse_raw_records_is_lazy_and_strict_mode_raises(pipeline_mod: Any) -> None:
    rows = [
        {"id": "101", "text": "  First   valid record ", "category": "Python", "tags": ["Core", "core"]},
        {"id": "102", "text": "   ", "category": "Python"},
        {"id": "103", "text": "Third valid Arabic سجل عربي", "category": "Data", "priority": 4},
    ]

    stream = pipeline_mod.parse_raw_records(rows, strict=False)
    assert isinstance(stream, Iterator)
    valid = list(stream)
    assert len(valid) == 2
    assert valid[0].tags == ("core",)
    assert valid[1].priority == 4

    with pytest.raises(pipeline_mod.PipelineValidationError) as exc_info:
        list(pipeline_mod.parse_raw_records(rows, strict=True))
    assert exc_info.value.row_index == 2
    assert exc_info.value.field_name == "text"


def test_quarantine_report_and_word_filtering(pipeline_mod: Any) -> None:
    rows = [
        {"id": "A1", "text": "Short text", "category": "python", "priority": 1},
        {"id": "A2", "text": "بناء حزمة بايثون قابلة للاختبار عبر pytest", "category": "python", "priority": 2},
        {"id": "A3", "text": "Unknown domain row", "category": "unknown_cat", "priority": 2},
        {"id": "A4", "text": "Bad tags type", "category": "git", "tags": "not-a-list"},
    ]

    report = pipeline_mod.ingest_records_with_quarantine(rows)
    assert len(report.valid) == 2
    assert len(report.rejected) == 2
    assert report.acceptance_rate == 0.5
    assert {r.field_name for r in report.rejected} == {"category", "tags"}

    filtered = pipeline_mod.filter_records_by_min_words(report.valid, min_words=4)
    assert [r.ticket_id for r in filtered] == ["A2"]
    assert pipeline_mod.filter_records_by_min_words([], min_words=3) == []

    with pytest.raises(ValueError, match="min_words"):
        pipeline_mod.filter_records_by_min_words(report.valid, min_words=-1)

    summary = pipeline_mod.summarize_by_category(report.valid)
    assert summary["python"]["count"] == 2.0
    assert summary["python"]["avg_priority"] == 1.5


def test_pyproject_manifest_validation_passes_and_rejects_broken_toml(
    pipeline_mod: Any, examples_dir: Path, tmp_path: Path
) -> None:
    summary = pipeline_mod.validate_pyproject_manifest(examples_dir / "sample_pyproject.toml")
    assert summary.name == "sdc-ticket-pipeline"
    assert summary.requires_python == ">=3.11"
    assert summary.has_build_backend is True
    assert summary.has_pytest_config is True

    incomplete = tmp_path / "pyproject.toml"
    incomplete.write_text('[project]\nname = "demo"\n', encoding="utf-8")
    with pytest.raises(pipeline_mod.PipelineValidationError, match="project.version"):
        pipeline_mod.validate_pyproject_manifest(incomplete)

    broken = tmp_path / "broken.toml"
    broken.write_text("[project\nname = 'oops'\n", encoding="utf-8")
    with pytest.raises(pipeline_mod.PipelineValidationError, match="TOML syntax"):
        pipeline_mod.validate_pyproject_manifest(broken)
