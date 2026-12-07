#!/usr/bin/env python3
"""Module 02 Example: Clean, typed Python data pipeline using dataclasses and generators."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TicketRecord:
    """Typed representation of a cleaned learner/support text record."""

    ticket_id: str
    text: str
    category: str
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def normalize_tag_list(tags: Iterable[str] | None = None) -> tuple[str, ...]:
    """Safely normalize optional tags without mutable default argument bugs."""
    if tags is None:
        return ()
    cleaned = [t.strip().lower() for t in tags if t and t.strip()]
    return tuple(dict.fromkeys(cleaned))


def parse_raw_records(raw_rows: Iterable[dict[str, object]]) -> Iterator[TicketRecord]:
    """Yield valid TicketRecord objects lazily from raw dictionaries."""
    for idx, row in enumerate(raw_rows, start=1):
        raw_text = str(row.get("text", "")).strip()
        if not raw_text:
            continue
        ticket_id = str(row.get("id") or f"T-{idx:03d}")
        category = str(row.get("category") or "general").strip().lower()
        raw_tags = row.get("tags")
        tags = normalize_tag_list(raw_tags if isinstance(raw_tags, list) else None)
        yield TicketRecord(
            ticket_id=ticket_id,
            text=" ".join(raw_text.split()),
            category=category,
            tags=tags,
        )


def summarize_by_category(records: Iterable[TicketRecord]) -> dict[str, dict[str, float]]:
    """Aggregate record count and average word count per category."""
    totals: dict[str, list[int]] = {}
    for rec in records:
        totals.setdefault(rec.category, []).append(rec.word_count)

    return {
        cat: {
            "count": float(len(counts)),
            "avg_words": round(sum(counts) / len(counts), 2),
        }
        for cat, counts in sorted(totals.items())
    }


def main() -> int:
    sample_rows: list[dict[str, object]] = [
        {"id": "101", "text": "  How to activate   Python venv? ", "category": "Setup", "tags": ["venv", "CLI", "venv"]},
        {"id": "102", "text": "   ", "category": "Setup"},
        {"id": "103", "text": "شرح الفرق بين List و Generator في بايثون", "category": "Python", "tags": ["arabic", "core"]},
        {"id": "104", "text": "Git merge conflict help needed", "category": "Git", "tags": []},
    ]

    cleaned = list(parse_raw_records(sample_rows))
    summary = summarize_by_category(cleaned)

    print(f"Valid records parsed: {len(cleaned)}")
    for rec in cleaned:
        print(f"  - {rec.ticket_id} [{rec.category}] ({rec.word_count} words) tags={rec.tags}")
    print("Category Summary:", summary)

    assert len(cleaned) == 3, "Empty record must be skipped"
    assert cleaned[0].tags == ("venv", "cli")
    assert summary["setup"]["count"] == 1.0
    print("All typed pipeline assertions passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
