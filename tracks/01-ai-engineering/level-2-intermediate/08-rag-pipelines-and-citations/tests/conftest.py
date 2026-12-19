"""Collision-free module loader and shared offline fixtures for Track 01 / Station 08."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"
FIXTURES_DIR = EXAMPLES_DIR / "fixtures"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load a station module under a globally unique sys.modules key (zero sys.path collisions)."""
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module {module_name!r} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def rag_mod() -> Any:
    """Loaded examples/rag_pipeline.py under collision-free name 'sdc_t01_s08_rag_pipeline'."""
    return _load_unique_module("sdc_t01_s08_rag_pipeline", EXAMPLES_DIR / "rag_pipeline.py")


@pytest.fixture(scope="session")
def providers_mod(rag_mod: Any) -> Any:
    """Loaded examples/providers.py bound to the exact same rag_pipeline module instance."""
    _ = rag_mod
    return _load_unique_module("sdc_t01_s08_providers", EXAMPLES_DIR / "providers.py")


@pytest.fixture()
def bilingual_corpus(rag_mod: Any) -> list[Any]:
    """Core 4-chunk bilingual Arabic/English policy corpus for focused unit verification."""
    KnowledgeChunk = rag_mod.KnowledgeChunk
    return [
        KnowledgeChunk(
            chunk_id="KB-01",
            doc_title="سياسة الاعتماديات",
            section="بيئات بايثون",
            text="يجب تثبيت الحزم عبر ملف uv.lock داخل بيئة افتراضية معزولة لكل خدمة.",
        ),
        KnowledgeChunk(
            chunk_id="KB-02",
            doc_title="سياسة أمن مفاتيح API",
            section="تدوير المفاتيح",
            text="يجب تدوير مفاتيح API كل 30 يوماً وتُلغى المفاتيح غير المستخدمة تلقائياً بعد 14 يوماً.",
        ),
        KnowledgeChunk(
            chunk_id="KB-03",
            doc_title="دليل الاشتراكات والفوترة",
            section="إيقاف الاشتراك",
            text="يمكن للعميل إيقاف الاشتراك مؤقتاً لمدة تصل إلى 60 يوماً دون فقدان بياناته.",
        ),
        KnowledgeChunk(
            chunk_id="KB-04",
            doc_title="سياسة النسخ الاحتياطي",
            section="قواعد البيانات",
            text="تُنفّذ عمليات النسخ الاحتياطي المشفر لقاعدة PostgreSQL كل 6 ساعات مع اختبار استعادة أسبوعي.",
        ),
    ]


@pytest.fixture()
def full_kb_corpus(rag_mod: Any) -> list[Any]:
    """Full 8-chunk bilingual corpus loaded from examples/fixtures/kb_corpus.json."""
    return rag_mod.load_corpus_json(FIXTURES_DIR / "kb_corpus.json")


@pytest.fixture()
def cassette_provider(providers_mod: Any) -> Any:
    """Explicit offline RecordedCassetteTestProvider fixture."""
    return providers_mod.RecordedCassetteTestProvider(FIXTURES_DIR / "recorded_llm_cassette.json")


@pytest.fixture()
def test_embedder(providers_mod: Any) -> Any:
    """Explicit offline DeterministicBilingualTestEmbedder fixture (cos(corpus, OOD) == 0.0)."""
    return providers_mod.DeterministicBilingualTestEmbedder()
