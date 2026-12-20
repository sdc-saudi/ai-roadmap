"""Collision-free module loader and shared offline fixtures for Track 01 / Station 10."""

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
def retrieval_mod() -> Any:
    """Loaded examples/hybrid_rrf_reranker.py under collision-free key 'sdc_t01_s10_hybrid_rrf_reranker'."""
    return _load_unique_module(
        "sdc_t01_s10_hybrid_rrf_reranker",
        EXAMPLES_DIR / "hybrid_rrf_reranker.py",
    )


@pytest.fixture(scope="session")
def benchmark_data(retrieval_mod: Any) -> tuple[list[Any], list[Any], int]:
    """Bilingual corpus, graded queries, and vector dimension loaded from fixtures."""
    return retrieval_mod.load_benchmark_fixture(FIXTURES_DIR / "retrieval_benchmark.json")


@pytest.fixture()
def hybrid_retriever(retrieval_mod: Any, benchmark_data: tuple[list[Any], list[Any], int]) -> Any:
    """Fresh TwoStageHybridRetriever backed by BM25Okapi + QdrantClient(':memory:')."""
    docs, queries, dim = benchmark_data
    q_vec_map = {q.query: q.query_vector for q in queries if q.query_vector is not None}
    embedder = retrieval_mod.DeterministicMultilingualFixtureEmbedder(dim=dim, query_vectors=q_vec_map)
    return retrieval_mod.TwoStageHybridRetriever(docs, embedder)


@pytest.fixture()
def offline_reranker(retrieval_mod: Any) -> Any:
    """Offline CohereRerankV2Client backed by respx VCR cassette."""
    return retrieval_mod.CohereRerankV2Client(
        cassette_path=FIXTURES_DIR / "cohere_rerank_cassette.json",
        force_offline=True,
    )
