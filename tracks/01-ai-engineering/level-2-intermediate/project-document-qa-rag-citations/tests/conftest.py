"""Collision-free package loader and fixtures for Track 01 / Level 2 Capstone (Document Q&A RAG Service)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = PROJECT_DIR / "starter"
PKG_DIR = STARTER_DIR / "rag_qa_pkg"
FIXTURES_DIR = STARTER_DIR / "fixtures"
PKG_UNIQUE_NAME = "sdc_t01_p2_rag_qa_pkg"


def _load_unique_package() -> Any:
    """Load starter/rag_qa_pkg under unique sys.modules key 'sdc_t01_p2_rag_qa_pkg' without mutating sys.path."""
    if PKG_UNIQUE_NAME in sys.modules:
        return sys.modules[PKG_UNIQUE_NAME]

    init_file = PKG_DIR / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        PKG_UNIQUE_NAME,
        init_file,
        submodule_search_locations=[str(PKG_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load L2 capstone package from {init_file}")

    pkg = importlib.util.module_from_spec(spec)
    pkg.__path__ = [str(PKG_DIR)]
    sys.modules[PKG_UNIQUE_NAME] = pkg
    spec.loader.exec_module(pkg)
    return pkg


@pytest.fixture(scope="session")
def sdc_t01_p2_pkg() -> Any:
    """Loaded starter/rag_qa_pkg under collision-free namespace 'sdc_t01_p2_rag_qa_pkg'."""
    return _load_unique_package()


@pytest.fixture(scope="session")
def sdc_t01_p2_corpus_path() -> Path:
    return FIXTURES_DIR / "policy_corpus.json"


@pytest.fixture(scope="session")
def sdc_t01_p2_golden_path() -> Path:
    return FIXTURES_DIR / "golden_qa_eval.jsonl"


@pytest.fixture(scope="session")
def sdc_t01_p2_cassette_path() -> Path:
    return FIXTURES_DIR / "recorded_qa_cassette.json"
