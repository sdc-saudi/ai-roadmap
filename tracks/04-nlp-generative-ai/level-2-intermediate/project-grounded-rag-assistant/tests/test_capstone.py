"""Proof-of-Build acceptance tests for Track 04 / Level 2 Capstone (nlp_seq_gen_pkg)."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import ValidationError

torch.set_num_threads(1)


def test_pyproject_has_pep735_and_required_deps(sdc_t04_p2_starter_dir: Path) -> None:
    """starter/pyproject.toml defines PEP 735 dependency-groups and Track 04 L2 libraries."""
    pyproject = sdc_t04_p2_starter_dir / "pyproject.toml"
    assert pyproject.is_file()
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    deps = " ".join(data["project"]["dependencies"])
    for lib in ("torch", "transformers", "tokenizers", "safetensors", "sacrebleu", "pydantic", "numpy"):
        assert lib in deps
    assert "dev" in data["dependency-groups"]


def test_ner_subword_minus100_alignment_crf_and_strict_span_f1(sdc_t04_p2_report: Any) -> None:
    """WordPiece word_ids() aligns subwords to -100, CRF enforces 0 illegal BIO transitions, and Span F1 is high."""
    ner = sdc_t04_p2_report.ner_crf
    chk = ner.alignment_check

    assert chk.word_ids[0] is None and chk.word_ids[-1] is None
    assert chk.aligned_label_ids[0] == -100 and chk.aligned_label_ids[-1] == -100
    assert chk.ignored_positions >= 2
    assert len(chk.subword_tokens) == len(chk.word_ids) == len(chk.aligned_label_ids)
    assert sum(1 for x in chk.aligned_label_ids if x != -100) == len(chk.words)

    assert ner.final_crf_loss < ner.initial_crf_loss * 0.45
    assert ner.crf_illegal_transitions == 0
    assert ner.strict_span_f1 >= 0.85
    assert ner.strict_span_precision >= 0.85
    assert ner.strict_span_recall >= 0.85
    assert len(ner.extracted_entities_by_doc["DOC-01"]) >= 2


def test_fsm_constrained_generation_kv_cache_and_strict_pydantic(
    sdc_t04_p2_pkg: Any,
    sdc_t04_p2_report: Any,
) -> None:
    """Qwen2 + FSMConstrainedLogitsProcessor achieves 100% Pydantic v2 validity with KV-Cache parity."""
    gen = sdc_t04_p2_report.constrained_gen

    assert gen.unconstrained_valid_rate == 0.0
    assert gen.fsm_constrained_valid_rate == 1.0
    assert gen.kv_cache_max_abs_diff < 1e-4

    parsed = sdc_t04_p2_pkg.GroundedEntityReport.model_validate(json.loads(gen.sample_json_output))
    assert parsed == gen.sample_parsed_report

    # extra='forbid' must reject hallucinated extra keys
    bad_payload = parsed.model_dump()
    bad_payload["hallucinated_key"] = "unexpected"
    with pytest.raises(ValidationError):
        sdc_t04_p2_pkg.GroundedEntityReport.model_validate(bad_payload)


def test_tokenizer_fair_bpb_and_arabic_chrf_pp(sdc_t04_p2_report: Any) -> None:
    """Tokenizer-fair BPB is positive and finite, and Arabic chrF++ substantially exceeds BLEU."""
    gen = sdc_t04_p2_report.constrained_gen

    assert 0.1 < gen.tokenizer_fair_bpb < 25.0
    assert gen.arabic_chrf_pp >= 75.0
    assert gen.arabic_chrf_pp > gen.arabic_bleu + 15.0


def test_safetensors_reload_parity_sha256_and_tamper_gate(
    sdc_t04_p2_report: Any,
    sdc_t04_p2_ckpt_dir: Path,
) -> None:
    """SafeTensors checkpoints reload bit-identically with verified SHA-256 and detect tampered bytes."""
    art = sdc_t04_p2_report.artifacts

    assert len(art.ner_ckpt_sha256) == 64
    assert len(art.qwen_ckpt_sha256) == 64
    assert art.ner_max_weight_diff == 0.0
    assert art.qwen_max_weight_diff == 0.0
    assert art.ner_max_emission_diff < 1e-6
    assert art.qwen_max_logit_diff < 1e-6
    assert art.tamper_detected is True
    assert (sdc_t04_p2_ckpt_dir / "ner_crf_model.safetensors").is_file()
    assert (sdc_t04_p2_ckpt_dir / "qwen2_constrained.safetensors").is_file()


def test_cli_outputs_valid_benchmark_report_json(
    sdc_t04_p2_pkg: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Running artifacts_and_cli.main(['--report-json', ...]) exports a valid L2NLPBenchmarkReport JSON."""
    out_json = tmp_path / "l2_capstone_report.json"
    monkeypatch.setattr(sys, "argv", ["artifacts_and_cli.py", "--report-json", str(out_json)])
    exit_code = sdc_t04_p2_pkg.artifacts_and_cli.main()
    assert exit_code == 0
    assert out_json.is_file()
    loaded = sdc_t04_p2_pkg.L2NLPBenchmarkReport.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert loaded.ner_crf.crf_illegal_transitions == 0
    assert loaded.constrained_gen.fsm_constrained_valid_rate == 1.0
    assert loaded.artifacts.tamper_detected is True
