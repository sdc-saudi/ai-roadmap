"""Proof-of-Build checkpoint tests for Track 08 / Station 07 (Data & Model Versioning)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

PINNED_SHA_1 = "1" * 40
PINNED_SHA_2 = "2" * 40


def test_two_level_hex_fanout_blob_cache_layout(sdc_t08_s07_store: Any) -> None:
    payload = b"id,debt_ratio,label\n1,0.42,0\n"
    md5_hex, sha256_hex, blob_path, dedup = sdc_t08_s07_store.put_blob(payload)
    assert dedup is False
    assert blob_path.is_file()
    assert blob_path.parent.name == md5_hex[:2]
    assert blob_path.name == md5_hex[2:]
    assert blob_path.parent.parent.name == "md5"
    assert len(sha256_hex) == 64


def test_content_addressed_deduplication_on_disk(sdc_t08_s07_store: Any) -> None:
    payload = b"shared-eval-dataset-shard-v1\n"
    md5_a, _, path_a, dedup_a = sdc_t08_s07_store.put_blob(payload)
    md5_b, _, path_b, dedup_b = sdc_t08_s07_store.put_blob(payload)
    assert dedup_a is False
    assert dedup_b is True
    assert md5_a == md5_b
    assert path_a == path_b
    assert len(sdc_t08_s07_store.list_cached_blobs()) == 1


def test_dvc_yaml_pointer_round_trip_via_pyyaml(sdc_t08_s07_store: Any) -> None:
    raw = b"feature_a,feature_b,label\n0.1,0.2,0\n0.9,0.8,1\n"
    dvc_path, pointer, _ = sdc_t08_s07_store.write_dvc_pointer(
        "data/train.csv", raw, meta={"owner": "mlops-team"}
    )
    assert dvc_path.suffix == ".dvc"
    parsed_raw = yaml.safe_load(dvc_path.read_text(encoding="utf-8"))
    assert parsed_raw["outs"][0]["hash"] == "md5"
    assert parsed_raw["outs"][0]["size"] == len(raw)
    assert parsed_raw["meta"]["owner"] == "mlops-team"

    reloaded = sdc_t08_s07_store.read_dvc_pointer(dvc_path)
    assert reloaded == pointer
    assert sdc_t08_s07_store.verify_dvc_integrity(dvc_path) == raw


def test_dvc_integrity_detects_bitflip_tampering(sdc_t08_s07_store: Any) -> None:
    raw = b"clean-training-rows-1234567890"
    dvc_path, pointer, _ = sdc_t08_s07_store.write_dvc_pointer("data/clean.csv", raw)
    blob_path = sdc_t08_s07_store.blob_path_for_md5(pointer.outs[0].md5)

    # Flip a single byte in-place (same length!) to trigger MD5/SHA-256 tamper detection
    corrupted = bytearray(blob_path.read_bytes())
    corrupted[0] ^= 0xFF
    blob_path.write_bytes(bytes(corrupted))

    with pytest.raises(ValueError, match="MD5 tamper detected"):
        sdc_t08_s07_store.verify_dvc_integrity(dvc_path)


def test_dvc_integrity_detects_missing_cached_blob(sdc_t08_s07_store: Any) -> None:
    dvc_path, pointer, _ = sdc_t08_s07_store.write_dvc_pointer("data/ephemeral.csv", b"abc123")
    blob_path = sdc_t08_s07_store.blob_path_for_md5(pointer.outs[0].md5)
    blob_path.unlink()

    with pytest.raises(FileNotFoundError, match="Missing cached blob"):
        sdc_t08_s07_store.verify_dvc_integrity(dvc_path)


@pytest.mark.parametrize(
    "bad_rev",
    [
        "main",
        "master",
        "latest",
        "v1.0.0",
        "abc1234",
        "A" * 40,  # uppercase not canonical lowercase hex
        "g" * 40,  # non-hex char
        "",
        None,
    ],
)
def test_hf_hub_revision_pinning_rejects_mutable_or_invalid_refs(
    sdc_t08_s07_mod: Any, bad_rev: str | None
) -> None:
    with pytest.raises(ValueError):
        sdc_t08_s07_mod.validate_hf_hub_revision("sdc-saudi/credit-encoder", bad_rev)


def test_hf_hub_revision_pinning_accepts_40_char_sha_and_rejects_bad_repo(
    sdc_t08_s07_mod: Any,
) -> None:
    sha = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b"
    assert sdc_t08_s07_mod.validate_hf_hub_revision("org/model-v1", sha) == sha
    with pytest.raises(ValueError, match="Invalid Hugging Face repo_id"):
        sdc_t08_s07_mod.validate_hf_hub_revision("single-segment-no-slash", sha)


def test_safetensors_save_load_exact_numpy_parity_and_header_metadata(
    sdc_t08_s07_mod: Any, tmp_path: Path
) -> None:
    tensors = {
        "encoder.weight": np.array([[0.25, -0.75, 1.5], [0.0, 2.0, -0.125]], dtype=np.float32),
        "encoder.bias": np.array([0.5, -0.5], dtype=np.float32),
        "quant.scale": np.array([1, 2, 4], dtype=np.int64),
    }
    meta = {"model_name": "credit-mlp", "dataset_tag": "v1.0.0", "git_sha": "abcdef12"}
    out = sdc_t08_s07_mod.save_model_weights_safetensors(
        tensors, tmp_path / "model.safetensors", metadata=meta
    )

    header = sdc_t08_s07_mod.read_safetensors_header(out)
    assert header["__metadata__"] == meta
    assert header["encoder.weight"]["shape"] == [2, 3]
    assert header["encoder.weight"]["dtype"] == "F32"

    loaded_tensors, loaded_meta = sdc_t08_s07_mod.load_model_weights_safetensors(out)
    assert loaded_meta == meta
    assert set(loaded_tensors.keys()) == set(tensors.keys())
    for k, expected in tensors.items():
        assert np.array_equal(loaded_tensors[k], expected)
        assert loaded_tensors[k].dtype == expected.dtype


def test_static_pickle_opcode_audit_flags_reduce_without_executing(sdc_t08_s07_mod: Any) -> None:
    payload = sdc_t08_s07_mod.build_illustrative_reduce_pickle_bytes()
    report = sdc_t08_s07_mod.inspect_pickle_risk_opcodes(payload)
    assert report.has_rce_opcodes is True
    assert "REDUCE" in report.dangerous_opcodes
    assert any(op in report.dangerous_opcodes for op in ("GLOBAL", "STACK_GLOBAL"))
    assert report.total_opcodes > 0


def test_immutable_version_commit_prevents_tag_overwrite(sdc_t08_s07_store: Any) -> None:
    weights = {"w": np.array([1.0, 2.0], dtype=np.float32)}
    sdc_t08_s07_store.commit_version(
        tag="v1.0.0",
        file_contents={"data/train.csv": b"a,b\n1,2\n"},
        schema_columns=("a", "b"),
        code_commit="abcdef123",
        config={"lr": 0.01},
        model_tensors=weights,
        hf_repo_id="org/repo",
        hf_revision=PINNED_SHA_1,
    )
    with pytest.raises(ValueError, match="Immutable tag 'v1.0.0' already exists"):
        sdc_t08_s07_store.commit_version(
            tag="v1.0.0",
            file_contents={"data/train.csv": b"a,b\n9,9\n"},
            schema_columns=("a", "b"),
            code_commit="deadbeef0",
            config={"lr": 0.02},
            model_tensors=weights,
            hf_repo_id="org/repo",
            hf_revision=PINNED_SHA_1,
        )


def test_commit_rejects_missing_parent_tag(sdc_t08_s07_store: Any) -> None:
    with pytest.raises(KeyError, match="Parent tag 'v0.9.0' does not exist"):
        sdc_t08_s07_store.commit_version(
            tag="v1.0.0",
            file_contents={"data/train.csv": b"x\n1\n"},
            schema_columns=("x",),
            code_commit="abcdef123",
            config={},
            model_tensors={"w": np.array([1.0], dtype=np.float32)},
            hf_repo_id="org/repo",
            hf_revision=PINNED_SHA_1,
            parent_tag="v0.9.0",
        )


def test_manifest_diff_and_lineage_trace_across_versions(sdc_t08_s07_store: Any) -> None:
    eval_csv = b"id,f1,label\n1,0.5,0\n"
    sdc_t08_s07_store.commit_version(
        tag="v1.0.0",
        file_contents={"data/train.csv": b"id,f1,label\n2,0.7,1\n", "data/eval.csv": eval_csv},
        schema_columns=("id", "f1", "label"),
        code_commit="1111111a",
        config={"seed": 42},
        model_tensors={"w": np.array([0.5], dtype=np.float32)},
        hf_repo_id="org/repo",
        hf_revision=PINNED_SHA_1,
    )
    sdc_t08_s07_store.commit_version(
        tag="v1.1.0",
        file_contents={
            "data/train.csv": b"id,f1,label\n2,0.7,1\n3,0.9,1\n",
            "data/eval.csv": eval_csv,
            "data/extra.csv": b"id,f2\n2,0.3\n",
        },
        schema_columns=("id", "f1", "f2", "label"),
        code_commit="2222222b",
        config={"seed": 42},
        model_tensors={"w": np.array([0.8], dtype=np.float32)},
        hf_repo_id="org/repo",
        hf_revision=PINNED_SHA_2,
        parent_tag="v1.0.0",
    )

    diff = sdc_t08_s07_store.diff_manifests("v1.0.0", "v1.1.0")
    assert diff["added_files"] == ["data/extra.csv"]
    assert diff["modified_files"] == ["data/train.csv"]
    assert diff["unchanged_files"] == ["data/eval.csv"]
    assert diff["schema_added"] == ["f2"]
    assert diff["model_changed"] is True

    lineage = sdc_t08_s07_store.trace_lineage("v1.1.0")
    assert [entry["tag"] for entry in lineage] == ["v1.1.0", "v1.0.0"]
    assert len(sdc_t08_s07_store.list_cached_blobs()) == 6


def test_safetensors_rejects_empty_tensor_dict(sdc_t08_s07_mod: Any, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="At least one NumPy tensor"):
        sdc_t08_s07_mod.save_model_weights_safetensors({}, tmp_path / "empty.safetensors")


def test_station07_main_entrypoint_succeeds(sdc_t08_s07_mod: Any) -> None:
    assert sdc_t08_s07_mod.main() == 0
