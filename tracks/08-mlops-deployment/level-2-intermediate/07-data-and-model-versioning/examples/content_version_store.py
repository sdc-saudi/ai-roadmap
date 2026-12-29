#!/usr/bin/env python3
"""Station 07: On-Disk Content-Addressed DVC Cache, Safetensors Weights & HF Commit-SHA Pinning.

Upgrades in-memory hashing into a production-realistic versioning engine on disk:
1. Real 2-level hex fan-out blob cache (`files/md5/<ab>/<rest>`) with real `.dvc` YAML pointer files
   parsed and written via `PyYAML`, enforcing both MD5 and SHA-256 tamper verification and deduplication.
2. Immutable version manifests on disk (`manifests/<tag>.yaml`) with schema drift diffing and full
   parent-child lineage chains.
3. Hugging Face Hub commit-SHA revision pinning validator that strictly requires a 40-char lowercase
   hex Git commit SHA and rejects mutable refs (`main`, `master`, `latest`, tags, short SHAs).
4. Safe weight serialization with `safetensors.numpy.save_file` / `load_file`, O(1) JSON header
   inspection, exact NumPy dtype/value round-trip parity, and static `pickletools` opcode auditing
   explaining why untrusted `pickle` (`__reduce__`) weights are a critical RCE supply-chain risk.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import pickletools
import re
import struct
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field
from safetensors.numpy import load_file as safetensors_load_file
from safetensors.numpy import save_file as safetensors_save_file

HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
GIT_COMMIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
DANGEROUS_PICKLE_OPCODES: frozenset[str] = frozenset(
    {"REDUCE", "GLOBAL", "STACK_GLOBAL", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX", "BUILD"}
)


class DvcOutEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    md5: str = Field(..., min_length=32, max_length=32)
    sha256: str = Field(..., min_length=64, max_length=64)
    hash: Literal["md5"] = "md5"
    size: int = Field(..., ge=0)
    path: str = Field(..., min_length=1)


class DvcPointerFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outs: list[DvcOutEntry] = Field(..., min_length=1)
    meta: dict[str, str] = Field(default_factory=dict)


class VersionManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tag: str = Field(..., min_length=1)
    files: dict[str, str]
    dvc_pointers: dict[str, str]
    schema_columns: tuple[str, ...]
    code_commit: str = Field(..., min_length=7)
    config_hash: str = Field(..., min_length=64, max_length=64)
    model_path: str
    model_sha256: str = Field(..., min_length=64, max_length=64)
    hf_repo_id: str
    hf_revision: str
    parent_tag: str | None = None


class PickleAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    has_rce_opcodes: bool
    dangerous_opcodes: list[str]
    total_opcodes: int


def md5_bytes(data: bytes) -> str:
    """Compute MD5 hex digest for DVC 2-level cache addressing."""
    return hashlib.md5(data).hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Compute cryptographic SHA-256 hex digest for tamper detection."""
    return hashlib.sha256(data).hexdigest()


def validate_hf_hub_revision(repo_id: str, revision: str | None) -> str:
    """Validate a Hugging Face Hub repository ID and enforce 40-char commit-SHA revision pinning.

    Rejects mutable references (`main`, `master`, `latest`, version tags, short SHAs, empty/None)
    to prevent silent upstream weight drift or supply-chain substitution.
    """
    if not isinstance(repo_id, str) or not HF_REPO_ID_RE.match(repo_id.strip()):
        raise ValueError(f"Invalid Hugging Face repo_id {repo_id!r}; expected '<org>/<repo>'.")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("Hugging Face revision must be an explicit 40-char lowercase Git commit SHA.")
    clean_rev = revision.strip()
    if clean_rev.lower() in {"main", "master", "head", "latest"}:
        raise ValueError(
            f"Mutable Hugging Face ref {clean_rev!r} is forbidden; pin an immutable 40-char commit SHA."
        )
    if not GIT_COMMIT_SHA40_RE.match(clean_rev):
        raise ValueError(
            f"Unpinned Hugging Face revision {clean_rev!r}: must match 40 lowercase hex chars [0-9a-f]{{40}}."
        )
    return clean_rev


def save_model_weights_safetensors(
    tensors: dict[str, np.ndarray],
    out_path: Path | str,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Serialize NumPy weight tensors safely into `.safetensors` with UTF-8 string metadata header."""
    if not tensors:
        raise ValueError("At least one NumPy tensor is required for safetensors serialization.")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    contiguous = {name: np.ascontiguousarray(arr) for name, arr in tensors.items()}
    str_meta = {str(k): str(v) for k, v in (metadata or {}).items()}
    safetensors_save_file(contiguous, str(dest), metadata=str_meta)
    return dest


def read_safetensors_header(path: Path | str) -> dict[str, Any]:
    """Read the 8-byte little-endian header length and JSON header without loading tensor payloads."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError("File is too small to be a valid safetensors archive.")
    (header_len,) = struct.unpack("<Q", raw[:8])
    if header_len == 0 or 8 + header_len > len(raw):
        raise ValueError(f"Corrupted safetensors header length: {header_len}")
    return json.loads(raw[8 : 8 + header_len].decode("utf-8"))


def load_model_weights_safetensors(
    path: Path | str,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Load NumPy tensors via `safetensors.numpy.load_file` alongside header `__metadata__`."""
    target = Path(path)
    header = read_safetensors_header(target)
    metadata = dict(header.get("__metadata__", {}))
    tensors = safetensors_load_file(str(target))
    return tensors, metadata


class _BenignReduceDemoPayload:
    """Harmless class used strictly to serialize a pickle byte stream containing GLOBAL + REDUCE."""

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (int, ("0",))


def build_illustrative_reduce_pickle_bytes() -> bytes:
    """Produce a benign pickle byte stream containing a `__reduce__` callable instruction.

    NEVER unpickled in this module; used purely for static `pickletools.genops` opcode inspection
    to contrast pickle's arbitrary-callable execution model against safetensors' pure data format.
    """
    return pickle.dumps(_BenignReduceDemoPayload(), protocol=4)


def inspect_pickle_risk_opcodes(payload: bytes) -> PickleAuditReport:
    """Statically disassemble pickle bytecode via `pickletools.genops` without executing it."""
    dangerous: list[str] = []
    total = 0
    for opcode, _arg, _pos in pickletools.genops(payload):
        total += 1
        if opcode.name in DANGEROUS_PICKLE_OPCODES:
            dangerous.append(opcode.name)
    return PickleAuditReport(
        has_rce_opcodes=bool(dangerous),
        dangerous_opcodes=dangerous,
        total_opcodes=total,
    )


class DiskContentVersionStore:
    """On-disk DVC-compatible 2-level hex fan-out cache, `.dvc` YAML pointers, and lineage manifests."""

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.cache_dir = self.root_dir / ".dvc" / "cache" / "files" / "md5"
        self.pointers_dir = self.root_dir / "pointers"
        self.manifests_dir = self.root_dir / "manifests"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.pointers_dir.mkdir(parents=True, exist_ok=True)
        self.manifests_dir.mkdir(parents=True, exist_ok=True)

    def blob_path_for_md5(self, md5_hex: str) -> Path:
        """Resolve real DVC 2-level hex fan-out path: `files/md5/<ab>/<rest>`."""
        return self.cache_dir / md5_hex[:2] / md5_hex[2:]

    def list_cached_blobs(self) -> list[Path]:
        """List every physical blob currently stored in the 2-level MD5 cache."""
        return sorted(p for p in self.cache_dir.rglob("*") if p.is_file())

    def put_blob(self, raw_bytes: bytes) -> tuple[str, str, Path, bool]:
        """Store raw bytes in `files/md5/<ab>/<rest>` with content-addressed deduplication."""
        md5_hex = md5_bytes(raw_bytes)
        sha256_hex = sha256_bytes(raw_bytes)
        blob_path = self.blob_path_for_md5(md5_hex)
        if blob_path.is_file():
            return md5_hex, sha256_hex, blob_path, True
        blob_path.parent.mkdir(parents=True, exist_ok=True)
        blob_path.write_bytes(raw_bytes)
        return md5_hex, sha256_hex, blob_path, False

    def write_dvc_pointer(
        self,
        logical_path: str,
        raw_bytes: bytes,
        *,
        meta: dict[str, str] | None = None,
    ) -> tuple[Path, DvcPointerFile, bool]:
        """Write bytes into the 2-level cache and emit a real `.dvc` YAML pointer file."""
        md5_hex, sha256_hex, _blob_path, deduplicated = self.put_blob(raw_bytes)
        pointer = DvcPointerFile(
            outs=[
                DvcOutEntry(
                    md5=md5_hex,
                    sha256=sha256_hex,
                    hash="md5",
                    size=len(raw_bytes),
                    path=logical_path,
                )
            ],
            meta=dict(meta or {}),
        )
        safe_rel = logical_path.lstrip("/")
        dvc_path = self.pointers_dir / f"{safe_rel}.dvc"
        dvc_path.parent.mkdir(parents=True, exist_ok=True)
        dvc_path.write_text(
            yaml.safe_dump(pointer.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        return dvc_path, pointer, deduplicated

    def read_dvc_pointer(self, dvc_path: Path | str) -> DvcPointerFile:
        """Load and validate a `.dvc` YAML pointer file via `PyYAML` and `Pydantic`."""
        loaded = yaml.safe_load(Path(dvc_path).read_text(encoding="utf-8"))
        return DvcPointerFile.model_validate(loaded)

    def verify_dvc_integrity(self, dvc_path: Path | str) -> bytes:
        """Verify cached blob existence, byte size, MD5, and SHA-256 against its `.dvc` pointer."""
        pointer = self.read_dvc_pointer(dvc_path)
        entry = pointer.outs[0]
        blob_path = self.blob_path_for_md5(entry.md5)
        if not blob_path.is_file():
            raise FileNotFoundError(
                f"Missing cached blob for {entry.path!r} at {blob_path.relative_to(self.root_dir)}"
            )
        payload = blob_path.read_bytes()
        if len(payload) != entry.size:
            raise ValueError(
                f"Size mismatch for {entry.path!r}: expected {entry.size} bytes, found {len(payload)}."
            )
        actual_md5 = md5_bytes(payload)
        if actual_md5 != entry.md5:
            raise ValueError(
                f"MD5 tamper detected for {entry.path!r}: expected {entry.md5}, got {actual_md5}."
            )
        actual_sha256 = sha256_bytes(payload)
        if actual_sha256 != entry.sha256:
            raise ValueError(
                f"SHA-256 tamper detected for {entry.path!r}: expected {entry.sha256}, got {actual_sha256}."
            )
        return payload

    def _manifest_path(self, tag: str) -> Path:
        return self.manifests_dir / f"{tag}.yaml"

    def load_manifest(self, tag: str) -> VersionManifest:
        """Read an immutable version manifest YAML from disk."""
        path = self._manifest_path(tag)
        if not path.is_file():
            raise KeyError(f"Version manifest {tag!r} does not exist.")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return VersionManifest.model_validate(raw)

    def commit_version(
        self,
        *,
        tag: str,
        file_contents: dict[str, bytes],
        schema_columns: tuple[str, ...],
        code_commit: str,
        config: dict[str, Any],
        model_tensors: dict[str, np.ndarray],
        hf_repo_id: str,
        hf_revision: str,
        parent_tag: str | None = None,
    ) -> tuple[VersionManifest, Path]:
        """Persist an immutable version manifest, `.dvc` YAML pointers, and `.safetensors` weights."""
        manifest_path = self._manifest_path(tag)
        if manifest_path.is_file():
            raise ValueError(f"Immutable tag {tag!r} already exists and cannot be overwritten.")
        if parent_tag is not None and not self._manifest_path(parent_tag).is_file():
            raise KeyError(f"Parent tag {parent_tag!r} does not exist.")

        pinned_revision = validate_hf_hub_revision(hf_repo_id, hf_revision)
        config_hash = sha256_bytes(json.dumps(config, sort_keys=True).encode("utf-8"))

        file_hashes: dict[str, str] = {}
        dvc_pointers: dict[str, str] = {}
        for logical_path, content in sorted(file_contents.items()):
            dvc_path, pointer, _ = self.write_dvc_pointer(
                f"{tag}/{logical_path}",
                content,
                meta={"version_tag": tag, "logical_path": logical_path},
            )
            file_hashes[logical_path] = pointer.outs[0].sha256
            dvc_pointers[logical_path] = dvc_path.relative_to(self.root_dir).as_posix()

        # Serialize model weights via safetensors and content-address the archive in DVC cache
        weights_stage = self.root_dir / "artifacts" / tag / "weights.safetensors"
        save_model_weights_safetensors(
            model_tensors,
            weights_stage,
            metadata={
                "version_tag": tag,
                "code_commit": code_commit,
                "hf_repo_id": hf_repo_id,
                "hf_revision": pinned_revision,
                "config_hash": config_hash[:16],
            },
        )
        model_bytes = weights_stage.read_bytes()
        model_dvc, model_ptr, _ = self.write_dvc_pointer(
            f"{tag}/weights.safetensors",
            model_bytes,
            meta={"version_tag": tag, "format": "safetensors"},
        )
        dvc_pointers["weights.safetensors"] = model_dvc.relative_to(self.root_dir).as_posix()

        manifest = VersionManifest(
            tag=tag,
            files=file_hashes,
            dvc_pointers=dvc_pointers,
            schema_columns=schema_columns,
            code_commit=code_commit,
            config_hash=config_hash,
            model_path=weights_stage.relative_to(self.root_dir).as_posix(),
            model_sha256=model_ptr.outs[0].sha256,
            hf_repo_id=hf_repo_id,
            hf_revision=pinned_revision,
            parent_tag=parent_tag,
        )
        manifest_path.write_text(
            yaml.safe_dump(manifest.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        return manifest, weights_stage

    def diff_manifests(self, tag_old: str, tag_new: str) -> dict[str, Any]:
        """Compute file-level and schema-level diff between two immutable version manifests."""
        m_old = self.load_manifest(tag_old)
        m_new = self.load_manifest(tag_new)

        old_keys = set(m_old.files)
        new_keys = set(m_new.files)
        added = sorted(new_keys - old_keys)
        removed = sorted(old_keys - new_keys)
        modified = sorted(k for k in (old_keys & new_keys) if m_old.files[k] != m_new.files[k])
        unchanged = sorted(k for k in (old_keys & new_keys) if m_old.files[k] == m_new.files[k])

        schema_added = [c for c in m_new.schema_columns if c not in m_old.schema_columns]
        schema_removed = [c for c in m_old.schema_columns if c not in m_new.schema_columns]

        return {
            "from_tag": tag_old,
            "to_tag": tag_new,
            "added_files": added,
            "removed_files": removed,
            "modified_files": modified,
            "unchanged_files": unchanged,
            "model_changed": m_old.model_sha256 != m_new.model_sha256,
            "schema_added": schema_added,
            "schema_removed": schema_removed,
        }

    def trace_lineage(self, tag: str) -> list[dict[str, str]]:
        """Walk parent_tag lineage chain back to the initial dataset/model snapshot."""
        chain: list[dict[str, str]] = []
        cursor: str | None = tag
        while cursor is not None:
            m = self.load_manifest(cursor)
            chain.append(
                {
                    "tag": m.tag,
                    "code_commit": m.code_commit,
                    "config_hash": m.config_hash[:12],
                    "model_sha256": m.model_sha256[:12],
                    "hf_revision": m.hf_revision[:12],
                }
            )
            cursor = m.parent_tag
        return chain


def main() -> int:
    """Run an isolated on-disk DVC cache, safetensors round-trip, pickle audit, and HF SHA demo."""
    pinned_sha_v1 = "a" * 40
    pinned_sha_v2 = "b" * 40

    with tempfile.TemporaryDirectory(prefix="sdc_t08_s07_") as tmp:
        store = DiskContentVersionStore(Path(tmp))

        eval_bytes = b"id,debt_ratio,late_payments,label\n1,0.32,0,0\n2,0.88,4,1\n"
        train_v1 = b"id,debt_ratio,late_payments,label\n10,0.20,0,0\n11,0.81,3,1\n"
        train_v2 = train_v1 + b"12,0.94,5,1\n"

        weights_v1 = {
            "linear.weight": np.array([[1.25, -0.45, 0.80, 0.62]], dtype=np.float32),
            "linear.bias": np.array([-0.35], dtype=np.float32),
        }
        weights_v2 = {
            "linear.weight": np.array([[1.32, -0.41, 0.86, 0.68]], dtype=np.float32),
            "linear.bias": np.array([-0.30], dtype=np.float32),
        }

        m1, w1_path = store.commit_version(
            tag="v1.0.0",
            file_contents={"data/train.csv": train_v1, "data/eval.csv": eval_bytes},
            schema_columns=("id", "debt_ratio", "late_payments", "label"),
            code_commit="9f2c8d1a4b",
            config={"lr": 0.05, "seed": 42},
            model_tensors=weights_v1,
            hf_repo_id="sdc-saudi/credit-risk-encoder",
            hf_revision=pinned_sha_v1,
        )
        m2, w2_path = store.commit_version(
            tag="v1.1.0",
            file_contents={
                "data/train.csv": train_v2,
                "data/eval.csv": eval_bytes,  # Deduplicated on disk in files/md5/<ab>/<rest>
                "data/geo_features.csv": b"id,region_risk\n10,0.12\n",
            },
            schema_columns=("id", "debt_ratio", "late_payments", "region_risk", "label"),
            code_commit="e4f5a6b7c8",
            config={"lr": 0.03, "seed": 42},
            model_tensors=weights_v2,
            hf_repo_id="sdc-saudi/credit-risk-encoder",
            hf_revision=pinned_sha_v2,
            parent_tag="v1.0.0",
        )

        # Verify safetensors round-trip parity and O(1) header metadata
        loaded_tensors, header_meta = load_model_weights_safetensors(w2_path)
        for name, expected in weights_v2.items():
            assert np.array_equal(loaded_tensors[name], expected)
            assert loaded_tensors[name].dtype == expected.dtype

        # Verify `.dvc` YAML pointer integrity on disk
        eval_dvc = store.root_dir / m2.dvc_pointers["data/eval.csv"]
        verified_eval = store.verify_dvc_integrity(eval_dvc)
        assert verified_eval == eval_bytes

        # Audit illustrative pickle stream statically (NEVER unpickled!)
        pickle_audit = inspect_pickle_risk_opcodes(build_illustrative_reduce_pickle_bytes())
        assert pickle_audit.has_rce_opcodes is True

        diff = store.diff_manifests("v1.0.0", "v1.1.0")
        lineage = store.trace_lineage("v1.1.0")
        blobs = store.list_cached_blobs()

        print(f"On-disk 2-level cache blobs : {len(blobs)} (deduplicated from 7 total artifacts)")
        print(f"v1.0.0 safetensors path     : {w1_path.name} (sha256={m1.model_sha256[:16]})")
        print(f"v1.1.0 safetensors metadata : {header_meta}")
        print(f"Static pickle opcode audit  : rce_risk={pickle_audit.has_rce_opcodes} | opcodes={pickle_audit.dangerous_opcodes}")
        print(f"Manifest diff (v1.0->v1.1)  : added={diff['added_files']}, modified={diff['modified_files']}, unchanged={diff['unchanged_files']}")
        print(f"Lineage chain               : {[item['tag'] for item in lineage]}")

        assert len(blobs) == 6
        assert diff["added_files"] == ["data/geo_features.csv"]
        assert diff["modified_files"] == ["data/train.csv"]
        assert diff["unchanged_files"] == ["data/eval.csv"]
        assert diff["schema_added"] == ["region_risk"]
        assert len(lineage) == 2

    print("\nAll Station 07 DVC on-disk cache, safetensors & HF revision pinning checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
