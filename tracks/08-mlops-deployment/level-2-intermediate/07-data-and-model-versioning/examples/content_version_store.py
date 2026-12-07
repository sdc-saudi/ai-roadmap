#!/usr/bin/env python3
"""Station 07 Example: Content-addressed DVC-style dataset & model version store with lineage & diff."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class VersionManifest:
    tag: str
    files: dict[str, str]
    schema_columns: tuple[str, ...]
    code_commit: str
    config_hash: str
    model_hash: str
    parent_tag: str | None = None


@dataclass
class ContentVersionStore:
    objects: dict[str, bytes] = field(default_factory=dict)
    manifests: dict[str, VersionManifest] = field(default_factory=dict)

    def put_object(self, raw_bytes: bytes) -> str:
        digest = sha256_bytes(raw_bytes)
        if digest not in self.objects:
            self.objects[digest] = raw_bytes
        return digest

    def commit_version(
        self,
        tag: str,
        file_contents: dict[str, bytes],
        schema_columns: tuple[str, ...],
        code_commit: str,
        config: dict[str, object],
        model_bytes: bytes,
        parent_tag: str | None = None,
    ) -> VersionManifest:
        if tag in self.manifests:
            raise ValueError(f"Immutable tag '{tag}' already exists and cannot be overwritten.")
        if parent_tag is not None and parent_tag not in self.manifests:
            raise KeyError(f"Parent tag '{parent_tag}' does not exist.")

        file_hashes = {path: self.put_object(content) for path, content in sorted(file_contents.items())}
        model_hash = self.put_object(model_bytes)
        config_hash = sha256_bytes(json.dumps(config, sort_keys=True).encode("utf-8"))

        manifest = VersionManifest(
            tag=tag,
            files=file_hashes,
            schema_columns=schema_columns,
            code_commit=code_commit,
            config_hash=config_hash,
            model_hash=model_hash,
            parent_tag=parent_tag,
        )
        self.manifests[tag] = manifest
        return manifest

    def diff_manifests(self, tag_old: str, tag_new: str) -> dict[str, object]:
        m_old = self.manifests[tag_old]
        m_new = self.manifests[tag_new]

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
            "model_changed": m_old.model_hash != m_new.model_hash,
            "schema_added": schema_added,
            "schema_removed": schema_removed,
        }

    def trace_lineage(self, tag: str) -> list[dict[str, str]]:
        chain: list[dict[str, str]] = []
        cursor: str | None = tag
        while cursor is not None:
            m = self.manifests[cursor]
            chain.append(
                {
                    "tag": m.tag,
                    "code_commit": m.code_commit,
                    "config_hash": m.config_hash[:12],
                    "model_hash": m.model_hash[:12],
                }
            )
            cursor = m.parent_tag
        return chain


def main() -> int:
    store = ContentVersionStore()

    eval_bytes = b"id,feature_a,label\n1,0.4,0\n2,0.9,1\n"
    train_v1 = b"id,feature_a,label\n10,0.2,0\n11,0.8,1\n"
    train_v2 = train_v1 + b"12,0.95,1\n"

    m1 = store.commit_version(
        tag="v1.0.0",
        file_contents={"data/train.csv": train_v1, "data/eval.csv": eval_bytes},
        schema_columns=("id", "feature_a", "label"),
        code_commit="a1b2c3d",
        config={"lr": 0.1, "seed": 42},
        model_bytes=b'{"weights": [0.5], "bias": -0.2}',
    )
    m2 = store.commit_version(
        tag="v1.1.0",
        file_contents={
            "data/train.csv": train_v2,
            "data/eval.csv": eval_bytes,  # Content unchanged -> deduplicated in object store
            "data/features_extra.csv": b"id,geo_score\n10,0.7\n",
        },
        schema_columns=("id", "feature_a", "geo_score", "label"),
        code_commit="e4f5g6h",
        config={"lr": 0.08, "seed": 42},
        model_bytes=b'{"weights": [0.6, 0.3], "bias": -0.15}',
        parent_tag="v1.0.0",
    )

    diff = store.diff_manifests("v1.0.0", "v1.1.0")
    lineage = store.trace_lineage("v1.1.0")
    print("Version v1.0.0 model hash:", m1.model_hash[:16])
    print("Version v1.1.0 model hash:", m2.model_hash[:16])
    print("Total deduplicated objects in store:", len(store.objects))
    print("Manifest Diff (v1.0.0 -> v1.1.0):", json.dumps(diff, indent=2))
    print("Lineage Chain (v1.1.0):", json.dumps(lineage, indent=2))

    # Verify immutability enforcement
    try:
        store.commit_version("v1.0.0", {"x": b"1"}, ("id",), "bad", {}, b"m")
        raise AssertionError("Overwriting immutable tag must fail")
    except ValueError as exc:
        print("Immutability guard caught overwrite:", exc)

    assert diff["added_files"] == ["data/features_extra.csv"]
    assert diff["modified_files"] == ["data/train.csv"]
    assert diff["unchanged_files"] == ["data/eval.csv"]
    assert diff["schema_added"] == ["geo_score"]
    assert len(store.objects) == 6  # eval.csv deduplicated across 7 total objects
    assert len(lineage) == 2 and lineage[1]["tag"] == "v1.0.0"
    print("\nAll content-addressed data & model versioning checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
