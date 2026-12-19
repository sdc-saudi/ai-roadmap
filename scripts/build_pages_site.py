#!/usr/bin/env python3
"""Stage and verify the interactive WideRoad MkDocs Material site from curriculum.yaml."""

from __future__ import annotations

import argparse
import html
import json
import posixpath
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import yaml

PROTECTED_DIR_NAMES = {
    ".git",
    "00-station-zero",
    "tracks",
    "docs",
    "assets",
    "scripts",
    "templates",
    "site_assets",
    "requirements",
    ".github",
    "_forensic_audit",
}

EXCLUDE_STAGE_PARTS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    "_forensic_audit",
    "_pages_docs",
    "_pages_site",
    "tests",
}

TOP_STAGE_FILES = [
    "START-HERE.md",
    "CERTIFICATIONS.md",
    "YOUTUBE-PLAYLISTS.md",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
    "BOOKS.md",
]

CATEGORY_MAP = {
    1: "apps",
    4: "apps",
    5: "apps",
    2: "ml-data",
    7: "ml-data",
    3: "dl-cv",
    6: "dl-cv",
    8: "mlops",
}

FORMAT_LABELS = {
    "colab_notebook": "Colab Notebook",
    "hands_on_lab": "مختبر عملي",
    "case_study_worksheet": "دراسة حالة",
    "project": "مشروع مستوى",
}

UNIT_NUM_RE = re.compile(r"^\d{2}[a-z]?$")


def _format_unit_num(val: int | str) -> str:
    """Format a module or station number (int >= 1 -> '01', or string matching '^\\d{2}[a-z]?$')."""
    if isinstance(val, int) and not isinstance(val, bool) and val >= 1:
        return f"{val:02d}"
    if isinstance(val, str) and UNIT_NUM_RE.fullmatch(val):
        return val
    raise ValueError(f"Invalid unit number {val!r}: expected int >= 1 or '^\\d{{2}}[a-z]?$'")

KNOWN_EXTRA_DOC_LABELS = {
    "examples/sample_design_note.md": "نموذج Design Note",
    "examples/sample_model_card.md": "نموذج بطاقة النموذج (Model Card)",
    "starter/index.md": "دليل البداية (Starter)",
    "starter/runbook_template.md": "قالب Runbook",
    "starter/MODEL_CARD.md": "بطاقة النموذج (MODEL_CARD)",
}

SVG_RING_TEMPLATE = (
    '<svg class="sdc-ring-svg" viewBox="0 0 44 44" aria-hidden="true">'
    '<circle class="sdc-ring-bg" cx="22" cy="22" r="18" />'
    '<circle class="sdc-ring-fg" cx="22" cy="22" r="18" data-ring-circ="113.1" />'
    "</svg>"
)

SVG_FLAG_ICON = (
    '<svg class="sdc-svg-icon" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">'
    '<path d="M5 3v18h2v-7h10l-2-4 2-4H7V3H5z"/>'
    "</svg>"
)

SVG_CHECKERED_FINISH = (
    '<svg class="sdc-finish-flag" viewBox="0 0 64 36" aria-hidden="true">'
    '<rect x="0" y="0" width="16" height="12" fill="#0B2E26"/>'
    '<rect x="16" y="0" width="16" height="12" fill="#FFFFFF"/>'
    '<rect x="32" y="0" width="16" height="12" fill="#0B2E26"/>'
    '<rect x="48" y="0" width="16" height="12" fill="#FFFFFF"/>'
    '<rect x="0" y="12" width="16" height="12" fill="#FFFFFF"/>'
    '<rect x="16" y="12" width="16" height="12" fill="#0B2E26"/>'
    '<rect x="32" y="12" width="16" height="12" fill="#FFFFFF"/>'
    '<rect x="48" y="12" width="16" height="12" fill="#0B2E26"/>'
    '<rect x="0" y="24" width="16" height="12" fill="#0B2E26"/>'
    '<rect x="16" y="24" width="16" height="12" fill="#FFFFFF"/>'
    '<rect x="32" y="24" width="16" height="12" fill="#0B2E26"/>'
    '<rect x="48" y="24" width="16" height="12" fill="#FFFFFF"/>'
    "</svg>"
)

FENCE_CHUNK_RE = re.compile(r"(```[\s\S]*?```|~~~[\s\S]*?~~~)")
NON_FENCE_TOKEN_RE = re.compile(
    r"(!?\[(?:`[^`\n]+`|!\[[^\]\n]*\]\([^)\n]*\)|[^\]\n])*\]\()([^)\s]+)((?:\s+\"[^\"]*\")?\))"
    r"|(`[^`\n]+`)"
    r"""|(\b(?:href|src)\s*=\s*")([^"]+)(")"""
)


def _prereq_display(track: dict[str, Any]) -> str:
    """Return human-readable prerequisite summary for a track."""
    label = track.get("prerequisites_label")
    if isinstance(label, str) and label.strip():
        return label.strip()
    raw = track.get("prerequisites")
    if isinstance(raw, list):
        return " + ".join(str(x) for x in raw) if raw else "Station Zero"
    return str(raw or "Station Zero")


def _tier_pill_html(quality_tier: int) -> str:
    """Render an honest, subtle quality_tier badge distinguishing Tier 1 Verified Labs vs legacy units."""
    if quality_tier == 1:
        return (
            '<span class="sdc-tier-pill is-tier1" data-sdc-tier="1" '
            'title="مختبر هندسي موثّق بمكتبات واختبارات حقيقية">✓ Verified Engineering Lab</span>'
        )
    return (
        f'<span class="sdc-tier-pill is-legacy" data-sdc-tier="{quality_tier}" '
        f'title="قيد الترقية المختبرية إلى المعيار الهندسي الحديث (Tier {quality_tier})">'
        "قيد الترقية المختبرية</span>"
    )


def _safe_rmtree(target: Path, repo_root: Path) -> None:
    """Clean staging directory safely without risking source directories."""
    resolved = target.resolve()
    root_resolved = repo_root.resolve()
    if resolved == root_resolved:
        raise RuntimeError(f"Refusing to delete repository root: {resolved}")
    if resolved.parent == root_resolved and resolved.name in PROTECTED_DIR_NAMES:
        raise RuntimeError(f"Refusing to delete protected repository folder: {resolved}")
    if len(resolved.parts) <= 3:
        raise RuntimeError(f"Refusing to delete shallow path: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def _stage_rel_for_md(repo_rel: str) -> str:
    """Map source repo-relative Markdown path to staged docs-relative path."""
    if repo_rel == "README.md":
        return "index.md"
    if repo_rel.endswith("/README.md"):
        return repo_rel[:-9] + "index.md"
    return repo_rel


def _url_for_staged_md(stage_rel: str) -> str:
    """Compute site-root-relative URL under use_directory_urls: true."""
    if stage_rel == "index.md":
        return ""
    if stage_rel.endswith("/index.md"):
        return stage_rel[:-8]
    if stage_rel.endswith(".md"):
        return stage_rel[:-3] + "/"
    return stage_rel


def _collect_unit_metadata(data: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Collect metadata for all trackable units (Station Zero + Track stations + Capstone projects)."""
    by_source_md: dict[str, dict[str, Any]] = {}
    ordered_units: list[dict[str, Any]] = []
    colab_base = data["repo"]["colab_base"].rstrip("/")

    sz_modules: list[dict[str, Any]] = []
    for grp in data["station_zero"]["groups"]:
        sz_modules.extend(grp["modules"])
    sz_total = len(sz_modules)

    for grp_idx, grp in enumerate(data["station_zero"]["groups"], start=1):
        for mod in grp["modules"]:
            slug = mod["slug"]
            src_rel = f"00-station-zero/{slug}/README.md"
            uid = f"sz/{slug}"
            url = f"00-station-zero/{slug}/"
            colab_url = f"{colab_base}/00-station-zero/{slug}/notebook.ipynb" if mod["format"] == "colab_notebook" else ""
            meta = {
                "id": uid,
                "kind": "sz",
                "group_slug": "sz",
                "group_title": "محطة صفر — المهارات المشتركة",
                "group_total": sz_total,
                "level_num": grp_idx,
                "level_slug": grp["id"],
                "level_title_ar": grp["title_ar"],
                "number": _format_unit_num(mod["number"]),
                "title_ar": mod["title_ar"],
                "title_en": mod["title_en"],
                "format": mod["format"],
                "quality_tier": int(mod.get("quality_tier", 2)),
                "estimated_minutes": int(mod.get("estimated_minutes", 0)),
                "resources": mod.get("resources", []),
                "colab_url": colab_url,
                "url": url,
                "track_index_url": "00-station-zero/",
                "source_md": src_rel,
                "stage_md": _stage_rel_for_md(src_rel),
            }
            by_source_md[src_rel] = meta
            ordered_units.append(meta)

    for tr in data["tracks"]:
        tr_slug = tr["slug"]
        tr_items = sum(len(lvl["stations"]) + (1 if lvl.get("project") else 0) for lvl in tr["levels"])
        for lvl in tr["levels"]:
            lvl_num = int(lvl["number"])
            for st in lvl["stations"]:
                st_slug = st["slug"]
                src_rel = f"tracks/{tr_slug}/{lvl['slug']}/{st_slug}/README.md"
                uid = f"{tr_slug}/{st_slug}"
                url = f"tracks/{tr_slug}/{lvl['slug']}/{st_slug}/"
                colab_url = (
                    f"{colab_base}/tracks/{tr_slug}/{lvl['slug']}/{st_slug}/notebook.ipynb"
                    if st["format"] == "colab_notebook"
                    else ""
                )
                meta = {
                    "id": uid,
                    "kind": "station",
                    "group_slug": tr_slug,
                    "group_title": tr["title_ar"],
                    "group_total": tr_items,
                    "level_num": lvl_num,
                    "level_slug": lvl["slug"],
                    "level_title_ar": lvl["title_ar"],
                    "number": _format_unit_num(st["number"]),
                    "title_ar": st["title_ar"],
                    "title_en": st["title_en"],
                    "format": st["format"],
                    "quality_tier": int(st.get("quality_tier", 3)),
                    "estimated_minutes": int(st.get("estimated_minutes", 0)),
                    "resources": st.get("resources", []),
                    "colab_url": colab_url,
                    "url": url,
                    "track_index_url": f"tracks/{tr_slug}/",
                    "source_md": src_rel,
                    "stage_md": _stage_rel_for_md(src_rel),
                }
                by_source_md[src_rel] = meta
                ordered_units.append(meta)

            pr = lvl.get("project")
            if pr:
                pr_slug = pr["slug"]
                src_rel = f"tracks/{tr_slug}/{lvl['slug']}/{pr_slug}/README.md"
                uid = f"{tr_slug}/{pr_slug}"
                url = f"tracks/{tr_slug}/{lvl['slug']}/{pr_slug}/"
                meta = {
                    "id": uid,
                    "kind": "project",
                    "group_slug": tr_slug,
                    "group_title": tr["title_ar"],
                    "group_total": tr_items,
                    "level_num": lvl_num,
                    "level_slug": lvl["slug"],
                    "level_title_ar": lvl["title_ar"],
                    "number": lvl_num,
                    "title_ar": pr["title_ar"],
                    "title_en": pr["title_en"],
                    "format": "project",
                    "quality_tier": int(pr.get("quality_tier", 3)),
                    "estimated_minutes": int(pr.get("estimated_minutes", 0)),
                    "certification": lvl.get("certification", {}),
                    "colab_url": "",
                    "url": url,
                    "track_index_url": f"tracks/{tr_slug}/",
                    "source_md": src_rel,
                    "stage_md": _stage_rel_for_md(src_rel),
                }
                by_source_md[src_rel] = meta
                ordered_units.append(meta)

    return by_source_md, ordered_units


def _resolve_target(
    raw_target: str,
    src_repo_rel: str,
    src_stage_rel: str,
    repo_root: Path,
    staged_mds: set[str],
    github_url: str,
    branch: str,
    pdf_path: str,
) -> str:
    """Rewrite a non-external Markdown/HTML target to either staged site path or GitHub blob/tree."""
    target = raw_target.strip()
    if not target or target.startswith(("http://", "https://", "mailto:", "#", "javascript:", "data:")):
        return raw_target

    if "#" in target:
        base_part, frag = target.split("#", 1)
        frag_suffix = "#" + frag
    else:
        base_part, frag_suffix = target, ""

    if not base_part:
        return raw_target

    base_clean = unquote(base_part)
    src_dir = posixpath.dirname(src_repo_rel)
    norm_rel = posixpath.normpath(posixpath.join(src_dir, base_clean))
    if norm_rel == ".":
        norm_rel = ""

    if norm_rel.startswith(("templates/", ".github/")) or norm_rel in {"templates", ".github"}:
        kind = "tree" if (repo_root / norm_rel).is_dir() else "blob"
        return f"{github_url}/{kind}/{branch}/{norm_rel}{frag_suffix}"

    if norm_rel == pdf_path or norm_rel.startswith("assets/"):
        staged_dir = posixpath.dirname(src_stage_rel) or "."
        rel = posixpath.relpath(norm_rel, start=staged_dir)
        return f"{rel}{frag_suffix}"

    cand_md = _stage_rel_for_md(norm_rel)
    if cand_md in staged_mds:
        staged_dir = posixpath.dirname(src_stage_rel) or "."
        rel = posixpath.relpath(cand_md, start=staged_dir)
        return f"{rel}{frag_suffix}"

    if norm_rel.endswith("/") or (repo_root / norm_rel).is_dir():
        dir_rel = norm_rel.rstrip("/")
        if (repo_root / dir_rel / "README.md").is_file() and _stage_rel_for_md(f"{dir_rel}/README.md") in staged_mds:
            staged_dir = posixpath.dirname(src_stage_rel) or "."
            rel = posixpath.relpath(_stage_rel_for_md(f"{dir_rel}/README.md"), start=staged_dir)
            return f"{rel}{frag_suffix}"
        return f"{github_url}/tree/{branch}/{dir_rel}{frag_suffix}" if dir_rel else f"{github_url}/tree/{branch}"

    return f"{github_url}/blob/{branch}/{norm_rel}{frag_suffix}"


def _rewrite_markdown_links(
    content: str,
    src_repo_rel: str,
    src_stage_rel: str,
    repo_root: Path,
    staged_mds: set[str],
    github_url: str,
    branch: str,
    pdf_path: str,
) -> str:
    """Rewrite Markdown and HTML links while leaving fenced code blocks and inline code spans untouched."""
    parts = FENCE_CHUNK_RE.split(content)
    out: list[str] = []

    def _token_sub(match: re.Match[str]) -> str:
        if match.group(4) is not None:
            return match.group(4)
        if match.group(1) is not None:
            prefix, target, suffix = match.group(1), match.group(2), match.group(3)
        else:
            prefix, target, suffix = match.group(5), match.group(6), match.group(7)
        rewritten = _resolve_target(
            target, src_repo_rel, src_stage_rel, repo_root, staged_mds, github_url, branch, pdf_path
        )
        return f"{prefix}{rewritten}{suffix}"

    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
            continue
        out.append(NON_FENCE_TOKEN_RE.sub(_token_sub, part))
    return "".join(out)


def _inject_unit_bar(content: str, unit_meta: dict[str, Any]) -> str:
    """Insert compact 0%->33%->67%->100% interactive bar with SVG ring and quality_tier badge below H1."""
    staged_dir = posixpath.dirname(unit_meta["stage_md"]) or "."
    tracker_rel = posixpath.relpath("PROGRESS-TRACKER", start=staged_dir) + "/"
    road_rel = posixpath.relpath(unit_meta["track_index_url"].rstrip("/"), start=staged_dir) + "/"
    uid = html.escape(unit_meta["id"])
    step_labels = ("فكرة", "بناء", "تسليم") if unit_meta["kind"] == "project" else ("شرح", "تطبيق", "واجب")
    tier_pill = _tier_pill_html(unit_meta["quality_tier"])

    bar_html = (
        f'<div class="sdc-unit-bar" data-sdc-unit="{uid}" '
        f'data-sdc-track="{html.escape(unit_meta["group_slug"])}" '
        f'data-sdc-track-total="{unit_meta["group_total"]}">'
        '<div class="sdc-unit-bar-left">'
        f'<div class="sdc-ring" data-sdc-unit-ring="{uid}" data-pct="0">{SVG_RING_TEMPLATE}<span class="sdc-ring-label">0%</span></div>'
        '<div class="sdc-step-row">'
        f'<button type="button" class="sdc-step-pill" data-sdc-unit="{uid}" data-step="read" aria-pressed="false">{step_labels[0]}</button>'
        f'<button type="button" class="sdc-step-pill" data-sdc-unit="{uid}" data-step="lab" aria-pressed="false">{step_labels[1]}</button>'
        f'<button type="button" class="sdc-step-pill" data-sdc-unit="{uid}" data-step="hw" aria-pressed="false">{step_labels[2]}</button>'
        "</div>"
        f'<button type="button" class="sdc-unit-toggle" data-sdc-unit="{uid}" aria-pressed="false">☐ إكمال 100%</button>'
        "</div>"
        '<div class="sdc-unit-meta">'
        f"{tier_pill}"
        f'<span class="sdc-unit-track-count">تقدّم المسار: 0 / {unit_meta["group_total"]} (0%)</span>'
        f'<a class="sdc-unit-nav-link" href="{road_rel}">🗺️ خريطة المسار</a>'
        f'<a class="sdc-unit-nav-link" href="{tracker_rel}">✅ المتتبع ↗</a>'
        "</div></div>"
    )
    lines = content.splitlines()
    in_fence = False
    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if not in_fence and re.match(r"^#\s+\S", line):
            new_lines = lines[: idx + 1] + ["", bar_html] + lines[idx + 1 :]
            return "\n".join(new_lines) + ("\n" if content.endswith("\n") else "")
    return bar_html + "\n\n" + content


def _render_vertical_road_shell(
    kind: str,
    title_ar: str,
    title_en: str,
    summary_ar: str,
    badge_text: str,
    group_slug: str,
    prerequisites: str,
    pdf_rel: str,
    groups: list[dict[str, Any]],
) -> str:
    """Generate the WideRoad interactive highway shell HTML for Station Zero or a Track index."""
    total_units = sum(len(g["items"]) for g in groups)
    segs_html = "".join(
        f'<div class="sdc-level-seg sdc-level-seg--{min(4, idx)}"><div class="sdc-level-seg-fill"></div></div>'
        for idx, _ in enumerate(groups, start=1)
    )
    hud_pills = "".join(
        f'<button type="button" class="sdc-level-pill" data-level-jump="{html.escape(g["slug"])}">'
        f'<span>{html.escape(g["short_title"])}</span>'
        f'<span class="sdc-level-pill-count">0/{len(g["items"])}</span>'
        "</button>"
        for g in groups
    )

    nodes_blocks: list[str] = []
    global_idx = 0
    for lvl_idx, grp in enumerate(groups, start=1):
        lvl_ids = [u["id"] for u in grp["items"]]
        nodes_blocks.append(
            f'<div class="sdc-level-banner" id="road-{html.escape(grp["slug"])}" '
            f'data-level-slug="{html.escape(grp["slug"])}" '
            f'data-level-ids="{html.escape(json.dumps(lvl_ids, ensure_ascii=False))}">'
            f'<span class="sdc-level-banner-num">{html.escape(grp["badge"])}</span>'
            f'<span class="sdc-level-banner-title">{html.escape(grp["title_ar"])}</span>'
            f'<span class="sdc-level-banner-prog">0 / {len(lvl_ids)}</span>'
            "</div>"
        )

        for u in grp["items"]:
            side_cls = "sdc-milestone--right" if global_idx % 2 == 0 else "sdc-milestone--left"
            uid = html.escape(u["id"])
            is_proj = u["kind"] == "project"
            pin_cls = "sdc-node-pin is-project" if is_proj else "sdc-node-pin"
            pin_inner = SVG_FLAG_ICON if is_proj else html.escape(_format_unit_num(u["number"]))
            card_cls = "sdc-road-card sdc-road-card--project" if is_proj else "sdc-road-card"
            fmt_label = FORMAT_LABELS.get(u["format"], u["format"])
            tier_pill = _tier_pill_html(u["quality_tier"])
            step_labels = ("فكرة", "بناء", "تسليم") if is_proj else ("شرح", "تطبيق", "واجب")

            if kind == "sz":
                unit_href = f"{u['url'].split('/', 1)[1]}"
                assign_href = f"{unit_href}assignment/"
            else:
                parts = u["url"].split("/")
                unit_href = f"{parts[2]}/{parts[3]}/"
                assign_href = f"{unit_href}assignment/"

            res_links: list[str] = []
            if is_proj and u.get("certification"):
                cert = u["certification"]
                if cert.get("name") and cert.get("url"):
                    res_links.append(
                        f'<a href="{html.escape(cert["url"])}" target="_blank" rel="noopener">🎓 {html.escape(cert["name"])}</a>'
                    )
            else:
                for res in u.get("resources", [])[:2]:
                    res_links.append(
                        f'<a href="{html.escape(res["url"])}" target="_blank" rel="noopener">↗ {html.escape(res["title"])}</a>'
                    )

            colab_btn = (
                f'<a class="sdc-colab-pill" href="{html.escape(u["colab_url"])}" target="_blank" rel="noopener">Open in Colab</a>'
                if u.get("colab_url")
                else ""
            )
            assign_btn = "" if is_proj else f'<a class="sdc-mini-btn" href="{html.escape(assign_href)}">الواجب</a>'
            open_label = "افتح المشروع ←" if is_proj else "افتح المحطة ←"

            nodes_blocks.append(
                f'<article class="sdc-milestone {side_cls}" data-sdc-unit="{uid}" data-level-num="{min(4, lvl_idx)}" data-pct="0">'
                f'<div class="sdc-node-anchor" data-sdc-unit-ring="{uid}" data-pct="0">'
                '<svg class="sdc-pin-ring" viewBox="0 0 58 58" aria-hidden="true">'
                '<circle class="sdc-pin-ring-bg" cx="29" cy="29" r="26" />'
                '<circle class="sdc-pin-ring-fg" cx="29" cy="29" r="26" data-ring-circ="163.36" />'
                "</svg>"
                f'<button type="button" class="{pin_cls}" data-sdc-quick="{uid}" title="تعليم/إلغاء إكمال 100%">{pin_inner}</button>'
                "</div>"
                f'<div class="{card_cls}" data-sdc-unit="{uid}" data-pct="0">'
                '<div class="sdc-road-card-top">'
                '<div class="sdc-road-card-badges">'
                f'<span class="sdc-chip">{html.escape(fmt_label)}</span>'
                f"{tier_pill}"
                "</div>"
                f'<span class="sdc-pct-pill" data-sdc-unit="{uid}" data-pct="0">0%</span>'
                "</div>"
                f'<a class="sdc-road-card-title" href="{html.escape(unit_href)}">{html.escape(u["title_ar"])}</a>'
                f'<span class="sdc-road-card-en">{html.escape(u["title_en"])}</span>'
                f'<div class="sdc-road-res">{"".join(res_links)}</div>'
                '<div class="sdc-step-row">'
                f'<button type="button" class="sdc-step-pill" data-sdc-unit="{uid}" data-step="read" aria-pressed="false">{step_labels[0]}</button>'
                f'<button type="button" class="sdc-step-pill" data-sdc-unit="{uid}" data-step="lab" aria-pressed="false">{step_labels[1]}</button>'
                f'<button type="button" class="sdc-step-pill" data-sdc-unit="{uid}" data-step="hw" aria-pressed="false">{step_labels[2]}</button>'
                "</div>"
                '<div class="sdc-road-card-foot">'
                '<div class="sdc-road-links">'
                f'<a class="sdc-mini-btn" href="{html.escape(unit_href)}">{open_label}</a>'
                f"{assign_btn}"
                f"{colab_btn}"
                "</div>"
                f'<button type="button" class="sdc-mini-btn" data-sdc-quick="{uid}" aria-pressed="false">☐ إكمال</button>'
                "</div>"
                "</div>"
                "</article>"
            )
            global_idx += 1

    unit_word = "وحدة" if total_units >= 11 else "وحدات"
    prereq_chip = (
        f'<span class="sdc-chip" dir="ltr">Prerequisites: {html.escape(prerequisites)}</span>'
        if prerequisites
        else f'<span class="sdc-chip">{total_units} {unit_word} تأسيسية مشتركة</span>'
    )

    shell_html = "\n".join(
        [
            f'<section class="sdc-road-shell" data-sdc-road-track="{html.escape(group_slug)}" data-sdc-road-total="{total_units}">',
            '<div class="sdc-road-hero">',
            '<div class="sdc-road-hero-grid">',
            '<div class="sdc-road-hero-info">',
            f'<span class="sdc-chip">{html.escape(badge_text)}</span>',
            f"<h1>{html.escape(title_ar)}</h1>",
            f'<span class="sdc-road-hero-en">{html.escape(title_en)}</span>',
            f'<p class="sdc-road-hero-desc">{html.escape(summary_ar)}</p>',
            '<div class="sdc-btn-row" style="justify-content:flex-start">',
            prereq_chip,
            f'<a class="sdc-btn sdc-btn-glass" href="{html.escape(pdf_rel)}">📄 نسخة PDF</a>',
            '<div class="sdc-view-switch" role="group" aria-label="تبديل العرض">',
            '<button type="button" class="sdc-view-btn is-active" data-view="road">🗺️ خريطة الطريق</button>',
            '<button type="button" class="sdc-view-btn" data-view="table">📋 الجدول التفصيلي</button>',
            "</div>",
            "</div>",
            "</div>",
            '<div class="sdc-road-hero-ringbox">',
            f'<div class="sdc-ring sdc-ring--lg" data-pct="0">{SVG_RING_TEMPLATE}<span class="sdc-ring-label">0%</span></div>',
            f'<span class="sdc-road-hero-count">0 / {total_units} مكتملة</span>',
            f'<div class="sdc-level-segs" style="width:150px">{segs_html}</div>',
            "</div>",
            "</div>",
            "</div>",
            '<div class="sdc-level-hud">',
            f'<div class="sdc-level-pills">{hud_pills}</div>',
            '<span class="sdc-chip">انقر على الدائرة أو خطوات المحطة لتسجيل الإنجاز</span>',
            "</div>",
            '<div class="sdc-road-stage">',
            '<svg class="sdc-road-svg" aria-hidden="true"></svg>',
            '<div class="sdc-road-nodes">',
            "\n".join(nodes_blocks),
            '<div class="sdc-finish-banner">',
            SVG_CHECKERED_FINISH,
            f'<span class="sdc-finish-text">خط النهاية — أنجزت 0 من أصل {total_units} محطة ومشروع</span>',
            "</div>",
            "</div>",
            "</div>",
            "</section>",
            '<div class="sdc-table-divider" aria-hidden="true"></div>',
        ]
    )
    return shell_html


def _wrap_station_zero_page(
    rewritten_md: str, data: dict[str, Any], ordered_units: list[dict[str, Any]], pdf_path: str
) -> str:
    """Wrap Station Zero index.md with interactive WideRoad shell and table toggle."""
    sz = data["station_zero"]
    sz_units = [u for u in ordered_units if u["kind"] == "sz"]
    groups: list[dict[str, Any]] = []
    for idx, grp in enumerate(sz["groups"], start=1):
        grp_items = [u for u in sz_units if u["level_slug"] == grp["id"]]
        short = grp["title_ar"].split("—")[0].strip()
        groups.append(
            {
                "slug": grp["id"],
                "badge": f"المجموعة {idx}",
                "short_title": short,
                "title_ar": f"{grp['title_ar']} — {grp['title_en']}",
                "items": grp_items,
            }
        )

    pdf_rel = posixpath.relpath(pdf_path, start="00-station-zero")
    shell = _render_vertical_road_shell(
        kind="sz",
        title_ar=sz["title_ar"],
        title_en=sz["title_en"],
        summary_ar=sz["description_ar"],
        badge_text="00 · محطة البداية المشتركة",
        group_slug="sz",
        prerequisites="",
        pdf_rel=pdf_rel,
        groups=groups,
    )
    return "\n".join(
        [
            "---",
            'title: "00 · محطة صفر"',
            "hide:",
            "  - toc",
            "---",
            "",
            shell,
            "",
            rewritten_md,
        ]
    )


def _wrap_track_page(
    tr: dict[str, Any], rewritten_md: str, ordered_units: list[dict[str, Any]], pdf_path: str
) -> str:
    """Wrap a Track index.md with interactive WideRoad shell and table toggle."""
    t_num = int(tr["number"])
    t_slug = tr["slug"]
    tr_units = [u for u in ordered_units if u["group_slug"] == t_slug]
    groups: list[dict[str, Any]] = []
    for lvl in tr["levels"]:
        lvl_items = [u for u in tr_units if u["level_slug"] == lvl["slug"]]
        groups.append(
            {
                "slug": lvl["slug"],
                "badge": f"المستوى {int(lvl['number'])}",
                "short_title": f"{int(lvl['number'])}. {lvl['title_ar']}",
                "title_ar": f"{lvl['title_ar']} ({lvl['title_en']})",
                "items": lvl_items,
            }
        )

    pdf_rel = posixpath.relpath(pdf_path, start=f"tracks/{t_slug}")
    shell = _render_vertical_road_shell(
        kind="track",
        title_ar=tr["title_ar"],
        title_en=tr["title_en"],
        summary_ar=tr["summary_ar"],
        badge_text=f"المسار {t_num:02d}",
        group_slug=t_slug,
        prerequisites=_prereq_display(tr),
        pdf_rel=pdf_rel,
        groups=groups,
    )
    return "\n".join(
        [
            "---",
            f'title: "{t_num:02d} · {tr["title_ar"]}"',
            "hide:",
            "  - toc",
            "---",
            "",
            shell,
            "",
            rewritten_md,
        ]
    )


def _render_landing_page(data: dict[str, Any], ordered_units: list[dict[str, Any]], pdf_path: str) -> str:
    """Build cinematic aurora landing page with horizontal WideRoad playground and spotlight grid."""
    tracks = data["tracks"]
    track_count = len(tracks)
    sz_groups = data["station_zero"]["groups"]
    sz_modules = [m for grp in sz_groups for m in grp["modules"]]
    sz_total = len(sz_modules)
    sz_colab = sum(1 for m in sz_modules if m["format"] == "colab_notebook")
    total_stations = sum(sum(len(lvl["stations"]) for lvl in t["levels"]) for t in tracks)
    total_projects = sum(1 for t in tracks for lvl in t["levels"] if lvl.get("project"))
    total_colab = sz_colab + sum(
        1 for t in tracks for lvl in t["levels"] for st in lvl["stations"] if st["format"] == "colab_notebook"
    )
    total_units = len(ordered_units)
    cat_counts = Counter(CATEGORY_MAP.get(int(tr["number"]), "apps") for tr in tracks)

    first_unit = ordered_units[0] if ordered_units else {"title_ar": "محطة صفر", "url": "00-station-zero/"}
    default_track = tracks[0] if tracks else {"number": 1, "slug": "01-ai-engineering", "title_ar": "هندسة الذكاء الاصطناعي"}

    payload_json = json.dumps(
        {
            "units": [
                {"id": u["id"], "title": f"{u['title_ar']} — {u['title_en']}", "url": u["url"]}
                for u in ordered_units
            ]
        },
        ensure_ascii=False,
    )

    road_catalog: dict[str, Any] = {}
    sz_units = [u for u in ordered_units if u["kind"] == "sz"]
    sz_word = "وحدة" if sz_total >= 11 else "وحدات"
    road_catalog["sz"] = {
        "title": f"00 · محطة صفر — المهارات المشتركة ({sz_total} {sz_word})",
        "url": "00-station-zero/",
        "items": [
            {
                "id": u["id"],
                "num": u["number"],
                "kind": u["kind"],
                "level": u["level_num"],
                "tier": u["quality_tier"],
                "title_ar": u["title_ar"],
                "url": u["url"],
                "colab": u["colab_url"],
            }
            for u in sz_units
        ],
    }
    for tr in tracks:
        t_num = int(tr["number"])
        t_slug = tr["slug"]
        t_units = [u for u in ordered_units if u["group_slug"] == t_slug]
        road_catalog[t_slug] = {
            "title": f"{t_num:02d} · {tr['title_ar']} ({tr['title_en']})",
            "url": f"tracks/{t_slug}/",
            "items": [
                {
                    "id": u["id"],
                    "num": u["number"],
                    "kind": u["kind"],
                    "level": u["level_num"],
                    "tier": u["quality_tier"],
                    "title_ar": u["title_ar"],
                    "url": u["url"],
                    "colab": u["colab_url"],
                }
                for u in t_units
            ],
        }
    catalog_json = json.dumps(road_catalog, ensure_ascii=False)

    hroad_tabs: list[str] = [
        '<button type="button" class="sdc-hroad-tab" data-hroad-track="sz">'
        f'<span class="sdc-ring sdc-ring--sm" data-sdc-tab-ring="sz" data-sdc-tab-total="{sz_total}" data-pct="0">{SVG_RING_TEMPLATE}</span>'
        "<span>00 · محطة صفر</span>"
        "</button>"
    ]
    for idx, tr in enumerate(tracks):
        t_num = int(tr["number"])
        t_slug = tr["slug"]
        t_total = sum(len(lvl["stations"]) + (1 if lvl.get("project") else 0) for lvl in tr["levels"])
        active_cls = " is-active" if idx == 0 else ""
        hroad_tabs.append(
            f'<button type="button" class="sdc-hroad-tab{active_cls}" data-hroad-track="{html.escape(t_slug)}">'
            f'<span class="sdc-ring sdc-ring--sm" data-sdc-tab-ring="{html.escape(t_slug)}" data-sdc-tab-total="{t_total}" data-pct="0">{SVG_RING_TEMPLATE}</span>'
            f'<span>{t_num:02d} · {html.escape(tr["title_ar"])}</span>'
            "</button>"
        )

    cards_html: list[str] = []
    for tr in tracks:
        t_num = int(tr["number"])
        t_slug = tr["slug"]
        cat = CATEGORY_MAP.get(t_num, "apps")
        st_count = sum(len(lvl["stations"]) for lvl in tr["levels"])
        pr_count = sum(1 for lvl in tr["levels"] if lvl.get("project"))
        colab_count = sum(1 for lvl in tr["levels"] for st in lvl["stations"] if st["format"] == "colab_notebook")
        total_tr_units = st_count + pr_count
        level_ids = [
            [f"{t_slug}/{st['slug']}" for st in lvl["stations"]]
            + ([f"{t_slug}/{lvl['project']['slug']}"] if lvl.get("project") else [])
            for lvl in tr["levels"]
        ]
        prereq_str = _prereq_display(tr)
        search_blob = f"{tr['title_ar']} {tr['title_en']} {tr['summary_ar']} {prereq_str}"
        level_segs_html = "".join(
            f'<div class="sdc-level-seg sdc-level-seg--{min(4, idx)}"><div class="sdc-level-seg-fill"></div></div>'
            for idx, _ in enumerate(tr["levels"], start=1)
        )
        cards_html.append(
            f'<article class="sdc-track-card" data-sdc-track="{html.escape(t_slug)}" '
            f'data-sdc-total="{total_tr_units}" data-sdc-category="{cat}" '
            f'data-sdc-levels="{html.escape(json.dumps(level_ids, ensure_ascii=False))}" '
            f'data-sdc-search="{html.escape(search_blob)}">'
            '<div class="sdc-track-head">'
            '<div class="sdc-track-title-wrap">'
            f'<span class="sdc-track-num">{t_num:02d}</span>'
            '<div class="sdc-track-titles">'
            f'<h3>{html.escape(tr["title_ar"])}</h3>'
            f'<span class="sdc-track-en">{html.escape(tr["title_en"])}</span>'
            "</div>"
            "</div>"
            f'<div class="sdc-ring" data-pct="0">{SVG_RING_TEMPLATE}<span class="sdc-ring-label">0%</span></div>'
            "</div>"
            f'<p class="sdc-track-summary">{html.escape(tr["summary_ar"])}</p>'
            '<div class="sdc-chip-row">'
            f'<span class="sdc-chip">{st_count} محطة</span>'
            f'<span class="sdc-chip">{colab_count} Colab</span>'
            f'<span class="sdc-chip">{pr_count} مشاريع</span>'
            f'<span class="sdc-chip">مكتمل: <strong class="sdc-card-prog-text">0 / {total_tr_units}</strong></span>'
            "</div>"
            f'<div class="sdc-level-segs">{level_segs_html}</div>'
            '<div class="sdc-track-foot">'
            f'<span class="sdc-prereq">Pre: {html.escape(prereq_str)}</span>'
            f'<a class="sdc-btn sdc-btn-outline" href="tracks/{t_slug}/">افتح خريطة المسار ⬅</a>'
            "</div>"
            "</article>"
        )

    hero_svg = (
        '<svg class="sdc-hero-road-svg" viewBox="0 0 460 130" aria-hidden="true">'
        "<defs>"
        '<linearGradient id="heroRoadGrad" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#2D936C"/>'
        '<stop offset="35%" stop-color="#1C6B53"/>'
        '<stop offset="70%" stop-color="#53B88C"/>'
        '<stop offset="100%" stop-color="#F5C451"/>'
        "</linearGradient>"
        "</defs>"
        '<path id="heroCurve" d="M 30 92 C 110 22, 165 22, 230 65 C 295 108, 355 108, 430 42" fill="none" stroke="url(#heroRoadGrad)" stroke-width="18" stroke-linecap="round"/>'
        '<path class="sdc-hero-road-dash" d="M 30 92 C 110 22, 165 22, 230 65 C 295 108, 355 108, 430 42" fill="none" stroke="rgba(255,255,255,0.8)" stroke-width="2" stroke-linecap="round"/>'
        '<circle cx="30" cy="92" r="9" fill="#0B2E26" stroke="#B8F27C" stroke-width="2.5"/>'
        '<circle cx="132" cy="40" r="8" fill="#0B2E26" stroke="#86D957" stroke-width="2.5"/>'
        '<circle cx="230" cy="65" r="8" fill="#0B2E26" stroke="#53B88C" stroke-width="2.5"/>'
        '<circle cx="332" cy="88" r="8" fill="#0B2E26" stroke="#B8F27C" stroke-width="2.5"/>'
        '<circle cx="430" cy="42" r="10" fill="#F5C451" stroke="#FFFFFF" stroke-width="2.5"/>'
        '<circle r="5" fill="#B8F27C">'
        '<animateMotion dur="5.5s" repeatCount="indefinite" path="M 30 92 C 110 22, 165 22, 230 65 C 295 108, 355 108, 430 42" />'
        "</circle>"
        "</svg>"
    )

    play_svg = '<svg class="sdc-svg-icon" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg>'
    map_svg = '<svg class="sdc-svg-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><path d="M9 18l-6 3V6l6-3 6 3 6-3v15l-6 3-6-3z"/></svg>'
    pdf_svg = '<svg class="sdc-svg-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>'

    return "\n".join(
        [
            "---",
            "title: الرئيسية",
            "hide:",
            "  - navigation",
            "  - toc",
            "---",
            "",
            f'<section class="sdc-hero" data-sdc-sz-total="{sz_total}">',
            '<div class="sdc-hero-inner">',
            '<div class="sdc-hero-logo-badge">',
            '<img src="assets/sdc-logo-white.png" alt="شعار المجتمع السعودي للمطورين SDC" />',
            "<span>المجتمع السعودي للمطورين (SDC) — لجنة الذكاء الاصطناعي</span>",
            "</div>",
            "<h1>خريطة طريق الذكاء الاصطناعي التفاعلية</h1>",
            f'<p class="sdc-hero-sub">مسار هندسي عربي متدرّج من الأساسيات المشتركة حتى أنظمة الإنتاج والوكلاء: شرح عميق، دفاتر Google Colab، فيديوهات YouTube منتقاة، و{total_projects} مشروع تخرّج مع متتبع تقدّم فوري.</p>',
            '<div class="sdc-btn-row">',
            f'<a class="sdc-btn sdc-btn-primary" id="sdc-continue-btn" href="00-station-zero/">{play_svg}<span>ابدأ رحلتك الآن</span></a>',
            f'<a class="sdc-btn sdc-btn-glass" href="#جدول-المسارات-الثمانية">{map_svg}<span>استكشف المسارات الـ {track_count}</span></a>',
            f'<a class="sdc-btn sdc-btn-glass" href="{html.escape(pdf_path)}">{pdf_svg}<span>الخريطة الكاملة PDF</span></a>',
            "</div>",
            '<div class="sdc-hero-stage">',
            '<div class="sdc-hero-stage-grid">',
            '<div class="sdc-hud-chip">',
            f'<div class="sdc-ring" id="sdc-hero-ring" data-pct="0">{SVG_RING_TEMPLATE}<span class="sdc-ring-label">0%</span></div>',
            f'<div><span class="sdc-hud-chip-title">إنجازك الشخصي</span><span class="sdc-hud-chip-val" id="sdc-hero-ratio">0 / {total_units} وحدة</span></div>',
            "</div>",
            f'<div class="sdc-hero-road-svg-wrap">{hero_svg}</div>',
            '<div class="sdc-hud-chip sdc-hud-chip--alt">',
            f'<div style="flex:1"><span class="sdc-hud-chip-title">المحطة التالية</span><span class="sdc-hud-chip-val" id="sdc-hero-next-title">{html.escape(first_unit["title_ar"])}</span><a class="sdc-hud-next-link" id="sdc-hero-next-link" href="{html.escape(first_unit["url"])}">انتقال مباشر ⬅</a></div>',
            "</div>",
            "</div>",
            '<div class="sdc-hero-dock">',
            '<a class="sdc-dock-pill" href="00-station-zero/">🧭 محطة صفر</a>',
            '<a class="sdc-dock-pill" href="#sdc-road-playground">🛣️ المعاينة التفاعلية</a>',
            '<a class="sdc-dock-pill" href="PROGRESS-TRACKER/">✅ متتبع التقدّم</a>',
            '<a class="sdc-dock-pill" href="CERTIFICATIONS/">🎓 الشهادات</a>',
            '<a class="sdc-dock-pill" href="YOUTUBE-PLAYLISTS/">🎥 فيديوهات YouTube</a>',
            "</div>",
            "</div>",
            "</div>",
            "</section>",
            "",
            '<section class="sdc-stats">',
            f'<div class="sdc-stat-card"><span class="sdc-stat-val">{track_count}</span><span class="sdc-stat-lbl">مسارات هندسية متخصصة</span></div>',
            f'<div class="sdc-stat-card"><span class="sdc-stat-val">{sz_total + total_stations}</span><span class="sdc-stat-lbl">وحدة ومحطة تفاعلية</span></div>',
            f'<div class="sdc-stat-card"><span class="sdc-stat-val">{total_colab}</span><span class="sdc-stat-lbl">دفتر Google Colab جاهز</span></div>',
            f'<div class="sdc-stat-card"><span class="sdc-stat-val">{total_projects}</span><span class="sdc-stat-lbl">مشروع تخرّج وشهادة موثّقة</span></div>',
            "</section>",
            "",
            "## معاينة المسار التفاعلي (WideRoad) { #sdc-road-playground .sdc-section-heading }",
            "",
            f'<section class="sdc-hroad-shell" data-sdc-default-track="{html.escape(default_track["slug"])}">',
            f'<div class="sdc-hroad-tabs">{"".join(hroad_tabs)}</div>',
            '<div class="sdc-hroad-toolbar">',
            '<div class="sdc-hroad-meta">',
            f'<span class="sdc-hroad-title">{int(default_track["number"]):02d} · {html.escape(default_track["title_ar"])}</span>',
            f'<a class="sdc-btn sdc-btn-outline sdc-hroad-open-full" href="tracks/{html.escape(default_track["slug"])}/">افتح المسار الكامل (WideRoad) ⬅</a>',
            "</div>",
            '<div class="sdc-hroad-scroll-btns">',
            '<span class="sdc-chip">اسحب المسار يميناً ويساراً أو استخدم الأسهم</span>',
            '<button type="button" class="sdc-icon-btn" data-hglide="-380" aria-label="تحريك لليسار">◀</button>',
            '<button type="button" class="sdc-icon-btn" data-hglide="380" aria-label="تحريك لليمين">▶</button>',
            "</div>",
            "</div>",
            '<div class="sdc-hroad-viewport" dir="ltr"><div class="sdc-hroad-canvas"></div></div>',
            "</section>",
            "",
            "## جدول المسارات الثمانية { #جدول-المسارات-الثمانية .sdc-section-heading }",
            "",
            '<div class="sdc-filter-bar">',
            '<div class="sdc-pill-group" role="group" aria-label="تصفية المسارات">',
            f'<button type="button" class="sdc-pill is-active" data-filter="all">جميع المسارات ({track_count})</button>',
            f'<button type="button" class="sdc-pill" data-filter="apps">التطبيقات والوكلاء ({cat_counts["apps"]})</button>',
            f'<button type="button" class="sdc-pill" data-filter="ml-data">تعلّم الآلة والبيانات ({cat_counts["ml-data"]})</button>',
            f'<button type="button" class="sdc-pill" data-filter="dl-cv">التعلّم العميق والرؤية ({cat_counts["dl-cv"]})</button>',
            f'<button type="button" class="sdc-pill" data-filter="mlops">الإنتاج وMLOps ({cat_counts["mlops"]})</button>',
            "</div>",
            '<input type="search" id="sdc-landing-search" class="sdc-search-input" placeholder="ابحث عن مسار أو مهارة (مثلاً: RAG، PyTorch، MLOps)..." aria-label="بحث في المسارات" />',
            "</div>",
            "",
            '<section class="sdc-track-grid">',
            "\n".join(cards_html),
            "</section>",
            "",
            "## كيف تتعلّم عبر الخريطة؟ { .sdc-section-heading }",
            "",
            '<section class="sdc-loop">',
            '<div class="sdc-loop-step"><span class="sdc-loop-num">1</span><div class="sdc-loop-title">اقرأ الشرح المركّز</div><div class="sdc-loop-desc">افهم الفكرة المعمارية، المعادلات، ومخطط التدفق باللغة العربية والمصطلح الهندسي الدقيق.</div></div>',
            '<div class="sdc-loop-step"><span class="sdc-loop-num">2</span><div class="sdc-loop-title">طبّق في Colab</div><div class="sdc-loop-desc">افتح الدفتر التفاعلي مباشرة بنقرة واحدة وشاهد الشرح العربي والنتائج الحية.</div></div>',
            '<div class="sdc-loop-step"><span class="sdc-loop-num">3</span><div class="sdc-loop-title">تدرّج حتى 100%</div><div class="sdc-loop-desc">علّم خطواتك داخل كل محطة (شرح · تطبيق · واجب) لترتفع دائرة الإنجاز فوراً.</div></div>',
            '<div class="sdc-loop-step"><span class="sdc-loop-num">4</span><div class="sdc-loop-title">ابنِ مشروع المستوى</div><div class="sdc-loop-desc">اختم كل مستوى بمشروع عملي حقيقي يجهّزك للشهادات المعتمدة وسوق العمل.</div></div>',
            "</section>",
            "",
            "## بوابات وأدلة مساعدة { .sdc-section-heading }",
            "",
            '<section class="sdc-quick-grid">',
            '<a class="sdc-quick-card" href="START-HERE/"><span class="sdc-quick-title">🚀 دليل البداية السريع</span><span class="sdc-quick-desc">كيف تختار مسارك الأول وكيف تشغّل دفاتر Colab أو تعمل محلياً.</span></a>',
            f'<a class="sdc-quick-card" href="PROGRESS-TRACKER/"><span class="sdc-quick-title">✅ متتبع التقدّم التفاعلي</span><span class="sdc-quick-desc">تابع إنجازك في {total_units} وحدة ومشروع مع إمكانية التصدير والاستيراد بصيغة JSON.</span></a>',
            f'<a class="sdc-quick-card" href="CERTIFICATIONS/"><span class="sdc-quick-title">🎓 دليل الشهادات الاحترافية</span><span class="sdc-quick-desc">{total_projects} شهادة معتمدة موزعة على كل مستوى من AWS وAzure وGoogle وGitHub.</span></a>',
            '<a class="sdc-quick-card" href="YOUTUBE-PLAYLISTS/"><span class="sdc-quick-title">🎥 مكتبة فيديوهات YouTube</span><span class="sdc-quick-desc">مراجع مرئية عربية وإنجليزية منتقاة ومرتبطة بكل وحدة ومحطة.</span></a>',
            f'<a class="sdc-quick-card" href="{html.escape(pdf_path)}"><span class="sdc-quick-title">📄 الخريطة البصرية (PDF)</span><span class="sdc-quick-desc">النسخة الرسمية الكاملة لخريطة لجنة الذكاء الاصطناعي في SDC.</span></a>',
            '<a class="sdc-quick-card" href="CONTRIBUTING/"><span class="sdc-quick-title">🤝 المساهمة في المنهج</span><span class="sdc-quick-desc">دليل المساهمين والمراجعين لتطوير الشروح والأمثلة والروابط.</span></a>',
            "</section>",
            "",
            f'<script type="application/json" id="sdc-curriculum-data">{payload_json}</script>',
            f'<script type="application/json" id="sdc-road-catalog">{catalog_json}</script>',
            "",
        ]
    )


def _render_tracker_page(data: dict[str, Any], ordered_units: list[dict[str, Any]]) -> str:
    """Build interactive localStorage-backed PROGRESS-TRACKER.md rendered at /PROGRESS-TRACKER/."""
    sz_units = [u for u in ordered_units if u["kind"] == "sz"]
    total_all = len(ordered_units)
    total_sz = len(sz_units)
    total_st = sum(1 for u in ordered_units if u["kind"] == "station")
    total_pr = sum(1 for u in ordered_units if u["kind"] == "project")
    tracks = data["tracks"]
    valid_ids = [u["id"] for u in ordered_units]

    mini_cards: list[str] = [
        '<button type="button" class="sdc-tracker-mini" data-track-jump="sz">'
        f'<div class="sdc-tracker-mini-top"><span>🧭 محطة صفر</span><span class="sdc-mini-val">0 / {total_sz}</span></div>'
        '<div class="sdc-progress-track"><div class="sdc-progress-fill"></div></div>'
        "</button>"
    ]
    select_options: list[str] = [
        '<option value="all">كل الأقسام والمسارات</option>',
        f'<option value="sz">00 — محطة صفر ({total_sz})</option>',
    ]

    for tr in tracks:
        t_num = int(tr["number"])
        t_slug = tr["slug"]
        t_total = sum(len(lvl["stations"]) + (1 if lvl.get("project") else 0) for lvl in tr["levels"])
        mini_cards.append(
            f'<button type="button" class="sdc-tracker-mini" data-track-jump="{html.escape(t_slug)}">'
            f'<div class="sdc-tracker-mini-top"><span>{t_num:02d} · {html.escape(tr["title_ar"])}</span><span class="sdc-mini-val">0 / {t_total}</span></div>'
            '<div class="sdc-progress-track"><div class="sdc-progress-fill"></div></div>'
            "</button>"
        )
        select_options.append(
            f'<option value="{html.escape(t_slug)}">{t_num:02d} — {html.escape(tr["title_ar"])} ({t_total})</option>'
        )

    def _unit_row_html(unit: dict[str, Any], badge_prefix: str) -> str:
        uid = unit["id"]
        kind = unit["kind"]
        fmt = unit["format"]
        fmt_label = FORMAT_LABELS.get(fmt, fmt)
        pill_cls = "sdc-fmt-pill is-project" if kind == "project" else "sdc-fmt-pill"
        tier_pill = _tier_pill_html(unit["quality_tier"])
        colab_html = (
            f'<a class="sdc-colab-pill" href="{html.escape(unit["colab_url"])}" target="_blank" rel="noopener">Open in Colab</a>'
            if unit["colab_url"]
            else ""
        )
        search_txt = f"{badge_prefix} {unit['title_ar']} {unit['title_en']} {fmt_label}"
        return (
            f'<div class="sdc-unit-row" data-sdc-unit="{html.escape(uid)}" data-sdc-kind="{kind}" data-sdc-search="{html.escape(search_txt)}">'
            '<label class="sdc-unit-main">'
            f'<input type="checkbox" class="sdc-check" aria-label="{html.escape(unit["title_ar"])}" />'
            f'<a class="sdc-unit-link" href="../{html.escape(unit["url"])}">{html.escape(badge_prefix)} · {html.escape(unit["title_ar"])} — <span dir="ltr">{html.escape(unit["title_en"])}</span></a>'
            "</label>"
            '<div class="sdc-unit-right">'
            f"{tier_pill}"
            f'<span class="sdc-pct-pill" data-sdc-unit="{html.escape(uid)}" data-pct="0">0%</span>'
            f'<span class="{pill_cls}">{html.escape(fmt_label)}</span>'
            f"{colab_html}"
            '<span class="sdc-done-date"></span>'
            "</div>"
            "</div>"
        )

    accordions: list[str] = []
    sz_rows = "\n".join(_unit_row_html(u, f"وحدة {_format_unit_num(u['number'])}") for u in sz_units)
    accordions.append(
        '<details class="sdc-acc" data-sdc-group="sz" open>'
        f'<summary><span>🧭 محطة صفر — المهارات الأساسية المشتركة (Station Zero)</span><span class="sdc-acc-count">0 / {total_sz} (0%)</span></summary>'
        '<div class="sdc-acc-body">'
        '<div class="sdc-level-box">'
        '<div class="sdc-level-head">'
        '<span class="sdc-level-title">جميع وحدات محطة صفر</span>'
        f'<div class="sdc-level-actions"><span class="sdc-level-count">0 / {total_sz}</span><button type="button" class="sdc-level-toggle">تحديد المستوى</button></div>'
        "</div>"
        f'<div class="sdc-unit-list">{sz_rows}</div>'
        "</div></div></details>"
    )

    for tr in tracks:
        t_num = int(tr["number"])
        t_slug = tr["slug"]
        tr_total = sum(len(lvl["stations"]) + (1 if lvl.get("project") else 0) for lvl in tr["levels"])
        level_blocks: list[str] = []
        for lvl in tr["levels"]:
            lvl_units = [
                u for u in ordered_units if u["group_slug"] == t_slug and u.get("level_slug") == lvl["slug"]
            ]
            rows_html = []
            for u in lvl_units:
                prefix = f"مشروع {int(lvl['number'])}" if u["kind"] == "project" else f"محطة {_format_unit_num(u['number'])}"
                rows_html.append(_unit_row_html(u, prefix))
            level_blocks.append(
                '<div class="sdc-level-box">'
                '<div class="sdc-level-head">'
                f'<span class="sdc-level-title">المستوى {int(lvl["number"])} — {html.escape(lvl["title_ar"])} ({html.escape(lvl["title_en"])})</span>'
                f'<div class="sdc-level-actions"><span class="sdc-level-count">0 / {len(lvl_units)}</span><button type="button" class="sdc-level-toggle">تحديد المستوى</button></div>'
                "</div>"
                f'<div class="sdc-unit-list">{"".join(rows_html)}</div>'
                "</div>"
            )
        accordions.append(
            f'<details class="sdc-acc" data-sdc-group="{html.escape(t_slug)}">'
            f'<summary><span>{t_num:02d} · {html.escape(tr["title_ar"])} ({html.escape(tr["title_en"])})</span><span class="sdc-acc-count">0 / {tr_total} (0%)</span></summary>'
            f'<div class="sdc-acc-body">{"".join(level_blocks)}</div>'
            "</details>"
        )

    return "\n".join(
        [
            "---",
            "title: متتبع التقدّم التفاعلي",
            "hide:",
            "  - toc",
            "---",
            "",
            "# متتبع التقدّم الشخصي التفاعلي — SDC AI Roadmap",
            "",
            f"يُحفَظ تقدّمك محلياً في متصفحك تلقائياً (`localStorage`) عبر جميع الوحدات الـ **{total_all}** مع دعم التقدّم الجزئي لكل محطة (`0% → 33% → 67% → 100%`) وإمكانية **تصدير** سجلّك أو **استيراده** بصيغة `JSON`.",
            "",
            '<section class="sdc-tracker">',
            '<div class="sdc-kpi-grid">',
            f'<div class="sdc-kpi-card"><div class="sdc-kpi-head"><div><span class="sdc-kpi-title">الإنجاز الكلي</span><div class="sdc-kpi-val" id="sdc-kpi-all-val">0 / {total_all}</div></div><div class="sdc-ring" id="sdc-kpi-all-ring" data-pct="0">' + SVG_RING_TEMPLATE + '<span class="sdc-ring-label">0%</span></div></div><div class="sdc-progress-track"><div class="sdc-progress-fill" id="sdc-kpi-all-fill"></div></div></div>',
            f'<div class="sdc-kpi-card"><div class="sdc-kpi-head"><div><span class="sdc-kpi-title">محطة صفر</span><div class="sdc-kpi-val" id="sdc-kpi-sz-val">0 / {total_sz}</div></div><div class="sdc-ring" id="sdc-kpi-sz-ring" data-pct="0">' + SVG_RING_TEMPLATE + '<span class="sdc-ring-label">0%</span></div></div><div class="sdc-progress-track"><div class="sdc-progress-fill" id="sdc-kpi-sz-fill"></div></div></div>',
            f'<div class="sdc-kpi-card"><div class="sdc-kpi-head"><div><span class="sdc-kpi-title">المحطات التخصصية</span><div class="sdc-kpi-val" id="sdc-kpi-st-val">0 / {total_st}</div></div><div class="sdc-ring" id="sdc-kpi-st-ring" data-pct="0">' + SVG_RING_TEMPLATE + '<span class="sdc-ring-label">0%</span></div></div><div class="sdc-progress-track"><div class="sdc-progress-fill" id="sdc-kpi-st-fill"></div></div></div>',
            f'<div class="sdc-kpi-card"><div class="sdc-kpi-head"><div><span class="sdc-kpi-title">مشاريع المستويات</span><div class="sdc-kpi-val" id="sdc-kpi-pr-val">0 / {total_pr}</div></div><div class="sdc-ring" id="sdc-kpi-pr-ring" data-pct="0">' + SVG_RING_TEMPLATE + '<span class="sdc-ring-label">0%</span></div></div><div class="sdc-progress-track"><div class="sdc-progress-fill" id="sdc-kpi-pr-fill"></div></div></div>',
            "</div>",
            f'<div class="sdc-tracker-tracks">{"".join(mini_cards)}</div>',
            '<div class="sdc-tracker-toolbar">',
            '<div class="sdc-toolbar-controls">',
            '<button type="button" class="sdc-pill is-active" data-status="all">الكل</button>',
            '<button type="button" class="sdc-pill" data-status="todo">المتبقي</button>',
            '<button type="button" class="sdc-pill" data-status="done">المكتمل</button>',
            f'<select id="sdc-tracker-track-filter" class="sdc-select" aria-label="اختر المسار">{"".join(select_options)}</select>',
            '<input type="search" id="sdc-tracker-search" class="sdc-search-input" placeholder="تصفية بالاسم أو الكلمة المفتاحية..." aria-label="بحث في الوحدات" />',
            "</div>",
            '<div class="sdc-toolbar-controls">',
            '<button type="button" class="sdc-btn sdc-btn-outline" id="sdc-export-json">⬇ تصدير JSON</button>',
            '<label class="sdc-btn sdc-btn-outline" for="sdc-import-json">⬆ استيراد JSON<input type="file" id="sdc-import-json" class="sdc-file-input" accept=".json,application/json" /></label>',
            '<button type="button" class="sdc-btn sdc-btn-outline" id="sdc-reset-progress">🗑 تصفير</button>',
            "</div>",
            "</div>",
            "\n".join(accordions),
            f'<script type="application/json" id="sdc-tracker-ids">{json.dumps(valid_ids, ensure_ascii=False)}</script>',
            "</section>",
            "",
            f"> إذا أردت متابعة نسخة الـ Markdown الثابتة داخل المستودع راجع [`PROGRESS-TRACKER.md` على GitHub]({data['repo']['github_url']}/blob/{data['repo']['branch']}/PROGRESS-TRACKER.md).",
            "",
        ]
    )


def _append_extra_unit_docs(
    unit_dir_prefix: str, children: list[Any], extra_md_files: set[str], registered: set[str]
) -> None:
    """Dynamically register any extra staged .md files inside a unit (e.g. examples/*.md, starter/*.md)."""
    prefix = unit_dir_prefix.rstrip("/") + "/"
    extras = sorted(
        f for f in extra_md_files if f.startswith(prefix) and f not in registered
    )
    for staged_rel in extras:
        sub_rel = staged_rel[len(prefix) :]
        label = KNOWN_EXTRA_DOC_LABELS.get(sub_rel)
        if not label:
            stem = Path(sub_rel).stem
            if stem == "index":
                stem = Path(sub_rel).parent.name
            label = f"ملحق: {stem.replace('_', ' ').replace('-', ' ')}"
        children.append({label: staged_rel})
        registered.add(staged_rel)


def _build_nav_tree(data: dict[str, Any], extra_md_files: set[str]) -> list[Any]:
    """Build complete MkDocs navigation tree from curriculum.yaml with dynamic extra-doc discovery."""
    sz_nav: list[Any] = ["00-station-zero/index.md"]
    for grp in data["station_zero"]["groups"]:
        for mod in grp["modules"]:
            slug = mod["slug"]
            base_dir = f"00-station-zero/{slug}"
            registered = {f"{base_dir}/index.md", f"{base_dir}/assignment.md"}
            children: list[Any] = [
                f"{base_dir}/index.md",
                {f"الواجب — {mod['title_ar']}": f"{base_dir}/assignment.md"},
            ]
            _append_extra_unit_docs(base_dir, children, extra_md_files, registered)
            sz_nav.append({f"{_format_unit_num(mod['number'])} · {mod['title_ar']}": children})

    tracks_nav: list[Any] = []
    for tr in data["tracks"]:
        tr_slug = tr["slug"]
        tr_items: list[Any] = [f"tracks/{tr_slug}/index.md"]
        for lvl in tr["levels"]:
            lvl_slug = lvl["slug"]
            lvl_items: list[Any] = [f"tracks/{tr_slug}/{lvl_slug}/index.md"]
            for st in lvl["stations"]:
                st_slug = st["slug"]
                st_dir = f"tracks/{tr_slug}/{lvl_slug}/{st_slug}"
                registered = {f"{st_dir}/index.md", f"{st_dir}/assignment.md"}
                st_children: list[Any] = [f"{st_dir}/index.md"]
                if f"{st_dir}/worksheet.md" in extra_md_files:
                    st_children.append({f"ورقة العمل — {st['title_ar']}": f"{st_dir}/worksheet.md"})
                    registered.add(f"{st_dir}/worksheet.md")
                st_children.append({f"الواجب — {st['title_ar']}": f"{st_dir}/assignment.md"})
                _append_extra_unit_docs(st_dir, st_children, extra_md_files, registered)
                lvl_items.append({f"{_format_unit_num(st['number'])} · {st['title_ar']}": st_children})

            pr = lvl.get("project")
            if pr:
                pr_dir = f"tracks/{tr_slug}/{lvl_slug}/{pr['slug']}"
                registered = {f"{pr_dir}/index.md"}
                pr_children: list[Any] = [f"{pr_dir}/index.md"]
                if f"{pr_dir}/starter/index.md" in extra_md_files:
                    pr_children.append({KNOWN_EXTRA_DOC_LABELS["starter/index.md"]: f"{pr_dir}/starter/index.md"})
                    registered.add(f"{pr_dir}/starter/index.md")
                _append_extra_unit_docs(pr_dir, pr_children, extra_md_files, registered)
                lvl_items.append({f"مشروع المستوى · {pr['title_ar']}": pr_children})

            tr_items.append({f"المستوى {int(lvl['number'])} — {lvl['title_ar']}": lvl_items})
        tracks_nav.append({f"{int(tr['number']):02d} · {tr['title_ar']}": tr_items})

    nav: list[Any] = [
        {"الرئيسية": "index.md"},
        {"ابدأ هنا": "START-HERE.md"},
        {"محطة صفر": sz_nav},
        {"المسارات التخصصية": tracks_nav},
        {"متتبع التقدّم": "PROGRESS-TRACKER.md"},
        {"الشهادات": "CERTIFICATIONS.md"},
        {"فيديوهات YouTube": "YOUTUBE-PLAYLISTS.md"},
    ]
    if "BOOKS.md" in extra_md_files:
        nav.append({"مكتبة الكتب": "BOOKS.md"})
    nav.append(
        {
            "المساهمة والسياسات": [
                {"دليل المساهمة": "CONTRIBUTING.md"},
                {"ميثاق السلوك": "CODE_OF_CONDUCT.md"},
            ]
        }
    )
    return nav


def _render_mkdocs_yml(
    config_path: Path,
    docs_dir: Path,
    overrides_dir: Path,
    data: dict[str, Any],
    nav_tree: list[Any],
) -> str:
    """Render MkDocs Material configuration with dynamic site_description, Dark-first palette, RTL, and WideRoad JS."""
    cfg_dir = config_path.resolve().parent
    docs_rel = posixpath.relpath(docs_dir.resolve().as_posix(), start=cfg_dir.as_posix())
    overrides_rel = posixpath.relpath(overrides_dir.resolve().as_posix(), start=cfg_dir.as_posix())
    nav_yaml = yaml.safe_dump({"nav": nav_tree}, sort_keys=False, allow_unicode=True)

    tracks = data["tracks"]
    sz_modules = [m for grp in data["station_zero"]["groups"] for m in grp["modules"]]
    total_stations = sum(len(lvl["stations"]) for t in tracks for lvl in t["levels"])
    total_learning = len(sz_modules) + total_stations
    total_colab = sum(1 for m in sz_modules if m["format"] == "colab_notebook") + sum(
        1 for t in tracks for lvl in t["levels"] for st in lvl["stations"] if st["format"] == "colab_notebook"
    )
    total_projects = sum(1 for t in tracks for lvl in t["levels"] if lvl.get("project"))

    site_desc = (
        f"خريطة طريق الذكاء الاصطناعي التطبيقية المفتوحة من المجتمع السعودي للمطورين: "
        f"{len(tracks)} مسارات، {total_learning} وحدة، {total_colab} دفتراً تفاعلياً، و{total_projects} مشروعاً"
    )

    header = f"""site_name: "خريطة طريق الذكاء الاصطناعي — SDC"
site_description: "{site_desc}"
site_url: "https://sdc-saudi.github.io/ai-roadmap/"
repo_name: "sdc-saudi/ai-roadmap"
repo_url: "{data['repo']['github_url']}"
docs_dir: "{docs_rel}"
use_directory_urls: true
copyright: "المجتمع السعودي للمطورين (SDC) — لجنة الذكاء الاصطناعي · MIT / CC-BY-SA 4.0"

theme:
  name: material
  language: ar
  direction: rtl
  custom_dir: "{overrides_rel}"
  logo: assets/sdc-logo-white.png
  favicon: assets/sdc-logo-green.png
  font:
    text: IBM Plex Sans Arabic
    code: JetBrains Mono
  palette:
    - media: "(prefers-color-scheme: dark)"
      scheme: slate
      primary: custom
      accent: custom
      toggle:
        icon: material/brightness-4
        name: التبديل إلى الوضع الفاتح
    - media: "(prefers-color-scheme: light)"
      scheme: default
      primary: custom
      accent: custom
      toggle:
        icon: material/brightness-7
        name: التبديل إلى الوضع الداكن
  features:
    - navigation.instant
    - navigation.tracking
    - navigation.tabs
    - navigation.tabs.sticky
    - navigation.indexes
    - navigation.top
    - navigation.footer
    - navigation.path
    - search.suggest
    - search.highlight
    - search.share
    - content.code.copy
    - toc.follow

plugins:
  - search:
      lang:
        - ar
        - en

markdown_extensions:
  - attr_list
  - tables
  - admonition
  - footnotes
  - toc:
      permalink: true
  - pymdownx.highlight:
      anchor_linenums: true
  - pymdownx.inlinehilite
  - pymdownx.details
  - pymdownx.tasklist:
      custom_checkbox: true
  - pymdownx.arithmatex:
      generic: true
  - pymdownx.superfences:
      custom_fences:
        - name: mermaid
          class: mermaid
          format: !!python/name:pymdownx.superfences.fence_code_format

extra_css:
  - stylesheets/sdc.css
  - https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css

extra_javascript:
  - https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js
  - https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js
  - javascripts/katex-init.js
  - javascripts/sdc-progress.js
  - javascripts/sdc-road.js

"""
    return header + nav_yaml


def _iter_nav_paths(node: Any) -> list[str]:
    """Flatten file paths inside generated nav tree."""
    out: list[str] = []
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, list):
        for item in node:
            out.extend(_iter_nav_paths(item))
    elif isinstance(node, dict):
        for val in node.values():
            out.extend(_iter_nav_paths(val))
    return out


def verify_staged_site(
    out_docs: Path,
    nav_tree: list[Any],
    ordered_units: list[dict[str, Any]],
    expected_catalog_count: int,
) -> list[str]:
    """Verify nav completeness, link resolution, anchors, WideRoad shells, JSON catalogs, and all units."""
    errors: list[str] = []

    nav_paths = _iter_nav_paths(nav_tree)
    for rel in nav_paths:
        if not (out_docs / rel).is_file():
            errors.append(f"nav target missing in staged docs: {rel}")

    staged_mds = {p.relative_to(out_docs).as_posix() for p in out_docs.rglob("*.md")}
    omitted_from_nav = sorted(staged_mds - set(nav_paths))
    if omitted_from_nav:
        errors.append(f"Staged pages omitted from nav ({len(omitted_from_nav)}): {omitted_from_nav[:5]}")

    staged_all = {p.relative_to(out_docs).as_posix() for p in out_docs.rglob("*") if p.is_file()}
    valid_url_dirs = {_url_for_staged_md(md) for md in staged_mds}

    if "index.md" not in staged_mds:
        errors.append("Missing generated index.md")
    else:
        idx_text = (out_docs / "index.md").read_text(encoding="utf-8")
        if "#جدول-المسارات-الثمانية" not in idx_text:
            errors.append("index.md missing #جدول-المسارات-الثمانية anchor attribute")

        m_curr = re.search(r'<script type="application/json" id="sdc-curriculum-data">(.*?)</script>', idx_text)
        if not m_curr:
            errors.append("index.md missing #sdc-curriculum-data JSON script")
        else:
            curr_obj = json.loads(m_curr.group(1))
            for u in curr_obj.get("units", []):
                if u.get("url") not in valid_url_dirs:
                    errors.append(f"index.md #sdc-curriculum-data invalid url: {u.get('url')}")

        m_cat = re.search(r'<script type="application/json" id="sdc-road-catalog">(.*?)</script>', idx_text)
        if not m_cat:
            errors.append("index.md missing #sdc-road-catalog JSON script")
        else:
            cat_obj = json.loads(m_cat.group(1))
            if len(cat_obj) != expected_catalog_count:
                errors.append(
                    f"Expected {expected_catalog_count} tracks in #sdc-road-catalog, found {len(cat_obj)}"
                )
            for slug, tr_obj in cat_obj.items():
                if tr_obj.get("url") not in valid_url_dirs:
                    errors.append(f"#sdc-road-catalog invalid track url ({slug}): {tr_obj.get('url')}")
                for item in tr_obj.get("items", []):
                    if item.get("url") not in valid_url_dirs:
                        errors.append(f"#sdc-road-catalog invalid item url ({item.get('id')}): {item.get('url')}")

    tracker_path = out_docs / "PROGRESS-TRACKER.md"
    if not tracker_path.is_file():
        errors.append("Missing generated PROGRESS-TRACKER.md")
    else:
        tr_text = tracker_path.read_text(encoding="utf-8")
        cb_count = tr_text.count('class="sdc-check"')
        if cb_count != len(ordered_units):
            errors.append(f"PROGRESS-TRACKER.md expected {len(ordered_units)} checkboxes, found {cb_count}")

    expected_road_pages = {"00-station-zero/index.md"} | {
        f"tracks/{u['group_slug']}/index.md" for u in ordered_units if u["group_slug"] != "sz"
    }
    for rp in sorted(expected_road_pages):
        rp_txt = (out_docs / rp).read_text(encoding="utf-8")
        for marker in ("sdc-road-shell", "sdc-road-stage", "sdc-finish-banner", "sdc-table-divider"):
            if marker not in rp_txt:
                errors.append(f"{rp}: missing WideRoad marker '{marker}'")

    unit_bars_found: set[str] = set()
    for md_path in sorted(out_docs.rglob("*.md")):
        rel = md_path.relative_to(out_docs).as_posix()
        txt = md_path.read_text(encoding="utf-8")
        if "Saudi-Developers-Community" in txt:
            errors.append(f"{rel}: stale Saudi-Developers-Community reference found")

        for m in re.finditer(r'class="sdc-unit-bar"[^>]*data-sdc-unit="([^"]+)"', txt):
            unit_bars_found.add(m.group(1))

        chunks = FENCE_CHUNK_RE.split(txt)
        is_generated_html_page = rel in {"index.md", "PROGRESS-TRACKER.md"}
        for idx, part in enumerate(chunks):
            if idx % 2 == 1:
                continue
            for m in NON_FENCE_TOKEN_RE.finditer(part):
                if m.group(4) is not None:
                    continue
                if m.group(1) is not None:
                    raw_target = m.group(2).strip()
                    if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                        continue
                    base = unquote(raw_target.split("#", 1)[0])
                    if not base:
                        continue
                    norm = posixpath.normpath(posixpath.join(posixpath.dirname(rel) or ".", base))
                    if norm not in staged_all:
                        errors.append(f"{rel}: broken staged Markdown link -> {raw_target} (resolved {norm})")
                else:
                    raw_target = m.group(6).strip()
                    if raw_target.startswith(("http://", "https://", "mailto:", "#", "javascript:", "data:")):
                        continue
                    base = unquote(raw_target.split("#", 1)[0])
                    if not base:
                        continue
                    if is_generated_html_page:
                        base_dir = "" if rel == "index.md" else "PROGRESS-TRACKER"
                    else:
                        base_dir = posixpath.dirname(rel) or "."
                    norm = posixpath.normpath(posixpath.join(base_dir, base))
                    norm_dir = norm + "/" if base.endswith("/") and not norm.endswith("/") else norm
                    if norm not in staged_all and norm_dir not in valid_url_dirs:
                        errors.append(f"{rel}: broken HTML attr target -> {raw_target} (resolved {norm})")

    expected_ids = {u["id"] for u in ordered_units}
    if unit_bars_found != expected_ids:
        missing = sorted(expected_ids - unit_bars_found)
        extra = sorted(unit_bars_found - expected_ids)
        errors.append(f"Unit bar mismatch: missing={len(missing)} ({missing[:5]}), extra={len(extra)} ({extra[:5]})")

    return errors


def build_site(repo_root: Path, out_docs: Path, out_config: Path, verify: bool) -> int:
    """Stage docs and generate MkDocs Material config."""
    manifest_path = repo_root / "curriculum.yaml"
    with manifest_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    github_url = data["repo"]["github_url"].rstrip("/")
    branch = data["repo"]["branch"]
    pdf_path = str(data["repo"]["pdf_path"]).lstrip("/")

    _safe_rmtree(out_docs, repo_root)
    out_docs.mkdir(parents=True, exist_ok=True)
    out_config.parent.mkdir(parents=True, exist_ok=True)

    shutil.copytree(repo_root / "assets", out_docs / "assets")
    (out_docs / pdf_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo_root / pdf_path, out_docs / pdf_path)
    shutil.copytree(repo_root / "site_assets" / "stylesheets", out_docs / "stylesheets")
    shutil.copytree(repo_root / "site_assets" / "javascripts", out_docs / "javascripts")

    source_mds: list[Path] = []
    for name in TOP_STAGE_FILES:
        p = repo_root / name
        if p.is_file():
            source_mds.append(p)
    for folder in ("00-station-zero", "tracks"):
        for p in sorted((repo_root / folder).rglob("*.md")):
            rel_parts = p.relative_to(repo_root).parts
            if any(part in EXCLUDE_STAGE_PARTS for part in rel_parts):
                continue
            source_mds.append(p)

    staged_mds: set[str] = {"index.md", "PROGRESS-TRACKER.md"}
    for p in source_mds:
        src_rel = p.relative_to(repo_root).as_posix()
        staged_mds.add(_stage_rel_for_md(src_rel))

    unit_by_source, ordered_units = _collect_unit_metadata(data)
    track_by_readme = {f"tracks/{tr['slug']}/README.md": tr for tr in data["tracks"]}

    for src_path in source_mds:
        src_rel = src_path.relative_to(repo_root).as_posix()
        stage_rel = _stage_rel_for_md(src_rel)
        raw_text = src_path.read_text(encoding="utf-8")
        rewritten = _rewrite_markdown_links(
            raw_text, src_rel, stage_rel, repo_root, staged_mds, github_url, branch, pdf_path
        )
        if src_rel in unit_by_source:
            rewritten = _inject_unit_bar(rewritten, unit_by_source[src_rel])
        elif src_rel == "00-station-zero/README.md":
            rewritten = _wrap_station_zero_page(rewritten, data, ordered_units, pdf_path)
        elif src_rel in track_by_readme:
            rewritten = _wrap_track_page(track_by_readme[src_rel], rewritten, ordered_units, pdf_path)

        dest_path = out_docs / stage_rel
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_text(rewritten, encoding="utf-8")

    (out_docs / "index.md").write_text(_render_landing_page(data, ordered_units, pdf_path), encoding="utf-8")
    (out_docs / "PROGRESS-TRACKER.md").write_text(_render_tracker_page(data, ordered_units), encoding="utf-8")

    extra_md_files = {_stage_rel_for_md(p.relative_to(repo_root).as_posix()) for p in source_mds}
    nav_tree = _build_nav_tree(data, extra_md_files)
    overrides_dir = repo_root / "site_assets" / "overrides"
    mkdocs_yml_text = _render_mkdocs_yml(out_config, out_docs, overrides_dir, data, nav_tree)
    out_config.write_text(mkdocs_yml_text, encoding="utf-8")

    print(
        f"Staged {len(staged_mds)} Markdown pages ({len(ordered_units)} interactive units) into {out_docs}"
    )

    if verify:
        expected_catalog_count = 1 + len(data["tracks"])
        errors = verify_staged_site(out_docs, nav_tree, ordered_units, expected_catalog_count)
        if errors:
            print(f"VERIFY FAILED with {len(errors)} error(s):")
            for err in errors[:30]:
                print(f"  - {err}")
            return 1
        print(f"VERIFY PASSED: 0 errors across {len(staged_mds)} pages and {len(ordered_units)} units.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build MkDocs Material staging docs for SDC AI Roadmap.")
    parser.add_argument("--out-docs", default="_pages_docs", help="Staging docs output directory")
    parser.add_argument("--out-config", default="_pages_mkdocs.yml", help="Generated mkdocs config path")
    parser.add_argument("--verify", action="store_true", help="Run integrity checks on staged output")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_docs = Path(args.out_docs)
    if not out_docs.is_absolute():
        out_docs = repo_root / out_docs
    out_config = Path(args.out_config)
    if not out_config.is_absolute():
        out_config = repo_root / out_config

    return build_site(repo_root, out_docs, out_config, args.verify)


if __name__ == "__main__":
    sys.exit(main())
