#!/usr/bin/env python3
"""Stage and verify the MkDocs Material GitHub Pages site directly from curriculum.yaml and repo Markdown."""

from __future__ import annotations

import argparse
import html
import json
import posixpath
import re
import shutil
import sys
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
}

TOP_STAGE_FILES = [
    "START-HERE.md",
    "CERTIFICATIONS.md",
    "YOUTUBE-PLAYLISTS.md",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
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
    "hands_on_lab": "مختبر عملي (Lab)",
    "case_study_worksheet": "دراسة حالة (Worksheet)",
    "project": "مشروع مستوى (Project)",
}

FENCE_CHUNK_RE = re.compile(r"(```[\s\S]*?```|~~~[\s\S]*?~~~)")
NON_FENCE_TOKEN_RE = re.compile(
    r"(!?\[(?:`[^`\n]+`|!\[[^\]\n]*\]\([^)\n]*\)|[^\]\n])*\]\()([^)\s]+)((?:\s+\"[^\"]*\")?\))"
    r"|(`[^`\n]+`)"
    r"""|(\b(?:href|src)\s*=\s*")([^"]+)(")"""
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
    """Collect metadata for all 201 trackable units (10 SZ + 159 stations + 32 projects)."""
    by_source_md: dict[str, dict[str, Any]] = {}
    ordered_units: list[dict[str, Any]] = []
    colab_base = data["repo"]["colab_base"].rstrip("/")

    sz_modules: list[dict[str, Any]] = []
    for grp in data["station_zero"]["groups"]:
        sz_modules.extend(grp["modules"])
    sz_total = len(sz_modules)

    for mod in sz_modules:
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
            "number": int(mod["number"]),
            "title_ar": mod["title_ar"],
            "title_en": mod["title_en"],
            "format": mod["format"],
            "colab_url": colab_url,
            "url": url,
            "source_md": src_rel,
            "stage_md": _stage_rel_for_md(src_rel),
        }
        by_source_md[src_rel] = meta
        ordered_units.append(meta)

    for tr in data["tracks"]:
        tr_slug = tr["slug"]
        tr_items = sum(len(lvl["stations"]) + 1 for lvl in tr["levels"])
        for lvl in tr["levels"]:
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
                    "level_slug": lvl["slug"],
                    "level_title_ar": lvl["title_ar"],
                    "number": int(st["number"]),
                    "title_ar": st["title_ar"],
                    "title_en": st["title_en"],
                    "format": st["format"],
                    "colab_url": colab_url,
                    "url": url,
                    "source_md": src_rel,
                    "stage_md": _stage_rel_for_md(src_rel),
                }
                by_source_md[src_rel] = meta
                ordered_units.append(meta)

            pr = lvl["project"]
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
                "level_slug": lvl["slug"],
                "level_title_ar": lvl["title_ar"],
                "number": int(lvl["number"]),
                "title_ar": pr["title_ar"],
                "title_en": pr["title_en"],
                "format": "project",
                "colab_url": "",
                "url": url,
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

    # Templates and .github always live on GitHub (not staged in MkDocs docs)
    if norm_rel.startswith(("templates/", ".github/")) or norm_rel in {"templates", ".github"}:
        kind = "tree" if (repo_root / norm_rel).is_dir() else "blob"
        return f"{github_url}/{kind}/{branch}/{norm_rel}{frag_suffix}"

    # Copied static assets / PDF stay local relative to staged Markdown location
    if norm_rel == "docs/SDC_AI_Roadmaps_WideRoad_Final.pdf" or norm_rel.startswith("assets/"):
        staged_dir = posixpath.dirname(src_stage_rel) or "."
        rel = posixpath.relpath(norm_rel, start=staged_dir)
        return f"{rel}{frag_suffix}"

    # Staged Markdown files (README.md -> index.md) stay local relative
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

    # Code, notebooks, configs, scripts, CSVs, etc. -> GitHub blob URL
    return f"{github_url}/blob/{branch}/{norm_rel}{frag_suffix}"


def _rewrite_markdown_links(
    content: str,
    src_repo_rel: str,
    src_stage_rel: str,
    repo_root: Path,
    staged_mds: set[str],
    github_url: str,
    branch: str,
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
            target, src_repo_rel, src_stage_rel, repo_root, staged_mds, github_url, branch
        )
        return f"{prefix}{rewritten}{suffix}"

    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
            continue
        out.append(NON_FENCE_TOKEN_RE.sub(_token_sub, part))
    return "".join(out)


def _inject_unit_bar(content: str, unit_meta: dict[str, Any]) -> str:
    """Insert compact progress toggle bar directly below the first H1 heading."""
    staged_dir = posixpath.dirname(unit_meta["stage_md"]) or "."
    tracker_rel = posixpath.relpath("PROGRESS-TRACKER", start=staged_dir) + "/"
    bar_html = (
        f'<div class="sdc-unit-bar" '
        f'data-sdc-unit="{html.escape(unit_meta["id"])}" '
        f'data-sdc-track="{html.escape(unit_meta["group_slug"])}" '
        f'data-sdc-track-total="{unit_meta["group_total"]}">'
        f'<button type="button" class="sdc-unit-toggle" aria-pressed="false">☐ تعليم كمكتمل</button>'
        f'<div class="sdc-unit-meta">'
        f'<span class="sdc-unit-track-count">تقدّم المسار: 0 / {unit_meta["group_total"]} (0%)</span>'
        f'<a class="sdc-unit-tracker-link" href="{tracker_rel}">متتبع التقدّم الكامل ↗</a>'
        f"</div></div>"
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


def _render_landing_page(data: dict[str, Any], ordered_units: list[dict[str, Any]]) -> str:
    """Build custom interactive Arabic RTL landing page (index.md)."""
    tracks = data["tracks"]
    sz_groups = data["station_zero"]["groups"]
    sz_modules = [m for grp in sz_groups for m in grp["modules"]]
    sz_total = len(sz_modules)
    sz_colab = sum(1 for m in sz_modules if m["format"] == "colab_notebook")
    total_stations = sum(sum(len(lvl["stations"]) for lvl in t["levels"]) for t in tracks)
    total_projects = sum(len(t["levels"]) for t in tracks)
    total_track_colab = sum(
        1 for t in tracks for lvl in t["levels"] for st in lvl["stations"] if st["format"] == "colab_notebook"
    )
    total_colab = sz_colab + total_track_colab
    total_units = len(ordered_units)

    payload_json = json.dumps(
        {
            "units": [
                {"id": u["id"], "title": f"{u['title_ar']} — {u['title_en']}", "url": u["url"]}
                for u in ordered_units
            ]
        },
        ensure_ascii=False,
    )

    cards_html: list[str] = []
    for tr in tracks:
        t_num = int(tr["number"])
        t_slug = tr["slug"]
        cat = CATEGORY_MAP[t_num]
        st_count = sum(len(lvl["stations"]) for lvl in tr["levels"])
        pr_count = len(tr["levels"])
        colab_count = sum(1 for lvl in tr["levels"] for st in lvl["stations"] if st["format"] == "colab_notebook")
        total_tr_units = st_count + pr_count
        search_blob = f"{tr['title_ar']} {tr['title_en']} {tr['summary_ar']} {tr['prerequisites']}"
        cards_html.append(
            f'<article class="sdc-track-card" data-sdc-track="{html.escape(t_slug)}" '
            f'data-sdc-total="{total_tr_units}" data-sdc-category="{cat}" '
            f'data-sdc-search="{html.escape(search_blob)}">'
            f'<div class="sdc-track-head">'
            f'<div class="sdc-track-titles">'
            f'<h3>{html.escape(tr["title_ar"])}</h3>'
            f'<span class="sdc-track-en">{html.escape(tr["title_en"])}</span>'
            f"</div>"
            f'<span class="sdc-track-num">{t_num:02d}</span>'
            f"</div>"
            f'<p class="sdc-track-summary">{html.escape(tr["summary_ar"])}</p>'
            f'<div class="sdc-track-meta">'
            f'<span class="sdc-chip">{st_count} محطة</span>'
            f'<span class="sdc-chip">{colab_count} Colab</span>'
            f'<span class="sdc-chip">{pr_count} مشاريع</span>'
            f"</div>"
            f'<div class="sdc-track-progress-row">'
            f'<div class="sdc-track-progress-label">'
            f"<span>تقدّمك في المسار</span>"
            f'<span class="sdc-card-prog-text">0 / {total_tr_units} (0%)</span>'
            f"</div>"
            f'<div class="sdc-progress-track"><div class="sdc-progress-fill"></div></div>'
            f"</div>"
            f'<div class="sdc-track-foot">'
            f'<span class="sdc-prereq">Pre: {html.escape(tr["prerequisites"])}</span>'
            f'<a class="sdc-btn sdc-btn-outline" href="tracks/{t_slug}/">ابدأ المسار ⬅</a>'
            f"</div>"
            f"</article>"
        )

    hero_html = "\n".join(
        [
            "---",
            "title: الرئيسية",
            "hide:",
            "  - navigation",
            "  - toc",
            "---",
            "",
            f'<section class="sdc-hero" data-sdc-sz-total="{sz_total}">',
            '<div class="sdc-hero-top">',
            '<div class="sdc-hero-copy">',
            '<span class="sdc-hero-eyebrow">المجتمع السعودي للمطورين (SDC) — لجنة الذكاء الاصطناعي</span>',
            "<h1>خريطة طريق الذكاء الاصطناعي التطبيقية المفتوحة</h1>",
            '<p class="sdc-hero-sub">منهج عربي متدرّج يربط الأساس الهندسي بالتطبيق العملي على Google Colab: شرح مركّز، أمثلة Python موثّقة، شروحات YouTube منتقاة، واجبات خفيفة، و32 مشروع تخرج احترافي.</p>',
            '<div class="sdc-hero-progress" id="sdc-hero-progress">',
            '<div class="sdc-hero-progress-meta">',
            '<div class="sdc-hero-progress-label"><span>تقدّمك الشخصي على الخريطة (محفوظ في المتصفح)</span><span id="sdc-hero-progress-text">0 / '
            + f"{total_units} (0%)</span></div>",
            '<div class="sdc-progress-track"><div class="sdc-progress-fill" id="sdc-hero-progress-fill"></div></div>',
            "</div>",
            '<a class="sdc-btn sdc-btn-gold" id="sdc-continue-btn" href="00-station-zero/">▶ ابدأ من المحطة الأولى</a>',
            "</div>",
            '<div class="sdc-btn-row">',
            '<a class="sdc-btn sdc-btn-primary" href="00-station-zero/">🧭 ابدأ من محطة صفر</a>',
            '<a class="sdc-btn sdc-btn-ghost" href="#جدول-المسارات-الثمانية">🗺️ استكشف المسارات الـ 8</a>',
            '<a class="sdc-btn sdc-btn-ghost" href="PROGRESS-TRACKER/">✅ متتبع التقدّم</a>',
            '<a class="sdc-btn sdc-btn-ghost" href="docs/SDC_AI_Roadmaps_WideRoad_Final.pdf">📄 نسخة PDF</a>',
            "</div>",
            "</div>",
            '<div class="sdc-hero-logo">',
            '<img src="assets/sdc-logo-white.png" alt="شعار المجتمع السعودي للمطورين SDC" />',
            "</div>",
            "</div>",
            "</section>",
            "",
            '<section class="sdc-stats">',
            '<div class="sdc-stat-card"><span class="sdc-stat-val">8</span><span class="sdc-stat-lbl">مسارات متخصصة</span></div>',
            f'<div class="sdc-stat-card"><span class="sdc-stat-val">{sz_total + total_stations}</span><span class="sdc-stat-lbl">وحدة ومحطة تعليمية</span></div>',
            f'<div class="sdc-stat-card"><span class="sdc-stat-val">{total_colab}</span><span class="sdc-stat-lbl">دفتر Google Colab تفاعلي</span></div>',
            f'<div class="sdc-stat-card"><span class="sdc-stat-val">{total_projects}</span><span class="sdc-stat-lbl">مشروع تخرّج وشهادة معتمدة</span></div>',
            "</section>",
            "",
            "## كيف تتعلّم عبر الخريطة؟ { .sdc-section-heading }",
            "",
            '<section class="sdc-loop">',
            '<div class="sdc-loop-step"><span class="sdc-loop-num">1</span><div class="sdc-loop-title">اقرأ الشرح المركّز</div><div class="sdc-loop-desc">افهم الفكرة المعمارية، المعادلات، ومخطط التدفق باللغة العربية والمصطلح الهندسي الدقيق.</div></div>',
            '<div class="sdc-loop-step"><span class="sdc-loop-num">2</span><div class="sdc-loop-title">طبّق في Colab</div><div class="sdc-loop-desc">افتح الدفتر التفاعلي مباشرة بنقرة واحدة وشاهد الشرح العربي والنتائج الحية.</div></div>',
            '<div class="sdc-loop-step"><span class="sdc-loop-num">3</span><div class="sdc-loop-title">أنجز الواجب الخفيف</div><div class="sdc-loop-desc">تحقق من الفهم العملي بتمارين مركّزة وعلّم الوحدة كمكتملة في متتبعك الشخصي.</div></div>',
            '<div class="sdc-loop-step"><span class="sdc-loop-num">4</span><div class="sdc-loop-title">ابنِ مشروع المستوى</div><div class="sdc-loop-desc">اجمع مهارات المستوى في مشروع حقيقي جاهز لمعرض أعمالك ومقابلات العمل.</div></div>',
            "</section>",
            "",
            "## محطة صفر — المهارات المشتركة قبل التخصص { .sdc-section-heading }",
            "",
            '<section class="sdc-sz-card">',
            '<div class="sdc-sz-info">',
            "<h3>Station Zero — نقطة الانطلاق المشتركة (10 وحدات تأسيسية)</h3>",
            '<p>مهارات تأسيسية مشتركة بين المسارات: بيئات التطوير، بايثون، Git وGitHub، التوثيق التقني، أساسيات الذكاء الاصطناعي، الأمان والخصوصية، واجهات APIs، تحليل البيانات، وSQL.</p>',
            '<div class="sdc-chip-row">',
            '<span class="sdc-chip">6 إلزامية لجميع المسارات</span>',
            '<span class="sdc-chip">1 إلزامية لمسارات التطبيق (APIs & JSON)</span>',
            '<span class="sdc-chip">3 حسب الحاجة (NumPy · SQL · Viz)</span>',
            "</div>",
            "</div>",
            '<div class="sdc-sz-actions">',
            '<div class="sdc-track-progress-label"><span>تقدّم محطة صفر</span><span id="sdc-sz-progress-text">0 / 10 (0%)</span></div>',
            '<div class="sdc-progress-track"><div class="sdc-progress-fill" id="sdc-sz-progress-fill"></div></div>',
            '<a class="sdc-btn sdc-btn-outline" href="00-station-zero/">دخول محطة صفر ⬅</a>',
            "</div>",
            "</section>",
            "",
            "## جدول المسارات الثمانية { #جدول-المسارات-الثمانية .sdc-section-heading }",
            "",
            '<div class="sdc-filter-bar">',
            '<div class="sdc-pill-group" role="group" aria-label="تصفية المسارات">',
            '<button type="button" class="sdc-pill is-active" data-filter="all">جميع المسارات (8)</button>',
            '<button type="button" class="sdc-pill" data-filter="apps">التطبيقات والوكلاء (3)</button>',
            '<button type="button" class="sdc-pill" data-filter="ml-data">تعلّم الآلة والبيانات (2)</button>',
            '<button type="button" class="sdc-pill" data-filter="dl-cv">التعلّم العميق والرؤية (2)</button>',
            '<button type="button" class="sdc-pill" data-filter="mlops">الإنتاج وMLOps (1)</button>',
            "</div>",
            '<input type="search" id="sdc-landing-search" class="sdc-search-input" placeholder="ابحث عن مسار أو مهارة (مثلاً: RAG، PyTorch، MLOps)..." aria-label="بحث في المسارات" />',
            "</div>",
            "",
            '<section class="sdc-track-grid">',
            "\n".join(cards_html),
            "</section>",
            "",
            "## أدلة وبوابات مساعدة { .sdc-section-heading }",
            "",
            '<section class="sdc-quick-grid">',
            '<a class="sdc-quick-card" href="START-HERE/"><span class="sdc-quick-title">🚀 دليل البداية السريع</span><span class="sdc-quick-desc">كيف تختار مسارك الأول وكيف تشغّل دفاتر Colab أو تعمل محلياً.</span></a>',
            '<a class="sdc-quick-card" href="PROGRESS-TRACKER/"><span class="sdc-quick-title">✅ متتبع التقدّم التفاعلي</span><span class="sdc-quick-desc">تابع إنجازك في 201 وحدة ومشروع مع إمكانية التصدير والاستيراد بصيغة JSON.</span></a>',
            '<a class="sdc-quick-card" href="CERTIFICATIONS/"><span class="sdc-quick-title">🎓 دليل الشهادات الاحترافية</span><span class="sdc-quick-desc">32 شهادة معتمدة موزعة على كل مستوى من AWS وAzure وGoogle وGitHub.</span></a>',
            '<a class="sdc-quick-card" href="YOUTUBE-PLAYLISTS/"><span class="sdc-quick-title">🎥 مكتبة فيديوهات YouTube</span><span class="sdc-quick-desc">أكثر من 107 مراجع عربية وإنجليزية مرتبطة بكل وحدة ومحطة.</span></a>',
            '<a class="sdc-quick-card" href="docs/SDC_AI_Roadmaps_WideRoad_Final.pdf"><span class="sdc-quick-title">📄 الخريطة البصرية (PDF)</span><span class="sdc-quick-desc">النسخة الرسمية الكاملة لخريطة لجنة الذكاء الاصطناعي في SDC.</span></a>',
            '<a class="sdc-quick-card" href="CONTRIBUTING/"><span class="sdc-quick-title">🤝 المساهمة في المنهج</span><span class="sdc-quick-desc">دليل المساهمين والمراجعين لتطوير الشروح والأمثلة والروابط.</span></a>',
            "</section>",
            "",
            f'<script type="application/json" id="sdc-curriculum-data">{payload_json}</script>',
            "",
        ]
    )
    return hero_html


def _render_tracker_page(data: dict[str, Any], ordered_units: list[dict[str, Any]]) -> str:
    """Build interactive localStorage-backed PROGRESS-TRACKER.md rendered at /PROGRESS-TRACKER/."""
    sz_units = [u for u in ordered_units if u["kind"] == "sz"]
    tracks = data["tracks"]
    valid_ids = [u["id"] for u in ordered_units]

    mini_cards: list[str] = [
        '<button type="button" class="sdc-tracker-mini" data-track-jump="sz">'
        '<div class="sdc-tracker-mini-top"><span>🧭 محطة صفر</span><span class="sdc-mini-val">0 / 10</span></div>'
        '<div class="sdc-progress-track"><div class="sdc-progress-fill"></div></div>'
        "</button>"
    ]
    select_options: list[str] = ['<option value="all">كل الأقسام والمسارات</option>', '<option value="sz">00 — محطة صفر (10)</option>']

    for tr in tracks:
        t_num = int(tr["number"])
        t_slug = tr["slug"]
        t_total = sum(len(lvl["stations"]) + 1 for lvl in tr["levels"])
        mini_cards.append(
            f'<button type="button" class="sdc-tracker-mini" data-track-jump="{html.escape(t_slug)}">'
            f'<div class="sdc-tracker-mini-top"><span>{t_num:02d} · {html.escape(tr["title_ar"])}</span><span class="sdc-mini-val">0 / {t_total}</span></div>'
            f'<div class="sdc-progress-track"><div class="sdc-progress-fill"></div></div>'
            f"</button>"
        )
        select_options.append(f'<option value="{html.escape(t_slug)}">{t_num:02d} — {html.escape(tr["title_ar"])} ({t_total})</option>')

    def _unit_row_html(unit: dict[str, Any], badge_prefix: str) -> str:
        uid = unit["id"]
        kind = unit["kind"]
        fmt = unit["format"]
        fmt_label = FORMAT_LABELS.get(fmt, fmt)
        pill_cls = "sdc-fmt-pill is-project" if kind == "project" else "sdc-fmt-pill"
        colab_html = (
            f'<a class="sdc-colab-pill" href="{html.escape(unit["colab_url"])}" target="_blank" rel="noopener">Open in Colab</a>'
            if unit["colab_url"]
            else ""
        )
        search_txt = f"{badge_prefix} {unit['title_ar']} {unit['title_en']} {fmt_label}"
        return (
            f'<div class="sdc-unit-row" data-sdc-unit="{html.escape(uid)}" data-sdc-kind="{kind}" data-sdc-search="{html.escape(search_txt)}">'
            f'<label class="sdc-unit-main">'
            f'<input type="checkbox" class="sdc-check" aria-label="{html.escape(unit["title_ar"])}" />'
            f'<a class="sdc-unit-link" href="../{html.escape(unit["url"])}">{html.escape(badge_prefix)} · {html.escape(unit["title_ar"])} — <span dir="ltr">{html.escape(unit["title_en"])}</span></a>'
            f"</label>"
            f'<div class="sdc-unit-right">'
            f'<span class="{pill_cls}">{html.escape(fmt_label)}</span>'
            f"{colab_html}"
            f'<span class="sdc-done-date"></span>'
            f"</div>"
            f"</div>"
        )

    accordions: list[str] = []

    # Station Zero accordion (open by default)
    sz_rows = "\n".join(_unit_row_html(u, f"وحدة {u['number']:02d}") for u in sz_units)
    accordions.append(
        '<details class="sdc-acc" data-sdc-group="sz" open>'
        '<summary><span>🧭 محطة صفر — المهارات الأساسية المشتركة (Station Zero)</span><span class="sdc-acc-count">0 / 10 (0%)</span></summary>'
        '<div class="sdc-acc-body">'
        '<div class="sdc-level-box">'
        '<div class="sdc-level-head">'
        '<span class="sdc-level-title">جميع وحدات محطة صفر</span>'
        '<div class="sdc-level-actions"><span class="sdc-level-count">0 / 10</span><button type="button" class="sdc-level-toggle">تحديد المستوى</button></div>'
        "</div>"
        f'<div class="sdc-unit-list">{sz_rows}</div>'
        "</div></div></details>"
    )

    for tr in tracks:
        t_num = int(tr["number"])
        t_slug = tr["slug"]
        tr_total = sum(len(lvl["stations"]) + 1 for lvl in tr["levels"])
        level_blocks: list[str] = []
        for lvl in tr["levels"]:
            lvl_units = [
                u
                for u in ordered_units
                if u["group_slug"] == t_slug and u.get("level_slug") == lvl["slug"]
            ]
            rows_html = []
            for u in lvl_units:
                prefix = f"مشروع {int(lvl['number'])}" if u["kind"] == "project" else f"محطة {u['number']:02d}"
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

    tracker_md = "\n".join(
        [
            "---",
            "title: متتبع التقدّم التفاعلي",
            "hide:",
            "  - toc",
            "---",
            "",
            "# متتبع التقدّم الشخصي التفاعلي — SDC AI Roadmap",
            "",
            "يُحفَظ تقدّمك محلياً في متصفحك تلقائياً (`localStorage`) عبر جميع الوحدات الـ **201** (`10` محطة صفر + `159` محطة تخصصية + `32` مشروع تخرّج)، مع إمكانية **تصدير** سجلّك أو **استيراده** كملف `JSON` عند الانتقال بين أجهزتك.",
            "",
            '<section class="sdc-tracker">',
            '<div class="sdc-kpi-grid">',
            '<div class="sdc-kpi-card"><div class="sdc-kpi-head"><span class="sdc-kpi-title">الإنجاز الكلي</span><span class="sdc-kpi-val" id="sdc-kpi-all-val">0 / 201 (0%)</span></div><div class="sdc-progress-track"><div class="sdc-progress-fill" id="sdc-kpi-all-fill"></div></div></div>',
            '<div class="sdc-kpi-card"><div class="sdc-kpi-head"><span class="sdc-kpi-title">محطة صفر</span><span class="sdc-kpi-val" id="sdc-kpi-sz-val">0 / 10 (0%)</span></div><div class="sdc-progress-track"><div class="sdc-progress-fill" id="sdc-kpi-sz-fill"></div></div></div>',
            '<div class="sdc-kpi-card"><div class="sdc-kpi-head"><span class="sdc-kpi-title">المحطات التخصصية</span><span class="sdc-kpi-val" id="sdc-kpi-st-val">0 / 159 (0%)</span></div><div class="sdc-progress-track"><div class="sdc-progress-fill" id="sdc-kpi-st-fill"></div></div></div>',
            '<div class="sdc-kpi-card"><div class="sdc-kpi-head"><span class="sdc-kpi-title">مشاريع المستويات</span><span class="sdc-kpi-val" id="sdc-kpi-pr-val">0 / 32 (0%)</span></div><div class="sdc-progress-track"><div class="sdc-progress-fill" id="sdc-kpi-pr-fill"></div></div></div>',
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
    return tracker_md


def _build_nav_tree(data: dict[str, Any], extra_md_files: set[str]) -> list[Any]:
    """Build complete MkDocs navigation tree from curriculum.yaml."""
    sz_nav: list[Any] = ["00-station-zero/index.md"]
    for grp in data["station_zero"]["groups"]:
        for mod in grp["modules"]:
            slug = mod["slug"]
            base_dir = f"00-station-zero/{slug}"
            children: list[Any] = [
                f"{base_dir}/index.md",
                {f"الواجب — {mod['title_ar']}": f"{base_dir}/assignment.md"},
            ]
            sample_note = f"{base_dir}/examples/sample_design_note.md"
            if sample_note in extra_md_files:
                children.append({"نموذج Design Note": sample_note})
            sz_nav.append({f"{int(mod['number']):02d} · {mod['title_ar']}": children})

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
                st_children: list[Any] = [f"{st_dir}/index.md"]
                if f"{st_dir}/worksheet.md" in extra_md_files:
                    st_children.append({f"ورقة العمل — {st['title_ar']}": f"{st_dir}/worksheet.md"})
                st_children.append({f"الواجب — {st['title_ar']}": f"{st_dir}/assignment.md"})
                lvl_items.append({f"{int(st['number']):02d} · {st['title_ar']}": st_children})

            pr = lvl["project"]
            pr_dir = f"tracks/{tr_slug}/{lvl_slug}/{pr['slug']}"
            pr_children: list[Any] = [f"{pr_dir}/index.md"]
            if f"{pr_dir}/starter/index.md" in extra_md_files:
                pr_children.append({"دليل البداية (Starter)": f"{pr_dir}/starter/index.md"})
            if f"{pr_dir}/starter/runbook_template.md" in extra_md_files:
                pr_children.append({"قالب Runbook": f"{pr_dir}/starter/runbook_template.md"})
            lvl_items.append({f"مشروع المستوى · {pr['title_ar']}": pr_children})

            tr_items.append({f"المستوى {int(lvl['number'])} — {lvl['title_ar']}": lvl_items})
        tracks_nav.append({f"{int(tr['number']):02d} · {tr['title_ar']}": tr_items})

    return [
        {"الرئيسية": "index.md"},
        {"ابدأ هنا": "START-HERE.md"},
        {"محطة صفر": sz_nav},
        {"المسارات الثمانية": tracks_nav},
        {"متتبع التقدّم": "PROGRESS-TRACKER.md"},
        {"الشهادات": "CERTIFICATIONS.md"},
        {"فيديوهات YouTube": "YOUTUBE-PLAYLISTS.md"},
        {
            "المساهمة والسياسات": [
                {"دليل المساهمة": "CONTRIBUTING.md"},
                {"ميثاق السلوك": "CODE_OF_CONDUCT.md"},
            ]
        },
    ]


def _render_mkdocs_yml(
    config_path: Path,
    docs_dir: Path,
    overrides_dir: Path,
    data: dict[str, Any],
    nav_tree: list[Any],
) -> str:
    """Render MkDocs Material configuration with exact PyMdown Mermaid tag and generated nav."""
    cfg_dir = config_path.resolve().parent
    docs_rel = posixpath.relpath(docs_dir.resolve().as_posix(), start=cfg_dir.as_posix())
    overrides_rel = posixpath.relpath(overrides_dir.resolve().as_posix(), start=cfg_dir.as_posix())
    nav_yaml = yaml.safe_dump({"nav": nav_tree}, sort_keys=False, allow_unicode=True)

    header = f"""site_name: "خريطة طريق الذكاء الاصطناعي — SDC"
site_description: "خريطة طريق الذكاء الاصطناعي التطبيقية المفتوحة من المجتمع السعودي للمطورين: 8 مسارات، 169 وحدة، 156 دفتراً تفاعلياً، و32 مشروعاً"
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
    - media: "(prefers-color-scheme: light)"
      scheme: default
      primary: custom
      accent: custom
      toggle:
        icon: material/brightness-7
        name: التبديل إلى الوضع الداكن
    - media: "(prefers-color-scheme: dark)"
      scheme: slate
      primary: custom
      accent: custom
      toggle:
        icon: material/brightness-4
        name: التبديل إلى الوضع الفاتح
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
) -> list[str]:
    """Verify nav completeness, link resolution, anchor targets, unit bars, and tracker items."""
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

    tracker_path = out_docs / "PROGRESS-TRACKER.md"
    if not tracker_path.is_file():
        errors.append("Missing generated PROGRESS-TRACKER.md")
    else:
        tr_text = tracker_path.read_text(encoding="utf-8")
        cb_count = tr_text.count('class="sdc-check"')
        if cb_count != len(ordered_units):
            errors.append(f"PROGRESS-TRACKER.md expected {len(ordered_units)} checkboxes, found {cb_count}")

    unit_bars_found: set[str] = set()
    for md_path in sorted(out_docs.rglob("*.md")):
        rel = md_path.relative_to(out_docs).as_posix()
        txt = md_path.read_text(encoding="utf-8")
        if "Saudi-Developers-Community" in txt:
            errors.append(f"{rel}: stale Saudi-Developers-Community reference found")

        for m in re.finditer(r'data-sdc-unit="([^"]+)"', txt):
            if rel != "PROGRESS-TRACKER.md":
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

    _safe_rmtree(out_docs, repo_root)
    out_docs.mkdir(parents=True, exist_ok=True)
    out_config.parent.mkdir(parents=True, exist_ok=True)

    # Copy static folders
    shutil.copytree(repo_root / "assets", out_docs / "assets")
    (out_docs / "docs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo_root / data["repo"]["pdf_path"], out_docs / data["repo"]["pdf_path"])
    shutil.copytree(repo_root / "site_assets" / "stylesheets", out_docs / "stylesheets")
    shutil.copytree(repo_root / "site_assets" / "javascripts", out_docs / "javascripts")

    # Collect source Markdown files (excluding root README.md, templates, .github, generated docs)
    source_mds: list[Path] = []
    for name in TOP_STAGE_FILES:
        p = repo_root / name
        if p.is_file():
            source_mds.append(p)
    for folder in ("00-station-zero", "tracks"):
        for p in sorted((repo_root / folder).rglob("*.md")):
            if any(part in {".git", "__pycache__", "_pages_docs", "_pages_site"} for part in p.parts):
                continue
            source_mds.append(p)

    staged_mds: set[str] = {"index.md", "PROGRESS-TRACKER.md"}
    for p in source_mds:
        src_rel = p.relative_to(repo_root).as_posix()
        staged_mds.add(_stage_rel_for_md(src_rel))

    unit_by_source, ordered_units = _collect_unit_metadata(data)

    for src_path in source_mds:
        src_rel = src_path.relative_to(repo_root).as_posix()
        stage_rel = _stage_rel_for_md(src_rel)
        raw_text = src_path.read_text(encoding="utf-8")
        rewritten = _rewrite_markdown_links(
            raw_text, src_rel, stage_rel, repo_root, staged_mds, github_url, branch
        )
        if src_rel in unit_by_source:
            rewritten = _inject_unit_bar(rewritten, unit_by_source[src_rel])

        dest_path = out_docs / stage_rel
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_text(rewritten, encoding="utf-8")

    # Generate interactive landing page and interactive progress tracker
    (out_docs / "index.md").write_text(_render_landing_page(data, ordered_units), encoding="utf-8")
    (out_docs / "PROGRESS-TRACKER.md").write_text(_render_tracker_page(data, ordered_units), encoding="utf-8")

    # Generate MkDocs config
    extra_md_files = {_stage_rel_for_md(p.relative_to(repo_root).as_posix()) for p in source_mds}
    nav_tree = _build_nav_tree(data, extra_md_files)
    overrides_dir = repo_root / "site_assets" / "overrides"
    mkdocs_yml_text = _render_mkdocs_yml(out_config, out_docs, overrides_dir, data, nav_tree)
    out_config.write_text(mkdocs_yml_text, encoding="utf-8")

    print(
        f"Staged {len(staged_mds)} Markdown pages ({len(ordered_units)} interactive units) into {out_docs}"
    )

    if verify:
        errors = verify_staged_site(out_docs, nav_tree, ordered_units)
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
