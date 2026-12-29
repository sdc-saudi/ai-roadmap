#!/usr/bin/env python3
"""Generate and verify Markdown index files from curriculum.yaml.

Generated files:
- PROGRESS-TRACKER.md
- CERTIFICATIONS.md
- 00-station-zero/README.md
- tracks/<track-slug>/README.md (all tracks)

Run with `--check` in CI to verify generated files are up to date.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import yaml

AUTO_HEADER = "<!-- AUTO-GENERATED FROM curriculum.yaml — DO NOT EDIT DIRECTLY. Run: python3 scripts/sync_indexes.py -->\n\n"

FORMAT_LABELS = {
    "colab_notebook": "Colab Notebook",
    "hands_on_lab": "Hands-on Lab",
    "case_study_worksheet": "Case Study Worksheet",
}

STATUS_LABELS = {
    "ready": "✅ متاح",
    "in_progress": "🟡 قيد التحديث",
    "planned": "⏳ قريباً",
}

TIER_STATUS_LABELS = {
    1: "✅ Verified Lab (T1)",
    2: "🔧 قيد الترقية (T2)",
    3: "🔧 قيد الترقية (T3)",
    4: "⚠️ قيد الإصلاح (T4)",
}

CERT_STATUS_LABELS = {
    "verified": "✅ موثّقة",
    "portfolio_recommended": "💼 ملف أعمال + شهادة تخصصية",
    "pending_verification": "🔍 قيد التحقق",
}

UNIT_NUM_RE = re.compile(r"^\d{2}[a-z]$")


def _format_unit_num(val: int | str) -> str:
    """Format a module or station number (int >= 1 -> '01', or string matching '^\\d{2}[a-z]$')."""
    if isinstance(val, int) and not isinstance(val, bool) and val >= 1:
        return f"{val:02d}"
    if isinstance(val, str) and UNIT_NUM_RE.fullmatch(val):
        return val
    raise ValueError(f"Invalid unit number {val!r}: expected int >= 1 or '^\\d{{2}}[a-z]$'")


def load_curriculum(root: Path) -> dict[str, Any]:
    """Load curriculum.yaml from the repository root."""
    manifest_path = root / "curriculum.yaml"
    with manifest_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def colab_badge(colab_base: str, rel_notebook_path: str) -> str:
    """Return a clickable Open in Colab badge Markdown snippet."""
    url = f"{colab_base}/{rel_notebook_path}"
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


def format_resources_inline(resources: list[dict[str, str]]) -> str:
    """Render compact inline Markdown links for a station's resources."""
    seen: set[tuple[str, str]] = set()
    links: list[str] = []
    for res in resources:
        key = (res["title"], res["url"])
        if key in seen:
            continue
        seen.add(key)
        links.append(f"[{res['title']}]({res['url']})")
    return " · ".join(links)


def prereq_display(track: dict[str, Any]) -> str:
    """Return human-readable prerequisite summary for a track."""
    label = track.get("prerequisites_label")
    if isinstance(label, str) and label.strip():
        return label.strip()
    raw = track.get("prerequisites")
    if isinstance(raw, list):
        return " + ".join(str(item) for item in raw) if raw else "Station Zero"
    return str(raw or "Station Zero")


def format_duration_minutes(minutes: int) -> str:
    """Format duration cleanly in Arabic minutes or hours."""
    if minutes >= 240 and minutes % 60 == 0:
        return f"{minutes // 60}س"
    if minutes >= 240:
        return f"{minutes / 60:.1f}س"
    return f"{minutes}د"


def unit_status_badge(unit: dict[str, Any]) -> str:
    """Return honest status + quality_tier badge for a module, station, or project."""
    status = unit.get("status", "planned")
    if status != "ready":
        return STATUS_LABELS[status]
    tier = int(unit.get("quality_tier", 2))
    return TIER_STATUS_LABELS.get(tier, STATUS_LABELS["ready"])


def render_station_zero_readme(data: dict[str, Any]) -> str:
    """Generate 00-station-zero/README.md."""
    repo = data["repo"]
    sz = data["station_zero"]
    colab_base = repo["colab_base"]

    lines: list[str] = [
        AUTO_HEADER.rstrip("\n"),
        "[🏠 الرئيسية](../README.md) · [🚀 ابدأ هنا](../START-HERE.md) · [✅ متتبع التقدم](../PROGRESS-TRACKER.md) · [🎓 الشهادات](../CERTIFICATIONS.md)",
        "",
        "---",
        "",
        f"# {sz['title_ar']}",
        f"### {sz['title_en']}",
        "",
        f"> {sz['description_ar']}",
        "",
        "---",
        "",
        "## تقييم سريع قبل البدء: الوحدات المطلوبة لكل مسار",
        "",
        "| المعيار | الوحدة المناسبة في محطة صفر |",
        "| :--- | :--- |",
        "| إعداد البيئات الافتراضية (`venv` / `uv`) وأساسيات Linux وColab | `01` بيئات التطوير |",
        "| كتابة دوال Python مع `Type Hints` وإدارة الحزم | `02` لغة بايثون |",
        "| إنشاء الفروع وحفظ التعديلات وفتح Pull Requests عبر GitHub | `03` Git & GitHub |",
        "| كتابة ملف `README` واضح وتوثيق متطلبات إعادة التشغيل | `04` التوثيق والكتابة التقنية |",
        "| التفريق العملي بين AI وML وDL ودورة حياة النظام | `05` أساسيات الذكاء الاصطناعي |",
        "| حماية الخصوصية وقياس التحيز وأمن تطبيقات النماذج اللغوية | `06` الذكاء الاصطناعي المسؤول والأمن |",
        "| التعامل مع REST APIs وJSON والمصادقة (لمسارات التطبيق `01`، `05`، `08`) | `07` APIs & JSON |",
        "| تحليل البيانات والرسوم البيانية وSQL (لمسارات البيانات `02` و`07`) | `08` · `09` · `10` (حسب الحاجة) |",
        "| الجبر الخطي والتفاضل والتحسين والاحتمالات ونظرية المعلومات (لمسارات `01`–`07`) | `11` · `12` · `13` (الأساس الرياضي) |",
        "",
        "---",
        "",
    ]

    for group in sz["groups"]:
        lines.extend(
            [
                f"## {group['title_ar']} — *{group['title_en']}*",
                "",
                "| # | الوحدة | المهارات الأساسية | الصيغة | المدة | المصدر الأساسي | Colab | الحالة |",
                "| :-: | :--- | :--- | :--- | :-: | :--- | :-: | :---: |",
            ]
        )
        for mod in group["modules"]:
            num = _format_unit_num(mod["number"])
            slug = mod["slug"]
            status = mod["status"]
            fmt = FORMAT_LABELS[mod["format"]]
            skills = ", ".join(f"`{s}`" for s in mod["skills"])
            res_str = format_resources_inline(mod["resources"])
            dur_str = format_duration_minutes(int(mod["estimated_minutes"]))
            if status == "ready":
                title_cell = f"[{mod['title_ar']} — **{mod['title_en']}**]({slug}/README.md)"
                colab_cell = (
                    colab_badge(colab_base, f"00-station-zero/{slug}/notebook.ipynb")
                    if mod["format"] == "colab_notebook"
                    else "Lab"
                )
            else:
                title_cell = f"{mod['title_ar']} — **{mod['title_en']}**"
                colab_cell = "—"
            lines.append(
                f"| {num} | {title_cell} | {skills} | {fmt} | {dur_str} | {res_str} | {colab_cell} | {unit_status_badge(mod)} |"
            )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## الخطوة التالية بعد محطة صفر",
            "",
            "عند إتمام الوحدات المطلوبة لمسارك، عُد إلى [البوابة الرئيسية](../README.md#جدول-المسارات-الثمانية) واختر المسار التخصصي المناسب لهدفك.",
            "",
        ]
    )
    return "\n".join(lines)


def render_track_readme(data: dict[str, Any], track: dict[str, Any], track_map: dict[str, dict[str, Any]]) -> str:
    """Generate tracks/<track-slug>/README.md."""
    repo = data["repo"]
    colab_base = repo["colab_base"]
    track_slug = track["slug"]
    num_str = f"{track['number']:02d}"
    prereq_text = prereq_display(track)
    levels = track["levels"]
    level_count = len(levels)
    project_count = sum(1 for lvl in levels if lvl.get("project"))

    next_links: list[str] = []
    for next_slug in track.get("next_tracks", []):
        nt = track_map[next_slug]
        next_links.append(
            f"- [**المسار {nt['number']:02d} — {nt['title_ar']} ({nt['title_en']})**](../{next_slug}/README.md) — {nt['summary_ar']}"
        )
    if not next_links:
        next_links.append(
            "- يمثّل هذا المسار المرحلة الإنتاجية الختامية لنشر وتشغيل أنظمة الذكاء الاصطناعي ومراقبتها في بيئة الإنتاج."
        )

    track_status_text = (
        "✅ متاح بالكامل"
        if track["status"] == "ready"
        else "⏳ قريباً (خريطة المحطات والمصادر التعليمية متاحة الآن)"
    )

    mermaid_lines: list[str] = ["```mermaid", "flowchart LR"]
    prev_node = f'PRE["قبل البدء: {prereq_text}"]'
    for idx, lvl in enumerate(levels, start=1):
        st_n = len(lvl["stations"])
        has_proj = " + مشروع" if lvl.get("project") else ""
        curr_id = f"L{idx}"
        curr_node = f'{curr_id}["المستوى {lvl["number"]}: {lvl["title_ar"]} ({st_n} محطات{has_proj})"]'
        mermaid_lines.append(f"    {prev_node} --> {curr_node}")
        prev_node = curr_id
    mermaid_lines.append(f'    {prev_node} --> NEXT["المسارات التالية"]')
    mermaid_lines.append("```")

    lines: list[str] = [
        AUTO_HEADER.rstrip("\n"),
        "[🏠 الرئيسية](../../README.md) · [🚀 ابدأ هنا](../../START-HERE.md) · [🧭 محطة صفر](../../00-station-zero/README.md) · [✅ متتبع التقدم](../../PROGRESS-TRACKER.md) · [🎓 الشهادات](../../CERTIFICATIONS.md)",
        "",
        "---",
        "",
        f"# المسار {num_str} — {track['title_ar']} | {track['title_en']}",
        "",
        f"> {track['summary_ar']}",
        "",
        "| البند | التفاصيل |",
        "| :--- | :--- |",
        f"| **المتطلب المسبق (قبل البدء)** | `{prereq_text}` *(راجع [محطة صفر](../../00-station-zero/README.md) عند الحاجة)* |",
        f"| **إجمالي المحطات** | `{track['station_count']}` محطة عبر `{level_count}` مستويات |",
        f"| **مشاريع المستويات** | `{project_count}` مشاريع تطبيقية (مشروع في نهاية كل مستوى) |",
        f"| **حالة المسار** | {track_status_text} |",
        f"| **نسخة الخريطة** | [تحميل الخريطة بصيغة PDF](../../{repo['pdf_path']}) |",
        "",
        "---",
        "",
        "## خريطة التدرج عبر المستويات",
        "",
        *mermaid_lines,
        "",
        "---",
        "",
    ]

    for level in levels:
        level_slug = level["slug"]
        lines.extend(
            [
                f"## {level['number']}. {level['title_ar']} — *{level['title_en']}*",
                "",
                "| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |",
                "| :-: | :--- | :--- | :-: | :--- | :-: | :---: |",
            ]
        )
        for st in level["stations"]:
            st_num = _format_unit_num(st["number"])
            st_slug = st["slug"]
            st_status = st["status"]
            fmt = FORMAT_LABELS[st["format"]]
            dur_str = format_duration_minutes(int(st["estimated_minutes"]))
            res_str = format_resources_inline(st["resources"])
            if st_status == "ready":
                title_cell = f"[{st['title_ar']} — **{st['title_en']}**]({level_slug}/{st_slug}/README.md)"
                colab_cell = (
                    colab_badge(colab_base, f"tracks/{track_slug}/{level_slug}/{st_slug}/notebook.ipynb")
                    if st["format"] == "colab_notebook"
                    else ("Lab" if st["format"] == "hands_on_lab" else "Worksheet")
                )
            else:
                title_cell = f"{st['title_ar']} — **{st['title_en']}**"
                colab_cell = "—"
            lines.append(
                f"| {st_num} | {title_cell} | {fmt} | {dur_str} | {res_str} | {colab_cell} | {unit_status_badge(st)} |"
            )

        proj = level.get("project")
        cert = level.get("certification")
        if proj:
            proj_title = f"{proj['title_ar']} — **{proj['title_en']}**"
            proj_dur = format_duration_minutes(int(proj["estimated_minutes"]))
            proj_tier = unit_status_badge(proj)
            if proj["status"] == "ready":
                proj_display = f"[{proj_title}]({level_slug}/{proj['slug']}/README.md) (`{proj_dur}` · {proj_tier})"
            else:
                proj_display = f"{proj_title} ({STATUS_LABELS[proj['status']]})"
        else:
            proj_display = "—"

        if cert:
            cert_badge = CERT_STATUS_LABELS[cert["status"]]
            if cert.get("url"):
                cert_display = f"[{cert['name']}]({cert['url']}) ({cert_badge})"
            else:
                cert_display = f"`{cert['name']}` ({cert_badge})"
        else:
            cert_display = "—"

        lines.extend(
            [
                "",
                f"> 🏁 **مشروع {level['title_ar']}:** {proj_display}  ",
                f"> 🎓 **الشهادة المقترحة:** {cert_display}",
                "",
                "---",
                "",
            ]
        )

    lines.extend(
        [
            "## مسارات مقترحة للمتابعة بعد الإتمام",
            "",
            *next_links,
            "",
        ]
    )
    return "\n".join(lines)


def render_progress_tracker(data: dict[str, Any]) -> str:
    """Generate PROGRESS-TRACKER.md."""
    sz = data["station_zero"]
    tracks = data["tracks"]
    total_sz = sum(len(g["modules"]) for g in sz["groups"])
    total_stations = sum(len(lvl["stations"]) for t in tracks for lvl in t["levels"])
    total_projects = sum(1 for t in tracks for lvl in t["levels"] if lvl.get("project"))

    sz_unit_word = "وحدة" if total_sz >= 11 else "وحدات"
    lines: list[str] = [
        AUTO_HEADER.rstrip("\n"),
        "[🏠 الرئيسية](README.md) · [🚀 ابدأ هنا](START-HERE.md) · [🧭 محطة صفر](00-station-zero/README.md) · [🎓 الشهادات](CERTIFICATIONS.md)",
        "",
        "---",
        "",
        "# متتبع التقدم الشخصي — SDC AI Roadmap Progress Tracker",
        "",
        f"> **الإجمالي:** `{total_sz}` {sz_unit_word} في محطة صفر · `{len(tracks)}` مسارات · `{total_stations}` محطة تخصصية · `{total_projects}` مشروعاً تطبيقياً.",
        "",
        "### طريقة استخدام متتبع التقدم",
        "1. أنشئ نسخة خاصة عبر **Fork** للمستودع إلى حسابك على GitHub (أو انسخ هذا الملف إلى مستودعك الشخصي).",
        "2. بدّل `[ ]` إلى `[x]` أمام كل محطة أو مشروع بعد قراءة الشرح وتطبيق دفتر Colab وإتمام الواجب العملي.",
        "3. أضف رابط حلك أو مشروعك بجانب اسم المشروع لتوثيق تقدمك وبناء معرض أعمالك (Portfolio).",
        "",
        "---",
        "",
        "## 00. محطة صفر — Station Zero",
        "",
    ]

    for group in sz["groups"]:
        lines.append(f"### {group['title_ar']} ({group['title_en']})")
        for mod in group["modules"]:
            label = f"{_format_unit_num(mod['number'])}. {mod['title_ar']} — {mod['title_en']}"
            if mod["status"] == "ready":
                lines.append(f"- [ ] [{label}](00-station-zero/{mod['slug']}/README.md)")
            else:
                lines.append(f"- [ ] {label} (`00-station-zero/{mod['slug']}`)")
        lines.append("")

    lines.extend(["---", ""])

    for track in tracks:
        t_slug = track["slug"]
        lines.append(
            f"## {track['number']:02d}. [{track['title_ar']} — {track['title_en']}](tracks/{t_slug}/README.md) (`{track['station_count']}` محطة)"
        )
        lines.append("")
        for level in track["levels"]:
            lines.append(f"### {level['title_ar']} ({level['title_en']})")
            for st in level["stations"]:
                st_label = f"{_format_unit_num(st['number'])}. {st['title_ar']} — {st['title_en']}"
                if st["status"] == "ready":
                    lines.append(f"- [ ] [{st_label}](tracks/{t_slug}/{level['slug']}/{st['slug']}/README.md)")
                else:
                    lines.append(f"- [ ] {st_label}")
            proj = level.get("project")
            if proj:
                proj_label = f"🏁 **مشروع المستوى:** {proj['title_ar']} — {proj['title_en']}"
                if proj["status"] == "ready":
                    lines.append(f"- [ ] [{proj_label}](tracks/{t_slug}/{level['slug']}/{proj['slug']}/README.md)")
                else:
                    lines.append(f"- [ ] {proj_label}")
            lines.append("")

    return "\n".join(lines)


def render_certifications(data: dict[str, Any]) -> str:
    """Generate CERTIFICATIONS.md."""
    tracks = data["tracks"]
    total_certs = sum(1 for t in tracks for lvl in t["levels"] if lvl.get("certification"))
    lines: list[str] = [
        AUTO_HEADER.rstrip("\n"),
        "[🏠 الرئيسية](README.md) · [🚀 ابدأ هنا](START-HERE.md) · [🧭 محطة صفر](00-station-zero/README.md) · [✅ متتبع التقدم](PROGRESS-TRACKER.md)",
        "",
        "---",
        "",
        "# دليل الشهادات المقترحة — SDC AI Roadmap Certifications",
        "",
        f"تضم خريطة الطريق `{total_certs}` شهادة مهنية مقترحة (شهادة بعد كل مستوى في كل مسار) لدعم توثيق المهارات العملية بعد إتمام مشاريع المستويات.",
        "",
        "> **ملاحظة:** جميع الروابط أدناه تقود مباشرةً إلى الصفحات الرسمية للجهات المانحة. يُنصح دائماً بمراجعة الصفحة الرسمية لكل شهادة للتحقق من أحدث رموز الاختبارات والرسوم وتحديثات المنهج قبل التسجيل.",
        "",
        "---",
        "",
        "## جدول الشهادات حسب المسار والمستوى",
        "",
    ]

    for track in tracks:
        t_slug = track["slug"]
        lines.extend(
            [
                f"### {track['number']:02d}. [{track['title_ar']} — {track['title_en']}](tracks/{t_slug}/README.md)",
                "",
                "| المستوى | مشروع المستوى المرتبط | الشهادة المقترحة | الحالة | ملاحظات |",
                "| :--- | :--- | :--- | :---: | :--- |",
            ]
        )
        for level in track["levels"]:
            proj = level.get("project")
            cert = level.get("certification")
            if not cert:
                continue
            if proj and proj["status"] == "ready":
                proj_cell = f"[{proj['title_en']}](tracks/{t_slug}/{level['slug']}/{proj['slug']}/README.md)"
            elif proj:
                proj_cell = proj["title_en"]
            else:
                proj_cell = "—"
            cert_cell = f"[{cert['name']}]({cert['url']})" if cert.get("url") else f"`{cert['name']}`"
            note_cell = cert.get("note_ar", "—")
            lines.append(
                f"| {level['title_ar']} ({level['title_en']}) | {proj_cell} | {cert_cell} | {CERT_STATUS_LABELS[cert['status']]} | {note_cell} |"
            )
        lines.append("")

    return "\n".join(lines)


def check_root_readme_parity(data: dict[str, Any], root: Path) -> list[str]:
    """Verify track station counts in root README.md stay synced with curriculum.yaml."""
    readme_path = root / "README.md"
    if not readme_path.is_file():
        return []
    text = readme_path.read_text(encoding="utf-8")
    issues: list[str] = []
    for tr in data["tracks"]:
        slug = tr["slug"]
        expected_stations = int(tr["station_count"])
        expected_projects = sum(1 for lvl in tr["levels"] if lvl.get("project"))
        pattern = re.compile(
            rf"tracks/{re.escape(slug)}/README\.md\)\s*\|\s*[^|]+\|\s*[^|]+\|\s*(\d+)\s*\|\s*(\d+)\s*\|"
        )
        m = pattern.search(text)
        if not m:
            issues.append(f"README.md missing table row for track {slug}")
            continue
        actual_st, actual_pr = int(m.group(1)), int(m.group(2))
        if actual_st != expected_stations or actual_pr != expected_projects:
            issues.append(
                f"README.md track {slug} counts ({actual_st} stations, {actual_pr} projects) "
                f"drift from curriculum.yaml ({expected_stations} stations, {expected_projects} projects)"
            )
    return issues


def build_outputs(data: dict[str, Any], root: Path) -> dict[Path, str]:
    """Build mapping of target file path -> rendered Markdown content."""
    track_map = {t["slug"]: t for t in data["tracks"]}
    outputs: dict[Path, str] = {
        root / "00-station-zero" / "README.md": render_station_zero_readme(data),
        root / "PROGRESS-TRACKER.md": render_progress_tracker(data),
        root / "CERTIFICATIONS.md": render_certifications(data),
    }
    for track in data["tracks"]:
        outputs[root / "tracks" / track["slug"] / "README.md"] = render_track_readme(
            data, track, track_map
        )
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync generated Markdown indexes from curriculum.yaml.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated files match curriculum.yaml without writing changes.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    data = load_curriculum(root)
    outputs = build_outputs(data, root)

    out_of_sync: list[Path] = []
    written = 0

    for path, expected in outputs.items():
        current = path.read_text(encoding="utf-8") if path.exists() else None
        if current != expected:
            out_of_sync.append(path)
            if not args.check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(expected, encoding="utf-8")
                written += 1

    parity_issues = check_root_readme_parity(data, root)

    if args.check:
        failed = False
        if out_of_sync:
            failed = True
            print("Generated index files are out of sync with curriculum.yaml:")
            for p in out_of_sync:
                print(f"  - {p.relative_to(root)}")
            print("Run: python3 scripts/sync_indexes.py")
        if parity_issues:
            failed = True
            print("Root README.md parity drift detected:")
            for issue in parity_issues:
                print(f"  - {issue}")
        if failed:
            return 1
        print(f"OK: All {len(outputs)} generated index files match curriculum.yaml (and README.md parity verified).")
        return 0

    if parity_issues:
        print("WARNING: Root README.md parity drift detected:")
        for issue in parity_issues:
            print(f"  - {issue}")
    print(f"Synced {len(outputs)} index files ({written} updated).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
