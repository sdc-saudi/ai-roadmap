#!/usr/bin/env python3
"""Validate repository structure, curriculum.yaml, links, Mermaid, tables, certs, notebooks, and Python code."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import unquote

import yaml

VALID_FORMATS = {"colab_notebook", "hands_on_lab", "case_study_worksheet"}
VALID_STATUSES = {"planned", "in_progress", "ready"}
VALID_CERT_STATUSES = {"pending_verification", "verified", "portfolio_recommended"}

IGNORE_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", "_pages_docs", "_pages_site"}
TEMPLATE_DIR = "templates"

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
FENCE_RE = re.compile(r"(```.*?```|~~~.*?~~~)", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
UNESCAPED_QUOTE_RE = re.compile(r'(?<!\\)"')
UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
FLOWCHART_ARROW_SPLIT_RE = re.compile(
    r"--\s+[^>\n]*?-->|-->\|[^|\n]*\||-->|-\.->\|[^|\n]*\||-\.->|==>\|[^|\n]*\||==>"
)
VALID_MERMAID_NODE_RE = re.compile(r"^[A-Za-z0-9_.-]+(?:\s*(?:\[|\(|\{|>).*)?$")
CLASS_SUFFIX_RE = re.compile(r":::[A-Za-z0-9_-]+$")


def strip_code(markdown_text: str) -> str:
    """Remove fenced code blocks and inline code spans before scanning links."""
    cleaned = FENCE_RE.sub("", markdown_text)
    return INLINE_CODE_RE.sub("", cleaned)


def iter_non_template_markdown(root: Path) -> Iterator[Path]:
    """Yield all non-template Markdown files inside the repository."""
    for md_path in sorted(root.rglob("*.md")):
        rel_parts = md_path.relative_to(root).parts
        if any(part in IGNORE_DIRS for part in rel_parts):
            continue
        if rel_parts[0] == TEMPLATE_DIR:
            continue
        yield md_path


def _split_top_level_amp(expr: str) -> list[str]:
    """Split a Mermaid node expression on '&' only outside brackets/braces/parens."""
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(expr):
        if ch in "([{":
            depth += 1
        elif ch in ")]}" and depth > 0:
            depth -= 1
        elif ch == "&" and depth == 0:
            parts.append(expr[start:idx])
            start = idx + 1
    parts.append(expr[start:])
    return parts


def validate_manifest(data: dict[str, Any], root: Path, errors: list[str]) -> dict[str, int]:
    """Validate curriculum.yaml schema, counts, uniqueness, ready-item files, and capstone certs."""
    repo = data.get("repo", {})
    colab_base = repo.get("colab_base", "")
    if not colab_base.startswith("https://colab.research.google.com/github/"):
        errors.append("curriculum.yaml: repo.colab_base must start with https://colab.research.google.com/github/")

    pdf_rel = repo.get("pdf_path", "")
    if not pdf_rel or not (root / pdf_rel).is_file():
        errors.append(f"curriculum.yaml: missing repo.pdf_path file: {pdf_rel}")

    sz_groups = data.get("station_zero", {}).get("groups", [])
    sz_modules: list[dict[str, Any]] = []
    sz_slugs: set[str] = set()
    for grp in sz_groups:
        for mod in grp.get("modules", []):
            sz_modules.append(mod)
            slug = mod.get("slug", "")
            if slug in sz_slugs:
                errors.append(f"Duplicate Station Zero slug: {slug}")
            sz_slugs.add(slug)
            if mod.get("format") not in VALID_FORMATS:
                errors.append(f"Station Zero {slug}: invalid format {mod.get('format')}")
            if mod.get("status") not in VALID_STATUSES:
                errors.append(f"Station Zero {slug}: invalid status {mod.get('status')}")
            for res in mod.get("resources", []):
                if not str(res.get("url", "")).startswith("https://"):
                    errors.append(f"Station Zero {slug}: invalid resource URL {res.get('url')}")
            if mod.get("status") == "ready":
                _check_ready_unit(
                    root / "00-station-zero" / slug,
                    mod["format"],
                    f"{colab_base}/00-station-zero/{slug}/notebook.ipynb",
                    errors,
                )

    if len(sz_modules) != 10:
        errors.append(f"Expected 10 Station Zero modules, found {len(sz_modules)}")

    tracks = data.get("tracks", [])
    if len(tracks) != 8:
        errors.append(f"Expected 8 tracks, found {len(tracks)}")

    track_slugs = {t.get("slug", "") for t in tracks}
    if len(track_slugs) != len(tracks):
        errors.append("Duplicate track slugs found in curriculum.yaml")

    total_levels = 0
    total_stations = 0
    total_projects = 0
    total_certs = 0

    for track in tracks:
        t_slug = track.get("slug", "")
        if track.get("status") not in VALID_STATUSES:
            errors.append(f"Track {t_slug}: invalid status {track.get('status')}")
        for nt in track.get("next_tracks", []):
            if nt not in track_slugs:
                errors.append(f"Track {t_slug}: unknown next_track {nt}")

        levels = track.get("levels", [])
        if len(levels) != 4:
            errors.append(f"Track {t_slug}: expected 4 levels, found {len(levels)}")
        total_levels += len(levels)

        seen_station_slugs: set[str] = set()
        seen_project_slugs: set[str] = set()
        track_station_count = 0

        for lvl in levels:
            l_slug = lvl.get("slug", "")
            for st in lvl.get("stations", []):
                track_station_count += 1
                total_stations += 1
                s_slug = st.get("slug", "")
                if s_slug in seen_station_slugs:
                    errors.append(f"Track {t_slug}: duplicate station slug {s_slug}")
                seen_station_slugs.add(s_slug)

                if st.get("format") not in VALID_FORMATS:
                    errors.append(f"Station {t_slug}/{s_slug}: invalid format {st.get('format')}")
                if st.get("status") not in VALID_STATUSES:
                    errors.append(f"Station {t_slug}/{s_slug}: invalid status {st.get('status')}")
                for res in st.get("resources", []):
                    if not str(res.get("url", "")).startswith("https://"):
                        errors.append(f"Station {t_slug}/{s_slug}: invalid resource URL {res.get('url')}")
                if st.get("status") == "ready":
                    _check_ready_unit(
                        root / "tracks" / t_slug / l_slug / s_slug,
                        st["format"],
                        f"{colab_base}/tracks/{t_slug}/{l_slug}/{s_slug}/notebook.ipynb",
                        errors,
                    )

            proj = lvl.get("project")
            cert = lvl.get("certification")
            if proj:
                total_projects += 1
                p_slug = proj.get("slug", "")
                if p_slug in seen_project_slugs:
                    errors.append(f"Track {t_slug}: duplicate project slug {p_slug}")
                seen_project_slugs.add(p_slug)
                if proj.get("status") not in VALID_STATUSES:
                    errors.append(f"Project {t_slug}/{p_slug}: invalid status {proj.get('status')}")
                if proj.get("status") == "ready":
                    proj_readme = root / "tracks" / t_slug / l_slug / p_slug / "README.md"
                    if not proj_readme.is_file():
                        errors.append(f"Ready project missing README.md: {proj_readme.relative_to(root)}")
                    elif cert and cert.get("name"):
                        cert_name = str(cert["name"]).strip()
                        if cert_name and cert_name not in proj_readme.read_text(encoding="utf-8"):
                            errors.append(
                                f"Ready project missing exact certification.name ({cert_name!r}): "
                                f"{proj_readme.relative_to(root)}"
                            )

            if cert:
                total_certs += 1
                if cert.get("status") not in VALID_CERT_STATUSES:
                    errors.append(f"Cert {t_slug}/{l_slug}: invalid status {cert.get('status')}")
                if cert.get("status") == "verified" and not str(cert.get("url", "")).startswith("https://"):
                    errors.append(f"Cert {t_slug}/{l_slug}: verified cert missing https:// url")

        if track_station_count != track.get("station_count"):
            errors.append(
                f"Track {t_slug}: station_count={track.get('station_count')} does not match actual {track_station_count}"
            )

    if total_stations != 159:
        errors.append(f"Expected 159 total track stations, found {total_stations}")
    if total_projects != 32:
        errors.append(f"Expected 32 total projects, found {total_projects}")
    if total_certs != 32:
        errors.append(f"Expected 32 total certifications, found {total_certs}")

    return {
        "station_zero": len(sz_modules),
        "tracks": len(tracks),
        "levels": total_levels,
        "stations": total_stations,
        "projects": total_projects,
        "certs": total_certs,
    }


def _check_ready_unit(unit_dir: Path, fmt: str, expected_colab_url: str, errors: list[str]) -> None:
    """Ensure a ready station/module has its required files and Colab link."""
    readme = unit_dir / "README.md"
    assignment = unit_dir / "assignment.md"
    if not readme.is_file():
        errors.append(f"Ready unit missing README.md: {readme}")
    if not assignment.is_file():
        errors.append(f"Ready unit missing assignment.md: {assignment}")
    if fmt == "colab_notebook":
        nb = unit_dir / "notebook.ipynb"
        if not nb.is_file():
            errors.append(f"Ready Colab unit missing notebook.ipynb: {nb}")
        if readme.is_file():
            text = readme.read_text(encoding="utf-8")
            if expected_colab_url not in text:
                errors.append(f"Ready README missing expected Colab URL ({expected_colab_url}): {readme}")


def validate_markdown_links(root: Path, errors: list[str]) -> tuple[int, int]:
    """Check all relative links across non-template Markdown files."""
    md_files = 0
    links_checked = 0
    root_resolved = root.resolve()

    for md_path in iter_non_template_markdown(root):
        md_files += 1
        content = strip_code(md_path.read_text(encoding="utf-8"))
        for match in LINK_RE.finditer(content):
            raw_target = match.group(1).strip()
            if not raw_target:
                continue
            target = raw_target.split()[0].strip("<>")
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            if "<" in target or ">" in target:
                continue

            links_checked += 1
            path_part = unquote(target.split("#", 1)[0].split("?", 1)[0])
            if not path_part:
                continue
            resolved = (md_path.parent / path_part).resolve()
            if root_resolved not in resolved.parents and resolved != root_resolved:
                errors.append(f"{md_path.relative_to(root)}: link escapes repo root -> {target}")
                continue
            if not resolved.exists():
                errors.append(f"{md_path.relative_to(root)}: broken relative link -> {target}")

    return md_files, links_checked


def validate_mermaid_blocks(root: Path, errors: list[str]) -> int:
    """Validate Mermaid fenced blocks for unbalanced quotes and stripped-brace node arrows."""
    block_count = 0
    for md_path in iter_non_template_markdown(root):
        rel = md_path.relative_to(root)
        lines = md_path.read_text(encoding="utf-8").splitlines()
        in_mermaid = False
        mermaid_start = 0
        diagram_type = ""

        for line_no, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not in_mermaid:
                if stripped.startswith("```mermaid") or stripped.startswith("~~~mermaid"):
                    in_mermaid = True
                    mermaid_start = line_no
                    diagram_type = ""
                    block_count += 1
                continue

            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_mermaid = False
                continue

            if not stripped or stripped.startswith("%%"):
                continue

            if not diagram_type:
                diagram_type = stripped.split()[0]
                continue

            if len(UNESCAPED_QUOTE_RE.findall(stripped)) % 2 != 0:
                errors.append(
                    f"{rel}:{line_no}: Mermaid unbalanced double quote (use <br/> inside single-line quoted labels)"
                )
                continue

            if diagram_type in ("flowchart", "graph"):
                no_quotes = re.sub(r'"[^"]*"', '""', stripped)
                if "-->" not in no_quotes:
                    continue
                segments = FLOWCHART_ARROW_SPLIT_RE.split(no_quotes)
                for seg_idx, segment in enumerate(segments):
                    expr = segment.strip()
                    if not expr:
                        errors.append(f"{rel}:{line_no}: Mermaid malformed arrow expression -> {stripped}")
                        continue
                    for sub in _split_top_level_amp(expr):
                        node = CLASS_SUFFIX_RE.sub("", sub.strip()).strip()
                        if not VALID_MERMAID_NODE_RE.match(node):
                            role = "source" if seg_idx == 0 else "target"
                            errors.append(
                                f"{rel}:{line_no}: Mermaid invalid {role} node syntax ({node!r}) -> {stripped}"
                            )

        if in_mermaid:
            errors.append(f"{rel}:{mermaid_start}: Unclosed ```mermaid code block")

    return block_count


def validate_markdown_tables(root: Path, errors: list[str]) -> int:
    """Validate that Markdown table rows match their header unescaped '|' column count."""
    table_count = 0
    for md_path in iter_non_template_markdown(root):
        rel = md_path.relative_to(root)
        lines = md_path.read_text(encoding="utf-8").splitlines()
        fence_marker: str | None = None
        header_pipes: int | None = None
        header_line = 0

        for line_no, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith(("```", "~~~")):
                marker = stripped[:3]
                if fence_marker is None:
                    fence_marker = marker
                elif fence_marker == marker:
                    fence_marker = None
                header_pipes = None
                continue
            if fence_marker is not None:
                continue

            if stripped.startswith("|") and stripped.endswith("|") and len(stripped) >= 2:
                pipes = len(UNESCAPED_PIPE_RE.findall(stripped))
                if header_pipes is None:
                    header_pipes = pipes
                    header_line = line_no
                    table_count += 1
                elif pipes != header_pipes:
                    errors.append(
                        f"{rel}:{line_no}: Markdown table row has {pipes} unescaped '|' "
                        f"(expected {header_pipes} matching header at line {header_line})"
                    )
            else:
                header_pipes = None

    return table_count


def validate_notebooks(root: Path, errors: list[str]) -> int:
    """Validate JSON structure and Python syntax in all .ipynb files."""
    count = 0
    for nb_path in sorted(root.rglob("*.ipynb")):
        rel_parts = nb_path.relative_to(root).parts
        if any(part in IGNORE_DIRS for part in rel_parts):
            continue
        count += 1
        try:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"{nb_path.relative_to(root)}: invalid JSON ({exc})")
            continue

        if nb.get("nbformat", 0) < 4:
            errors.append(f"{nb_path.relative_to(root)}: nbformat must be >= 4")
        cells = nb.get("cells")
        if not isinstance(cells, list) or not cells:
            errors.append(f"{nb_path.relative_to(root)}: cells must be a non-empty list")
            continue

        for idx, cell in enumerate(cells):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            py_lines = [
                line
                for line in src.splitlines()
                if not line.lstrip().startswith(("!", "%"))
            ]
            code = "\n".join(py_lines).strip()
            if not code:
                continue
            try:
                ast.parse(code)
            except SyntaxError as exc:
                errors.append(
                    f"{nb_path.relative_to(root)} cell {idx}: Python syntax error ({exc})"
                )
    return count


def validate_python_files(root: Path, errors: list[str]) -> int:
    """Validate Python syntax in all .py files."""
    count = 0
    for py_path in sorted(root.rglob("*.py")):
        rel_parts = py_path.relative_to(root).parts
        if any(part in IGNORE_DIRS for part in rel_parts):
            continue
        count += 1
        try:
            ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        except SyntaxError as exc:
            errors.append(f"{py_path.relative_to(root)}: Python syntax error ({exc})")
    return count


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    errors: list[str] = []

    manifest_path = root / "curriculum.yaml"
    if not manifest_path.is_file():
        print("ERROR: curriculum.yaml not found at repository root.")
        return 1

    with manifest_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    stats = validate_manifest(data, root, errors)
    md_files, links_checked = validate_markdown_links(root, errors)
    mermaid_blocks = validate_mermaid_blocks(root, errors)
    table_count = validate_markdown_tables(root, errors)
    nb_count = validate_notebooks(root, errors)
    py_count = validate_python_files(root, errors)

    print("=== SDC AI Roadmap Validation Summary ===")
    print(f"Station Zero modules : {stats['station_zero']}")
    print(f"Tracks               : {stats['tracks']}")
    print(f"Levels               : {stats['levels']}")
    print(f"Track stations       : {stats['stations']}")
    print(f"Capstone projects    : {stats['projects']}")
    print(f"Certifications       : {stats['certs']}")
    print(f"Markdown files       : {md_files} ({links_checked} relative links verified)")
    print(f"Mermaid blocks       : {mermaid_blocks}")
    print(f"Markdown tables      : {table_count}")
    print(f"Notebooks (.ipynb)   : {nb_count}")
    print(f"Python files (.py)   : {py_count}")

    if errors:
        print(f"\nFAILED with {len(errors)} error(s):")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("\nPASSED: All checks succeeded with 0 errors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
