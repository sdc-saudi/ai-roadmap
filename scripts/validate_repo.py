#!/usr/bin/env python3
"""Validate repository structure, curriculum.yaml schema & DAG, anti-slop ratchet, links, Mermaid, tables, notebooks, and Python code."""

from __future__ import annotations

import ast
import contextlib
import difflib
import json
import re
import sys
from collections import defaultdict, deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import yaml

VALID_FORMATS = {"colab_notebook", "hands_on_lab", "case_study_worksheet"}
VALID_STATUSES = {"planned", "in_progress", "ready"}
VALID_CERT_STATUSES = {"pending_verification", "verified", "portfolio_recommended"}
VALID_RUNTIMES = {"cpu", "t4_gpu", "local_docker"}
VALID_TIERS = {1, 2, 3, 4}
UNIT_NUM_RE = re.compile(r"^\d{2}[a-z]$")

IGNORE_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    "_pages_docs",
    "_pages_site",
    "_forensic_audit",
}
TEMPLATE_DIR = "templates"

PYPI_TO_IMPORT: dict[str, str] = {
    "rank-bm25": "rank_bm25",
    "qdrant-client": "qdrant_client",
    "scikit-learn": "sklearn",
    "opencv-python-headless": "cv2",
    "opencv-python": "cv2",
    "pillow": "PIL",
    "pymupdf": "fitz",
    "sentence-transformers": "sentence_transformers",
    "opentelemetry-sdk": "opentelemetry",
    "prometheus-client": "prometheus_client",
    "pyyaml": "yaml",
    "scikit-image": "skimage",
    "beautifulsoup4": "bs4",
    "dbt-duckdb": "dbt",
    "python-dotenv": "dotenv",
    "pytest-asyncio": "pytest_asyncio",
    "mlflow-skinny": "mlflow",
}

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
FENCE_RE = re.compile(r"(```.*?```|~~~.*?~~~)", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
DISPLAY_MATH_RE = re.compile(r"\$\$.*?\$\$", re.DOTALL)
INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)[^$\n]+(?<!\$)\$(?!\$)")
HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+")
UNESCAPED_QUOTE_RE = re.compile(r'(?<!\\)"')
UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
FLOWCHART_ARROW_SPLIT_RE = re.compile(
    r"--\s+[^>\n]*?-->|-->\|[^|\n]*\||-->|-\.->\|[^|\n]*\||-\.->|==>\|[^|\n]*\||==>"
)
VALID_MERMAID_NODE_RE = re.compile(r"^[A-Za-z0-9_.-]+(?:\s*(?:\[|\(|\{|>).*)?$")
CLASS_SUFFIX_RE = re.compile(r":::[A-Za-z0-9_-]+$")

# Anti-slop fingerprints & Arabic prose hygiene regexes
STATION_NB_LEAK_RE = re.compile(r"Station\s+\d+\s+Notebook", re.IGNORECASE)
COMMENTED_ROUTE_RE = re.compile(
    r"^\s*#\s*@(?:app|router)\.(?:get|post|put|delete|patch)\b", re.MULTILINE
)
FAKE_HEALTHCHECK_RE = re.compile(
    r"HEALTHCHECK[^\n]*python3?\s+-c\s+['\"]print\(['\"]ok['\"]\)['\"]", re.IGNORECASE
)
ARABIC_TATWEEL_PREFIX_RE = re.compile(
    r"(?:^|[\s(\[«\"'،؛:])(?:لل|ال|ب|ل|ك)ـ\s*(?=[A-Za-z0-9`])"
)
ARABIC_ASCII_COMMA_RE = re.compile(r"[\u0600-\u06FF]\s*,|,\s*[\u0600-\u06FF]")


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


def _normalize_import_name(pkg_name: str) -> str:
    """Map a PyPI package requirement string to its top-level Python import name."""
    base = re.split(r"[<>=!~;\[\s]", pkg_name.strip(), maxsplit=1)[0].lower()
    if base in PYPI_TO_IMPORT:
        return PYPI_TO_IMPORT[base]
    return base.replace("-", "_")


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_unit_schema(
    item: dict[str, Any],
    canonical_slug: str,
    valid_slugs: set[str],
    errors: list[str],
    *,
    is_project: bool = False,
) -> None:
    """Validate Phase-0 required metadata fields on a unit or capstone project."""
    est = item.get("estimated_minutes")
    if not _is_int(est) or est <= 0:
        errors.append(f"{canonical_slug}: estimated_minutes must be a positive integer (got {est!r})")

    skills = item.get("skills")
    if not isinstance(skills, list) or not skills or not all(isinstance(s, str) and s.strip() for s in skills):
        errors.append(f"{canonical_slug}: skills must be a non-empty list of strings")

    tier = item.get("quality_tier")
    if not _is_int(tier) or tier not in VALID_TIERS:
        errors.append(f"{canonical_slug}: quality_tier must be in {{1, 2, 3, 4}} (got {tier!r})")

    runtime = item.get("colab_runtime")
    if runtime not in VALID_RUNTIMES:
        errors.append(
            f"{canonical_slug}: colab_runtime must be one of {sorted(VALID_RUNTIMES)} (got {runtime!r})"
        )

    req_libs = item.get("required_libraries")
    if not isinstance(req_libs, list) or not all(isinstance(lib, str) and lib.strip() for lib in req_libs):
        errors.append(f"{canonical_slug}: required_libraries must be a list of non-empty strings")

    prereqs = item.get("prerequisites")
    if not isinstance(prereqs, list) or not all(isinstance(p, str) for p in prereqs):
        errors.append(f"{canonical_slug}: prerequisites must be a list of canonical slug strings")
    else:
        for p in prereqs:
            if p == canonical_slug:
                errors.append(f"{canonical_slug}: cannot list itself in prerequisites")
            elif p not in valid_slugs:
                errors.append(f"{canonical_slug}: unknown prerequisite slug {p!r}")

    if not is_project:
        num = item.get("number")
        valid_num = (_is_int(num) and num >= 1) or (
            isinstance(num, str) and bool(UNIT_NUM_RE.fullmatch(num))
        )
        if not valid_num:
            errors.append(
                f"{canonical_slug}: number must be an integer >= 1 or match '^\\d{{2}}[a-z]$' (got {num!r})"
            )
        if item.get("format") not in VALID_FORMATS:
            errors.append(f"{canonical_slug}: invalid format {item.get('format')!r}")
    if item.get("status") not in VALID_STATUSES:
        errors.append(f"{canonical_slug}: invalid status {item.get('status')!r}")


def _detect_graph_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    """Return any directed cycles found in adjacency map graph (u -> {v, ...})."""
    nodes = set(graph.keys())
    for targets in graph.values():
        nodes.update(targets)

    # First quick Kahn check; if all nodes peel cleanly, 0 cycles
    indeg: dict[str, int] = {n: 0 for n in nodes}
    for targets in graph.values():
        for v in targets:
            indeg[v] = indeg.get(v, 0) + 1
    q = deque([n for n, d in indeg.items() if d == 0])
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in graph.get(u, ()):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if visited == len(nodes):
        return []

    # Extract concrete cycle(s) via DFS for clear error reporting
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    cycles: list[list[str]] = []

    def dfs(u: str) -> None:
        state[u] = 1
        stack.append(u)
        for v in sorted(graph.get(u, ())):
            st = state.get(v, 0)
            if st == 1:
                idx = stack.index(v)
                cycles.append(stack[idx:] + [v])
            elif st == 0:
                dfs(v)
        stack.pop()
        state[u] = 2

    for n in sorted(nodes):
        if state.get(n, 0) == 0:
            dfs(n)
    return cycles


def _extract_imports_from_ast(tree: ast.AST) -> set[str]:
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    return imports


def _find_unused_openai_env_vars(tree: ast.AST) -> list[str]:
    """Detect dead variables assigned os.getenv('OPENAI_API_KEY') / os.environ.get(...) and never loaded."""
    assigned: set[str] = set()
    loaded: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            func = node.value.func
            is_env_call = (
                isinstance(func, ast.Attribute)
                and func.attr in {"getenv", "get"}
                and node.value.args
                and isinstance(node.value.args[0], ast.Constant)
                and node.value.args[0].value == "OPENAI_API_KEY"
            )
            if is_env_call:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        assigned.add(tgt.id)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loaded.add(node.id)
    return sorted(assigned - loaded)


def _normalize_python_lines(source: str) -> list[str]:
    """Extract normalized non-blank, non-comment, non-magic Python lines for similarity checks."""
    out: list[str] = []
    for raw in source.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "!", "%")):
            continue
        # Strip trailing inline comments conservatively (outside simple quotes)
        out.append(re.sub(r"\s+", " ", line))
    return out


def _check_arabic_prose_hygiene(readme_path: Path, rel_label: str, errors: list[str]) -> None:
    """Enforce zero tatweel prefixes before Latin/code and zero ASCII commas in Arabic prose."""
    text = readme_path.read_text(encoding="utf-8")
    in_fence = False
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue

        # Tatweel prefix check before inline code/Latin (keep inline code intact to catch الـ`FastAPI`)
        no_urls = URL_RE.sub("", raw_line)
        if ARABIC_TATWEEL_PREFIX_RE.search(no_urls):
            errors.append(
                f"{rel_label}:{line_no}: Arabic tatweel prefix before Latin/code (e.g. الـ/بـ/لـ)"
            )

        # Strip markdown links' target URLs, inline code, math, HTML tags before checking ASCII comma
        prose = re.sub(r"(!?\[[^\]]*\])\([^)]+\)", r"\1", no_urls)
        prose = INLINE_CODE_RE.sub("", prose)
        prose = DISPLAY_MATH_RE.sub("", prose)
        prose = INLINE_MATH_RE.sub("", prose)
        prose = HTML_TAG_RE.sub("", prose)
        if ARABIC_ASCII_COMMA_RE.search(prose):
            errors.append(
                f"{rel_label}:{line_no}: ASCII comma ',' used in Arabic prose (use Arabic comma '،')"
            )


def _check_quality_tier1_ratchet(
    unit_dir: Path,
    root: Path,
    canonical_slug: str,
    fmt: str | None,
    required_libraries: list[str],
    errors: list[str],
) -> None:
    """Unconditionally enforce required_libraries AST imports and the full anti-slop ratchet on every quality_tier=1 unit."""
    rel_dir = unit_dir.relative_to(root).as_posix()

    # Collect AST imports across unit implementation .py files (examples/, starter/, src/, app/) and notebook.ipynb
    impl_py_files: list[Path] = []
    for sub in ("examples", "starter", "src", "app"):
        sub_dir = unit_dir / sub
        if sub_dir.is_dir():
            impl_py_files.extend(
                p for p in sorted(sub_dir.rglob("*.py")) if not any(part in IGNORE_DIRS for part in p.parts)
            )
    all_unit_py_files = [
        p for p in sorted(unit_dir.rglob("*.py")) if not any(part in IGNORE_DIRS for part in p.parts)
    ]

    found_imports: set[str] = set()
    py_sources: dict[Path, str] = {}
    for py_path in impl_py_files:
        src = py_path.read_text(encoding="utf-8")
        py_sources[py_path] = src
        try:
            tree = ast.parse(src, filename=str(py_path))
            found_imports.update(_extract_imports_from_ast(tree))
        except SyntaxError:
            pass

    nb_path = unit_dir / "notebook.ipynb"
    nb_data: dict[str, Any] | None = None
    nb_code_chunks: list[str] = []
    if nb_path.is_file():
        try:
            nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            nb_data = None
        if isinstance(nb_data, dict):
            for cell in nb_data.get("cells", []):
                if cell.get("cell_type") != "code":
                    continue
                raw_src = cell.get("source", [])
                joined = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)
                nb_code_chunks.append(joined)
                py_lines = [ln for ln in joined.splitlines() if not ln.lstrip().startswith(("!", "%"))]
                code_str = "\n".join(py_lines).strip()
                if code_str:
                    with contextlib.suppress(SyntaxError):
                        found_imports.update(_extract_imports_from_ast(ast.parse(code_str)))

    # Gate 0 (ALL quality_tier: 1 units): verify every required_library is imported
    for req_lib in required_libraries:
        expected_mod = _normalize_import_name(req_lib)
        if expected_mod not in found_imports:
            errors.append(
                f"{canonical_slug}: quality_tier=1 declares required_libraries={req_lib!r} "
                f"(import '{expected_mod}') but it is never imported in unit code/notebook"
            )

    # Strict Ratchet Gate 1 & 2: Notebook multi-line arrays & saved execution outputs
    if fmt == "colab_notebook" and isinstance(nb_data, dict):
        cells = nb_data.get("cells", [])
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        non_empty_outputs = 0
        executed_count = 0

        for idx, cell in enumerate(cells):
            src_field = cell.get("source")
            if isinstance(src_field, str) and "\n" in src_field:
                errors.append(
                    f"{rel_dir}/notebook.ipynb cell {idx}: single-string source dump banned (use multi-line JSON array)"
                )
            elif (
                isinstance(src_field, list)
                and len(src_field) == 1
                and isinstance(src_field[0], str)
                and "\n" in src_field[0].rstrip("\n")
            ):
                errors.append(
                    f"{rel_dir}/notebook.ipynb cell {idx}: single-element multi-line source dump banned (split lines into JSON array)"
                )

        for cell in code_cells:
            ec = cell.get("execution_count")
            if _is_int(ec) and ec >= 1:
                executed_count += 1
            outs = cell.get("outputs")
            if isinstance(outs, list) and len(outs) > 0:
                non_empty_outputs += 1

        if code_cells and executed_count == 0:
            errors.append(
                f"{rel_dir}/notebook.ipynb: quality_tier=1 notebook must contain executed code cells (execution_count >= 1)"
            )
        if code_cells and non_empty_outputs == 0:
            errors.append(
                f"{rel_dir}/notebook.ipynb: quality_tier=1 notebook must contain at least one non-empty saved output"
            )

        # Strict Ratchet Gate 3: < 70% normalized similarity between notebook.ipynb and examples/*.py
        nb_norm_lines = _normalize_python_lines("\n".join(nb_code_chunks))
        examples_dir = unit_dir / "examples"
        if examples_dir.is_dir() and len(nb_norm_lines) >= 5:
            combined_ex_lines: list[str] = []
            for ex_py in sorted(examples_dir.rglob("*.py")):
                if any(part in IGNORE_DIRS for part in ex_py.parts):
                    continue
                ex_lines = _normalize_python_lines(ex_py.read_text(encoding="utf-8"))
                combined_ex_lines.extend(ex_lines)
                if len(ex_lines) >= 5:
                    ratio = difflib.SequenceMatcher(None, nb_norm_lines, ex_lines).ratio()
                    if ratio >= 0.70:
                        errors.append(
                            f"{rel_dir}: notebook.ipynb vs {ex_py.relative_to(unit_dir).as_posix()} "
                            f"normalized similarity is {ratio:.1%} (>= 70% verbatim cloning ban)"
                        )
            if len(combined_ex_lines) >= 5:
                combined_ratio = difflib.SequenceMatcher(None, nb_norm_lines, combined_ex_lines).ratio()
                if combined_ratio >= 0.70:
                    errors.append(
                        f"{rel_dir}: notebook.ipynb vs combined examples/*.py "
                        f"normalized similarity is {combined_ratio:.1%} (>= 70% verbatim cloning ban)"
                    )

        # Check notebook code cells for slop fingerprints
        combined_nb_code = "\n".join(
            ln for chunk in nb_code_chunks for ln in chunk.splitlines() if not ln.lstrip().startswith(("!", "%"))
        )
        if COMMENTED_ROUTE_RE.search(combined_nb_code):
            errors.append(f"{rel_dir}/notebook.ipynb: banned commented-out route decorator (# @app.post/...)")
        if FAKE_HEALTHCHECK_RE.search(combined_nb_code):
            errors.append(f"{rel_dir}/notebook.ipynb: banned fake HEALTHCHECK python -c print('ok')")
        try:
            dead_keys = _find_unused_openai_env_vars(ast.parse(combined_nb_code))
            if dead_keys:
                errors.append(
                    f"{rel_dir}/notebook.ipynb: banned unused OPENAI_API_KEY env variable(s): {dead_keys}"
                )
        except SyntaxError:
            pass

    # Strict Ratchet Gate 4 & 5: Zero Station XX Notebook leaks & slop fingerprints in .py / Dockerfile*
    for py_path in all_unit_py_files:
        src = py_sources.get(py_path) or py_path.read_text(encoding="utf-8")
        py_rel = py_path.relative_to(root).as_posix()
        if STATION_NB_LEAK_RE.search(src):
            errors.append(f"{py_rel}: banned 'Station XX Notebook' print leak")
        if COMMENTED_ROUTE_RE.search(src):
            errors.append(f"{py_rel}: banned commented-out route decorator (# @app.post/...)")
        if FAKE_HEALTHCHECK_RE.search(src):
            errors.append(f"{py_rel}: banned fake HEALTHCHECK python -c print('ok')")
        try:
            dead_keys = _find_unused_openai_env_vars(ast.parse(src, filename=str(py_path)))
            if dead_keys:
                errors.append(f"{py_rel}: banned unused OPENAI_API_KEY env variable(s): {dead_keys}")
        except SyntaxError:
            pass

    for df_path in sorted(unit_dir.rglob("Dockerfile*")):
        if df_path.is_file() and not any(part in IGNORE_DIRS for part in df_path.parts):
            df_txt = df_path.read_text(encoding="utf-8", errors="replace")
            if FAKE_HEALTHCHECK_RE.search(df_txt):
                errors.append(
                    f"{df_path.relative_to(root).as_posix()}: banned fake HEALTHCHECK python -c print('ok')"
                )

    # Strict Ratchet Gate 6: Non-empty tests/test_*.py directory
    tests_dir = unit_dir / "tests"
    if not tests_dir.is_dir():
        tests_dir = unit_dir / "starter" / "tests"
    test_files = sorted(tests_dir.glob("test_*.py")) if tests_dir.is_dir() else []
    has_real_test = False
    for tf in test_files:
        tf_txt = tf.read_text(encoding="utf-8")
        if re.search(r"^\s*(?:async\s+)?def\s+test_", tf_txt, re.MULTILINE):
            has_real_test = True
            break
    if not test_files or not has_real_test:
        errors.append(
            f"{rel_dir}: quality_tier=1 unit must include a non-empty tests/test_*.py suite with test_* functions"
        )

    # Strict Ratchet Gate 7: Arabic prose hygiene on README.md (and worksheet.md for case studies)
    readme_path = unit_dir / "README.md"
    if readme_path.is_file():
        _check_arabic_prose_hygiene(readme_path, readme_path.relative_to(root).as_posix(), errors)
    if fmt == "case_study_worksheet":
        worksheet_path = unit_dir / "worksheet.md"
        if worksheet_path.is_file():
            _check_arabic_prose_hygiene(worksheet_path, worksheet_path.relative_to(root).as_posix(), errors)


def validate_manifest(data: dict[str, Any], root: Path, errors: list[str]) -> dict[str, int]:
    """Validate curriculum.yaml schema, dynamic counts, DAG acyclicity, structural completeness, and anti-slop ratchet."""
    repo = data.get("repo", {})
    colab_base = repo.get("colab_base", "")
    if not colab_base.startswith("https://colab.research.google.com/github/"):
        errors.append("curriculum.yaml: repo.colab_base must start with https://colab.research.google.com/github/")

    pdf_rel = repo.get("pdf_path", "")
    if not pdf_rel or not (root / pdf_rel).is_file():
        errors.append(f"curriculum.yaml: missing repo.pdf_path file: {pdf_rel}")

    # Pass 1: Collect all canonical slugs so prerequisite references can be validated strictly
    sz_groups = data.get("station_zero", {}).get("groups", [])
    tracks = data.get("tracks", [])

    valid_slugs: set[str] = {"00-station-zero"}
    track_slugs: set[str] = set()
    for grp in sz_groups:
        for mod in grp.get("modules", []):
            slug = mod.get("slug", "")
            if slug:
                valid_slugs.add(f"00-station-zero/{slug}")
    for track in tracks:
        t_slug = track.get("slug", "")
        if t_slug:
            valid_slugs.add(t_slug)
            track_slugs.add(t_slug)
        for lvl in track.get("levels", []):
            l_slug = lvl.get("slug", "")
            for st in lvl.get("stations", []):
                s_slug = st.get("slug", "")
                if t_slug and l_slug and s_slug:
                    valid_slugs.add(f"tracks/{t_slug}/{l_slug}/{s_slug}")
            proj = lvl.get("project")
            if proj and proj.get("slug") and t_slug and l_slug:
                valid_slugs.add(f"tracks/{t_slug}/{l_slug}/{proj['slug']}")

    # Graph containers for DAG acyclicity enforcement
    track_graph: dict[str, set[str]] = defaultdict(set)
    unit_graph: dict[str, set[str]] = defaultdict(set)

    # Validate Station Zero
    sz_modules: list[dict[str, Any]] = []
    sz_slugs: set[str] = set()
    tier1_count = 0
    strict_tier1_count = 0

    for grp in sz_groups:
        for mod in grp.get("modules", []):
            sz_modules.append(mod)
            slug = mod.get("slug", "")
            canonical = f"00-station-zero/{slug}"
            if slug in sz_slugs:
                errors.append(f"Duplicate Station Zero slug: {slug}")
            sz_slugs.add(slug)

            _validate_unit_schema(mod, canonical, valid_slugs, errors)

            # Structural containment: completing SZ module feeds into 00-station-zero
            unit_graph[canonical].add("00-station-zero")
            for p in mod.get("prerequisites", []) if isinstance(mod.get("prerequisites"), list) else []:
                if isinstance(p, str) and p in valid_slugs:
                    unit_graph[p].add(canonical)

            for res in mod.get("resources", []):
                if not str(res.get("url", "")).startswith("https://"):
                    errors.append(f"Station Zero {slug}: invalid resource URL {res.get('url')}")

            unit_dir = root / "00-station-zero" / slug
            if mod.get("status") == "ready":
                _check_ready_unit(
                    unit_dir,
                    mod["format"],
                    f"{colab_base}/00-station-zero/{slug}/notebook.ipynb",
                    errors,
                )
                if mod.get("quality_tier") == 1:
                    tier1_count += 1
                    strict_tier1_count += 1
                    _check_quality_tier1_ratchet(
                        unit_dir,
                        root,
                        canonical,
                        mod["format"],
                        mod.get("required_libraries", []),
                        errors=errors,
                    )

    if len(sz_modules) == 0:
        errors.append("curriculum.yaml: station_zero must define at least 1 module")
    if len(tracks) == 0:
        errors.append("curriculum.yaml: tracks must define at least 1 track")
    if len(track_slugs) != len(tracks):
        errors.append("Duplicate track slugs found in curriculum.yaml")

    total_levels = 0
    total_stations = 0
    total_projects = 0
    total_certs = 0

    for track in tracks:
        t_slug = track.get("slug", "")
        if "target_phase" in track:
            errors.append(f"Track {t_slug}: orphaned 'target_phase' field must be removed")
        if track.get("status") not in VALID_STATUSES:
            errors.append(f"Track {t_slug}: invalid status {track.get('status')}")

        prereq_label = track.get("prerequisites_label")
        if prereq_label is not None and (not isinstance(prereq_label, str) or not prereq_label.strip()):
            errors.append(f"Track {t_slug}: prerequisites_label must be a non-empty string")

        t_prereq_tracks = track.get("prerequisite_tracks", [])
        if not isinstance(t_prereq_tracks, list) or not all(isinstance(p, str) for p in t_prereq_tracks):
            errors.append(f"Track {t_slug}: prerequisite_tracks must be a list of track slugs")
        else:
            for pt in t_prereq_tracks:
                if pt == t_slug:
                    errors.append(f"Track {t_slug}: cannot list itself in prerequisite_tracks")
                elif pt not in track_slugs:
                    errors.append(f"Track {t_slug}: unknown prerequisite_track {pt!r}")
                else:
                    track_graph[pt].add(t_slug)
                    unit_graph[pt].add(t_slug)

        t_prereqs = track.get("prerequisites", [])
        if not isinstance(t_prereqs, list) or not all(isinstance(p, str) for p in t_prereqs):
            errors.append(f"Track {t_slug}: prerequisites must be a list of canonical slug strings")
        else:
            for p in t_prereqs:
                if p == t_slug:
                    errors.append(f"Track {t_slug}: cannot list itself in prerequisites")
                elif p not in valid_slugs:
                    errors.append(f"Track {t_slug}: unknown prerequisite slug {p!r}")
                else:
                    unit_graph[p].add(t_slug)
                    if p in track_slugs:
                        track_graph[p].add(t_slug)

        t_next = track.get("next_tracks", [])
        if not isinstance(t_next, list) or not all(isinstance(n, str) for n in t_next):
            errors.append(f"Track {t_slug}: next_tracks must be a list of track slugs")
        else:
            for nt in t_next:
                if nt == t_slug:
                    errors.append(f"Track {t_slug}: cannot list itself in next_tracks")
                elif nt not in track_slugs:
                    errors.append(f"Track {t_slug}: unknown next_track {nt!r}")
                else:
                    track_graph[t_slug].add(nt)

        levels = track.get("levels", [])
        if len(levels) == 0:
            errors.append(f"Track {t_slug}: must define at least 1 level")
        total_levels += len(levels)

        seen_station_slugs: set[str] = set()
        seen_project_slugs: set[str] = set()
        track_station_count = 0

        for lvl in levels:
            l_slug = lvl.get("slug", "")
            stations = lvl.get("stations", [])
            if len(stations) == 0:
                errors.append(f"Track {t_slug}/{l_slug}: level must define at least 1 station")

            for st in stations:
                track_station_count += 1
                total_stations += 1
                s_slug = st.get("slug", "")
                canonical = f"tracks/{t_slug}/{l_slug}/{s_slug}"
                if s_slug in seen_station_slugs:
                    errors.append(f"Track {t_slug}: duplicate station slug {s_slug}")
                seen_station_slugs.add(s_slug)

                _validate_unit_schema(st, canonical, valid_slugs, errors)
                unit_graph[canonical].add(t_slug)
                for p in st.get("prerequisites", []) if isinstance(st.get("prerequisites"), list) else []:
                    if isinstance(p, str) and p in valid_slugs:
                        unit_graph[p].add(canonical)

                for res in st.get("resources", []):
                    if not str(res.get("url", "")).startswith("https://"):
                        errors.append(f"Station {t_slug}/{s_slug}: invalid resource URL {res.get('url')}")

                unit_dir = root / "tracks" / t_slug / l_slug / s_slug
                if st.get("status") == "ready":
                    _check_ready_unit(
                        unit_dir,
                        st["format"],
                        f"{colab_base}/tracks/{t_slug}/{l_slug}/{s_slug}/notebook.ipynb",
                        errors,
                    )
                    if st.get("quality_tier") == 1:
                        tier1_count += 1
                        strict_tier1_count += 1
                        _check_quality_tier1_ratchet(
                            unit_dir,
                            root,
                            canonical,
                            st["format"],
                            st.get("required_libraries", []),
                            errors=errors,
                        )

            proj = lvl.get("project")
            cert = lvl.get("certification")
            if proj:
                total_projects += 1
                p_slug = proj.get("slug", "")
                p_canonical = f"tracks/{t_slug}/{l_slug}/{p_slug}"
                if p_slug in seen_project_slugs:
                    errors.append(f"Track {t_slug}: duplicate project slug {p_slug}")
                seen_project_slugs.add(p_slug)

                _validate_unit_schema(proj, p_canonical, valid_slugs, errors, is_project=True)
                unit_graph[p_canonical].add(t_slug)
                for p in proj.get("prerequisites", []) if isinstance(proj.get("prerequisites"), list) else []:
                    if isinstance(p, str) and p in valid_slugs:
                        unit_graph[p].add(p_canonical)

                if proj.get("status") == "ready":
                    proj_dir = root / "tracks" / t_slug / l_slug / p_slug
                    proj_readme = proj_dir / "README.md"
                    if not proj_readme.is_file():
                        errors.append(f"Ready project missing README.md: {proj_readme.relative_to(root)}")
                    elif cert and cert.get("name"):
                        cert_name = str(cert["name"]).strip()
                        if cert_name and cert_name not in proj_readme.read_text(encoding="utf-8"):
                            errors.append(
                                f"Ready project missing exact certification.name ({cert_name!r}): "
                                f"{proj_readme.relative_to(root)}"
                            )
                    starter_dir = proj_dir / "starter"
                    if not starter_dir.is_dir() or not any(starter_dir.iterdir()):
                        errors.append(f"Ready project missing non-empty starter/: {proj_dir.relative_to(root)}")
                    if proj.get("quality_tier") == 1:
                        tier1_count += 1
                        strict_tier1_count += 1
                        starter_readme = starter_dir / "README.md"
                        if not starter_readme.is_file():
                            errors.append(f"{p_canonical}: quality_tier=1 project missing starter/README.md")
                        else:
                            _check_arabic_prose_hygiene(
                                starter_readme, starter_readme.relative_to(root).as_posix(), errors
                            )
                        has_manifest = (starter_dir / "pyproject.toml").is_file() or (
                            starter_dir / "requirements.txt"
                        ).is_file()
                        if not has_manifest:
                            errors.append(
                                f"{p_canonical}: quality_tier=1 project missing starter/pyproject.toml or starter/requirements.txt"
                            )
                        starter_impl_py = (
                            [
                                p
                                for p in sorted(starter_dir.rglob("*.py"))
                                if not any(
                                    part in IGNORE_DIRS or part == "tests"
                                    for part in p.relative_to(starter_dir).parts
                                )
                                and not p.name.startswith("test_")
                                and p.name != "conftest.py"
                            ]
                            if starter_dir.is_dir()
                            else []
                        )
                        if not starter_impl_py:
                            errors.append(
                                f"{p_canonical}: quality_tier=1 project must contain at least 1 non-test .py file under starter/"
                            )
                        _check_quality_tier1_ratchet(
                            proj_dir,
                            root,
                            p_canonical,
                            None,
                            proj.get("required_libraries", []),
                            errors=errors,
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

    if total_stations == 0:
        errors.append("curriculum.yaml: total track stations must be > 0")
    if total_projects == 0:
        errors.append("curriculum.yaml: total capstone projects must be > 0")
    if total_certs == 0:
        errors.append("curriculum.yaml: total certifications must be > 0")

    # Enforce strict Acyclic DAG on both track-level graph and full unit-level graph
    for cycle in _detect_graph_cycles(track_graph):
        errors.append(f"Circular track dependency detected: {' -> '.join(cycle)}")
    for cycle in _detect_graph_cycles(unit_graph):
        errors.append(f"Circular prerequisite DAG detected: {' -> '.join(cycle)}")

    return {
        "station_zero": len(sz_modules),
        "tracks": len(tracks),
        "levels": total_levels,
        "stations": total_stations,
        "projects": total_projects,
        "certs": total_certs,
        "tier1": tier1_count,
        "strict_tier1": strict_tier1_count,
    }


def _check_ready_unit(unit_dir: Path, fmt: str, expected_colab_url: str, errors: list[str]) -> None:
    """Ensure a ready station/module has its required structural artifacts and Colab link."""
    readme = unit_dir / "README.md"
    assignment = unit_dir / "assignment.md"
    if not readme.is_file():
        errors.append(f"Ready unit missing README.md: {readme}")
    if not assignment.is_file():
        errors.append(f"Ready unit missing assignment.md: {assignment}")
    if fmt in {"colab_notebook", "hands_on_lab"}:
        examples_dir = unit_dir / "examples"
        if not examples_dir.is_dir() or not any(
            p.is_file() and not p.name.startswith(".") for p in examples_dir.rglob("*")
        ):
            errors.append(f"Ready {fmt} unit missing non-empty examples/: {unit_dir}")
    if fmt == "case_study_worksheet":
        worksheet = unit_dir / "worksheet.md"
        if not worksheet.is_file():
            errors.append(f"Ready case_study_worksheet unit missing worksheet.md: {worksheet}")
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
                if stripped.startswith(("```mermaid", "~~~mermaid")):
                    in_mermaid = True
                    mermaid_start = line_no
                    diagram_type = ""
                    block_count += 1
                continue

            if stripped.startswith(("```", "~~~")):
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
            raw_src = cell.get("source", [])
            src = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)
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
    print(
        f"Tier 1 Verified Labs : {stats['tier1']} "
        f"({stats['strict_tier1']} strict Proof-of-Build, 0 exemptions)"
    )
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
