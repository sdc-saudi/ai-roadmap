#!/usr/bin/env python3
"""Rate-limited external URL, YouTube oEmbed, sync parity, and link-duplication checker.

Uses Python stdlib + PyYAML only so scheduled CI workflows stay fast and self-contained.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import yaml

ROOT_MD_FILES = [
    "YOUTUBE-PLAYLISTS.md",
    "CERTIFICATIONS.md",
    "README.md",
    "START-HERE.md",
]

IGNORE_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    "_pages_docs",
    "_pages_site",
    "_forensic_audit",
    "templates",
}

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

SOFT_404_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b404\b",
        r"page\s+not\s+found",
        r"couldn['’]t\s+find\s+(?:that|this|the)\s+page",
        r"could\s+not\s+find\s+(?:that|this|the)\s+page",
        r"this\s+page\s+doesn['’]t\s+exist",
        r"page\s+does\s+not\s+exist",
        r"has\s+been\s+removed",
        r"content\s+is\s+not\s+available",
        r"file\s+not\s+found",
    )
]

URL_EXTRACT_RE = re.compile(r"https?://[^\s\)\]\>\"'`]+")


class _TitleH1Parser(HTMLParser):
    """Lightweight stdlib HTML parser capturing <title> and first <h1> text."""

    def __init__(self) -> None:
        super().__init__()
        self._in_title = False
        self._in_h1 = False
        self.title_parts: list[str] = []
        self.h1_parts: list[str] = []
        self._got_h1 = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = True
        elif t == "h1" and not self._got_h1:
            self._in_h1 = True

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        elif t == "h1" and self._in_h1:
            self._in_h1 = False
            self._got_h1 = True

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._in_h1:
            self.h1_parts.append(data)

    @property
    def title(self) -> str:
        return " ".join("".join(self.title_parts).split())[:300]

    @property
    def h1(self) -> str:
        return " ".join("".join(self.h1_parts).split())[:300]


class DomainRateLimiter:
    """Thread-safe per-domain polite rate limiter."""

    def __init__(self, min_interval: float = 0.35) -> None:
        self.min_interval = min_interval
        self._global_lock = threading.Lock()
        self._domain_locks: dict[str, threading.Lock] = {}
        self._last_request: dict[str, float] = {}

    def wait(self, domain: str) -> None:
        with self._global_lock:
            lock = self._domain_locks.get(domain)
            if lock is None:
                lock = threading.Lock()
                self._domain_locks[domain] = lock
        with lock:
            now = time.monotonic()
            last = self._last_request.get(domain, 0.0)
            interval = 0.45 if ("youtube.com" in domain or "youtu.be" in domain) else self.min_interval
            delta = now - last
            if delta < interval:
                time.sleep(interval - delta)
            self._last_request[domain] = time.monotonic()


def clean_url(raw: str) -> str:
    """Strip trailing punctuation accidentally captured around URLs."""
    url = raw.strip()
    while url and url[-1] in ".,;:!?'\"`>]}":
        if url[-1] == ")" and url.count("(") >= url.count(")"):
            break
        url = url[:-1]
    while url.endswith(")") and url.count(")") > url.count("("):
        url = url[:-1]
    return url


def normalize_youtube_key(url: str) -> str | None:
    """Return canonical youtube:video:<id> or youtube:playlist:<id> key if URL is YouTube."""
    try:
        p = urllib.parse.urlparse(url)
    except ValueError:
        return None
    host = p.netloc.lower().removeprefix("www.")
    if host in {"youtube.com", "m.youtube.com"}:
        qs = urllib.parse.parse_qs(p.query)
        if p.path == "/watch" and "v" in qs:
            return f"youtube:video:{qs['v'][0]}"
        if p.path == "/playlist" and "list" in qs:
            return f"youtube:playlist:{qs['list'][0]}"
    if host == "youtu.be" and p.path.strip("/"):
        return f"youtube:video:{p.path.strip('/').split('/')[0]}"
    return None


def classify_url(url: str) -> str:
    low = url.lower()
    if any(tok in low for tok in ("127.0.0.1", "localhost", "[::1", "0.0.0.0", "example.com")):
        return "ignored"
    try:
        p = urllib.parse.urlparse(url)
    except ValueError:
        return "ignored"
    host = p.netloc.lower()
    path = p.path.lower()
    if not host or "[" in host and "]" not in host:
        return "ignored"
    if host == "img.shields.io" or (host == "colab.research.google.com" and "colab-badge.svg" in path):
        return "badge"
    if host == "colab.research.google.com" and "/github/" in path:
        return "colab"
    if host in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}:
        return "youtube"
    return "web"


def collect_repo_urls(repo_root: Path) -> dict[str, Any]:
    """Collect URLs from curriculum.yaml and tracked Markdown files."""
    manifest = yaml.safe_load((repo_root / "curriculum.yaml").read_text(encoding="utf-8"))

    yaml_resource_urls: list[str] = []
    cert_urls: list[str] = []
    all_urls: dict[str, list[str]] = {}

    def record(url: str, source: str) -> None:
        u = clean_url(url)
        if not u.startswith(("http://", "https://")):
            return
        all_urls.setdefault(u, []).append(source)

    for grp in manifest.get("station_zero", {}).get("groups", []):
        for mod in grp.get("modules", []):
            src = f"curriculum.yaml:00-station-zero/{mod['slug']}"
            for res in mod.get("resources", []):
                u = clean_url(str(res.get("url", "")))
                if u:
                    yaml_resource_urls.append(u)
                    record(u, src)

    for tr in manifest.get("tracks", []):
        for lvl in tr.get("levels", []):
            for st in lvl.get("stations", []):
                src = f"curriculum.yaml:tracks/{tr['slug']}/{lvl['slug']}/{st['slug']}"
                for res in st.get("resources", []):
                    u = clean_url(str(res.get("url", "")))
                    if u:
                        yaml_resource_urls.append(u)
                        record(u, src)
            cert = lvl.get("certification", {})
            if cert and cert.get("url"):
                cu = clean_url(str(cert["url"]))
                cert_urls.append(cu)
                record(cu, f"curriculum.yaml:cert:{tr['slug']}/{lvl['slug']}")

    # Markdown files
    md_files: list[Path] = []
    for name in ROOT_MD_FILES:
        p = repo_root / name
        if p.is_file():
            md_files.append(p)
    for folder in ("00-station-zero", "tracks"):
        base = repo_root / folder
        if base.is_dir():
            for p in sorted(base.rglob("*.md")):
                if any(part in IGNORE_DIRS for part in p.parts):
                    continue
                md_files.append(p)

    yt_in_units: dict[str, set[str]] = {}
    yt_in_playlists: set[str] = set()

    for fp in md_files:
        rel = fp.relative_to(repo_root).as_posix()
        in_fence = False
        for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip().startswith(("```", "~~~")):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            clean_line = re.sub(r"`[^`\n]+`", "", line)
            for m in URL_EXTRACT_RE.finditer(clean_line):
                u = clean_url(m.group(0))
                record(u, rel)
                yt_key = normalize_youtube_key(u)
                if yt_key:
                    if rel == "YOUTUBE-PLAYLISTS.md":
                        yt_in_playlists.add(yt_key)
                    elif rel.startswith(("00-station-zero/", "tracks/")):
                        yt_in_units.setdefault(yt_key, set()).add(rel)

    unique_yaml = set(yaml_resource_urls)
    dup_ratio = (len(yaml_resource_urls) / len(unique_yaml)) if unique_yaml else 0.0
    missing_from_playlists = sorted(set(yt_in_units.keys()) - yt_in_playlists)

    colab_base = str(manifest.get("repo", {}).get("colab_base", "")).rstrip("/")
    colab_prefix = f"{colab_base}/" if colab_base else ""
    colab_urls_checked = 0
    missing_local_colab: list[dict[str, Any]] = []
    if colab_prefix:
        for u in sorted(all_urls):
            if classify_url(u) == "colab" and u.startswith(colab_prefix):
                colab_urls_checked += 1
                rel_nb = urllib.parse.unquote(u[len(colab_prefix) :])
                if not (repo_root / rel_nb).is_file():
                    missing_local_colab.append({"url": u, "rel_path": rel_nb, "sources": sorted(set(all_urls[u]))[:3]})

    return {
        "all_urls": all_urls,
        "yaml_resource_total": len(yaml_resource_urls),
        "yaml_resource_unique": len(unique_yaml),
        "yaml_dup_ratio": round(dup_ratio, 2),
        "top_reused_yaml_urls": Counter(yaml_resource_urls).most_common(10),
        "missing_youtube_in_playlists": [
            {"key": k, "units": sorted(yt_in_units[k])} for k in missing_from_playlists
        ],
        "colab_urls_checked": colab_urls_checked,
        "missing_local_colab": missing_local_colab,
    }


def _fetch_url(
    url: str, timeout: float = 15.0, max_bytes: int = 131_072
) -> tuple[int | None, str, bytes, str | None]:
    """Perform an HTTP GET using stdlib urllib with browser User-Agent."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        },
        method="GET",
    )
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            status = getattr(resp, "status", resp.getcode())
            final_url = resp.geturl()
            body = resp.read(max_bytes)
            return status, final_url, body, None
    except urllib.error.HTTPError as exc:
        body = b""
        with contextlib.suppress(Exception):
            body = exc.read(16_384)
        return exc.code, exc.geturl() or url, body, None
    except Exception as exc:
        return None, url, b"", f"{type(exc).__name__}: {exc}"


def verify_single_url(url: str, limiter: DomainRateLimiter) -> dict[str, Any]:
    """Verify either a YouTube URL (via oEmbed) or general web URL."""
    kind = classify_url(url)
    parsed = urllib.parse.urlparse(url)
    domain = parsed.netloc.lower()

    if kind == "youtube":
        oembed_url = "https://www.youtube.com/oembed?format=json&url=" + urllib.parse.quote(url, safe="")
        status: int | None = None
        err: str | None = None
        body = b""
        for attempt in range(2):
            limiter.wait("www.youtube.com")
            status, _final, body, err = _fetch_url(oembed_url, timeout=12.0, max_bytes=32_768)
            if status in (429, 500, 502, 503, 504) and attempt == 0:
                time.sleep(2.0)
                continue
            break
        title = ""
        if status == 200 and body:
            with contextlib.suppress(json.JSONDecodeError):
                title = str(json.loads(body.decode("utf-8", errors="replace")).get("title", ""))
        verdict = "ok" if status == 200 else ("dead_youtube" if status in (400, 401, 403, 404) else "error")
        return {"url": url, "kind": "youtube", "status": status, "title": title, "error": err, "verdict": verdict}

    # General web URL
    status = None
    final_url = url
    body = b""
    err = None
    for attempt in range(2):
        limiter.wait(domain)
        status, final_url, body, err = _fetch_url(url)
        if status in (429, 500, 502, 503, 504) and attempt == 0:
            time.sleep(2.0)
            continue
        break

    title = ""
    h1 = ""
    if body:
        parser = _TitleH1Parser()
        try:
            parser.feed(body.decode("utf-8", errors="replace"))
            title = parser.title
            h1 = parser.h1
        except Exception:
            pass

    header_text = f"{title} | {h1}"
    soft_404 = bool(
        status == 200
        and any(pat.search(header_text) for pat in SOFT_404_PATTERNS)
        and any(k in header_text.lower() for k in ("404", "not found", "doesn't exist", "removed"))
    )

    if status is None:
        verdict = "conn_error"
    elif status >= 500:
        verdict = "server_5xx"
    elif status in (404, 410):
        verdict = "dead_404"
    elif status in (403, 429):
        verdict = "waf_or_ratelimit"
    elif status >= 400:
        verdict = "dead_4xx"
    elif soft_404:
        verdict = "soft_404"
    else:
        verdict = "ok"

    return {
        "url": url,
        "kind": "web",
        "status": status,
        "final_url": final_url,
        "title": title,
        "error": err,
        "verdict": verdict,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Check external links, YouTube oEmbed, and curriculum duplication.")
    parser.add_argument("--offline", action="store_true", help="Skip live HTTP checks; audit duplication & YouTube parity only.")
    parser.add_argument("--max-dup-ratio", type=float, default=3.0, help="Maximum allowed curriculum.yaml URL reuse ratio.")
    parser.add_argument("--enforce-dup-ratio", action="store_true", help="Exit 1 if curriculum.yaml duplication ratio exceeds --max-dup-ratio.")
    parser.add_argument("--enforce-yt-parity", action="store_true", help="Exit 1 if unit YouTube links are missing from YOUTUBE-PLAYLISTS.md.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent HTTP worker threads (default: 8).")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write JSON report.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    collected = collect_repo_urls(repo_root)

    all_urls: dict[str, list[str]] = collected["all_urls"]
    checkable = sorted(u for u in all_urls if classify_url(u) in {"web", "youtube"})

    print("=== SDC AI Roadmap Link Audit Summary ===")
    print(f"Total unique URLs found    : {len(all_urls)} ({len(checkable)} web/YouTube checkable)")
    print(
        f"curriculum.yaml reuse ratio: {collected['yaml_dup_ratio']}x "
        f"({collected['yaml_resource_total']} placements / {collected['yaml_resource_unique']} unique URLs)"
    )
    print(f"Missing in YOUTUBE-PLAYLISTS: {len(collected['missing_youtube_in_playlists'])}")
    print(
        f"Local Colab notebooks      : {collected['colab_urls_checked']} verified "
        f"({len(collected['missing_local_colab'])} missing)"
    )

    results: list[dict[str, Any]] = []
    dead_results: list[dict[str, Any]] = []

    if not args.offline:
        limiter = DomainRateLimiter(min_interval=0.35)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(verify_single_url, u, limiter): u for u in checkable}
            for fut in concurrent.futures.as_completed(futures):
                res = fut.result()
                results.append(res)
                if res["verdict"] in {"dead_404", "dead_4xx", "server_5xx", "soft_404", "dead_youtube"}:
                    dead_results.append(res)

        verdict_counts = Counter(r["verdict"] for r in results)
        print("Live check verdicts        :", dict(sorted(verdict_counts.items())))
        if dead_results:
            print(f"\nBroken / Dead URLs ({len(dead_results)}):")
            for r in sorted(dead_results, key=lambda x: (x["verdict"], x["url"])):
                print(f"  - [{r['verdict']} HTTP={r['status']}] {r['url']} (used in {all_urls[r['url']][:2]})")

    if args.json_out:
        report = {
            "summary": {
                "total_unique_urls": len(all_urls),
                "checkable_urls": len(checkable),
                "yaml_dup_ratio": collected["yaml_dup_ratio"],
                "missing_youtube_count": len(collected["missing_youtube_in_playlists"]),
                "dead_count": len(dead_results),
            },
            "missing_youtube_in_playlists": collected["missing_youtube_in_playlists"],
            "dead_results": dead_results,
            "results": results,
        }
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    exit_code = 0
    if dead_results:
        exit_code = 1
    if collected["missing_local_colab"]:
        print(f"\nFAILED: {len(collected['missing_local_colab'])} Colab URL(s) point to missing local notebooks:")
        for item in collected["missing_local_colab"]:
            print(f"  - {item['rel_path']} (referenced in {item['sources']})")
        exit_code = 1
    if args.enforce_dup_ratio and collected["yaml_dup_ratio"] >= args.max_dup_ratio:
        print(
            f"\nFAILED: curriculum.yaml URL duplication ratio {collected['yaml_dup_ratio']}x "
            f">= threshold {args.max_dup_ratio}x"
        )
        exit_code = 1
    if args.enforce_yt_parity and collected["missing_youtube_in_playlists"]:
        print(
            f"\nFAILED: {len(collected['missing_youtube_in_playlists'])} YouTube link(s) missing from YOUTUBE-PLAYLISTS.md"
        )
        exit_code = 1

    if exit_code == 0:
        print("\nPASSED: Link audit completed with 0 fatal failures.")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
