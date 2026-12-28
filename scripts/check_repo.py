#!/usr/bin/env python3
"""Deterministic conformance check for the mbicz/dgx repository.

Enforces the repository's intended shape:
  - Clean root layout (README.md, CHANGELOG.md, LICENSE, NOTICE, benchmarks/, scripts/)
  - Winner-only README.md (no duplicated changelog, no dated report list, no secondary lanes)
  - Reverse-chronological CHANGELOG.md indexing every benchmarks/<YYYY-MM-DD>-<slug>/ report
  - Qualified project@vX.Y.Z version identifiers everywhere (no ambiguous bare vX.Y.Z)
  - Valid JSON receipts, valid relative Markdown links, and no private-host leaks

Usage:
  python3 scripts/check_repo.py            # validate this repository
  python3 scripts/check_repo.py --self-test # also verify negative mutations fail
"""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

REQUIRED_ROOT_FILES = ("README.md", "CHANGELOG.md", "LICENSE", "NOTICE")
REQUIRED_ROOT_DIRS = ("benchmarks", "scripts")
ALLOWED_ROOT_ENTRIES = {
    *REQUIRED_ROOT_FILES,
    *REQUIRED_ROOT_DIRS,
    ".git",
    ".github",
    ".gitignore",
}
ALLOWED_BENCHMARK_ENTRIES = {"README.md", "data", "assets"}

ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
WINNER_HEADING_RE = re.compile(r"^## Current winner \((\d{4}-\d{2}-\d{2})\)\s*$", re.M)
QUALIFIED_VERSION_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9._-]*@v\d+\.\d+(?:\.\d+)?\b")
BARE_VERSION_RE = re.compile(r"(?<![A-Za-z0-9@._/-])v\d+\.\d+(?:\.\d+)?\b")
CHANGELOG_HEADING_RE = re.compile(r"^## (\d{4}-\d{2}-\d{2}) — (.+)\s*$")
BENCHMARK_DIR_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})-[a-z0-9]+(?:-[a-z0-9]+)*$")
MD_LINK_RE = re.compile(r"\]\(([^)#\s]+)")
URL_OR_LINK_TARGET_RE = re.compile(r"\]\([^)]+\)|https?://\S+")

SECONDARY_LANE_PATTERNS = (
    re.compile(r"\bon-demand lane\b", re.I),
    re.compile(r"\bsecondary lane\b", re.I),
    re.compile(r"\bbackup lane\b", re.I),
    re.compile(r"^\|\s*\*\*GLP\b", re.M),
)

PRIVATE_LEAK_PATTERNS = (
    (re.compile(r"/Users/"), "local macOS path (/Users/)"),
    (re.compile(r"/home/"), "local Linux home path (/home/)"),
    (re.compile(r"\b192\.168\.\d+\.\d+\b"), "private LAN IP (192.168.x.x)"),
    (re.compile(r"\b10\.200\.\d+\.\d+\b"), "private RoCE IP (10.200.x.x)"),
    (re.compile(r"\.ts\.net\b"), "Tailscale hostname (.ts.net)"),
    (re.compile(r"\.internal\b"), "internal DNS name (.internal)"),
    (re.compile(r"\bgx10-(?:5cc5|e185)\b", re.I), "internal host identifier"),
)


def parse_iso_date(raw: str) -> date | None:
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return None


def extract_h2_section(text: str, heading_re: re.Pattern[str]) -> str | None:
    match = heading_re.search(text)
    if not match:
        return None
    rest = text[match.end() :]
    next_h2 = re.search(r"^## ", rest, re.M)
    return rest[: next_h2.start()] if next_h2 else rest


def check_repo(root: Path) -> list[str]:
    errors: list[str] = []
    root = root.resolve()

    # 1. Top-level layout
    for name in REQUIRED_ROOT_FILES:
        if not (root / name).is_file():
            errors.append(f"layout: missing required root file '{name}'")
    for name in REQUIRED_ROOT_DIRS:
        if not (root / name).is_dir():
            errors.append(f"layout: missing required root directory '{name}/'")
    if (root / "changelog.d").exists():
        errors.append("layout: forbidden legacy directory 'changelog.d/' exists")
    for entry in sorted(root.iterdir()):
        if entry.name not in ALLOWED_ROOT_ENTRIES:
            errors.append(f"layout: unexpected top-level entry '{entry.name}'")

    # 2. benchmarks/ structure
    benchmarks_dir = root / "benchmarks"
    benchmark_dirs: list[Path] = []
    if benchmarks_dir.is_dir():
        for entry in sorted(benchmarks_dir.iterdir()):
            if not entry.is_dir():
                errors.append(f"benchmarks: unexpected non-directory '{entry.relative_to(root)}'")
                continue
            m = BENCHMARK_DIR_RE.match(entry.name)
            if not m or parse_iso_date(m.group(1)) is None:
                errors.append(
                    f"benchmarks: directory '{entry.name}' must match YYYY-MM-DD-<kebab-slug>"
                )
                continue
            benchmark_dirs.append(entry)

            readme_path = entry / "README.md"
            if not readme_path.is_file():
                errors.append(f"benchmarks: missing '{entry.name}/README.md'")
            else:
                content = readme_path.read_text(encoding="utf-8")
                if not content.lstrip().startswith("# "):
                    errors.append(f"benchmarks: '{entry.name}/README.md' must start with '# ' title")

            for child in sorted(entry.iterdir()):
                if child.name not in ALLOWED_BENCHMARK_ENTRIES:
                    errors.append(
                        f"benchmarks: unexpected entry '{child.relative_to(root)}' "
                        f"(allowed: {sorted(ALLOWED_BENCHMARK_ENTRIES)})"
                    )

            data_dir = entry / "data"
            if data_dir.exists():
                if not data_dir.is_dir():
                    errors.append(f"benchmarks: '{data_dir.relative_to(root)}' must be a directory")
                else:
                    for data_file in sorted(data_dir.rglob("*")):
                        if data_file.is_dir():
                            continue
                        if data_file.suffix != ".json":
                            errors.append(
                                f"benchmarks: non-JSON file '{data_file.relative_to(root)}' in data/"
                            )
                            continue
                        try:
                            json.loads(data_file.read_text(encoding="utf-8"))
                        except json.JSONDecodeError as exc:
                            errors.append(
                                f"benchmarks: invalid JSON '{data_file.relative_to(root)}': {exc}"
                            )

    # 3. CHANGELOG.md conformance
    changelog_path = root / "CHANGELOG.md"
    newest_changelog_date: date | None = None
    linked_benchmarks: set[str] = set()
    if changelog_path.is_file():
        lines = changelog_path.read_text(encoding="utf-8").splitlines()
        entries: list[tuple[int, str, date | None, list[str]]] = []
        current_idx: int | None = None

        for lineno, line in enumerate(lines, 1):
            if line.startswith("## "):
                m = CHANGELOG_HEADING_RE.match(line)
                if not m:
                    errors.append(
                        f"CHANGELOG.md:{lineno}: H2 heading must match '## YYYY-MM-DD — <title>'"
                    )
                    current_idx = None
                    continue
                d = parse_iso_date(m.group(1))
                if d is None:
                    errors.append(f"CHANGELOG.md:{lineno}: invalid ISO date '{m.group(1)}'")
                entries.append((lineno, m.group(1), d, []))
                current_idx = len(entries) - 1
            elif current_idx is not None:
                entries[current_idx][3].append(line)

        if not entries:
            errors.append("CHANGELOG.md: must contain at least one dated '## YYYY-MM-DD — ...' entry")

        prev_date: date | None = None
        for lineno, date_str, parsed_date, body_lines in entries:
            if parsed_date is not None:
                if newest_changelog_date is None:
                    newest_changelog_date = parsed_date
                if prev_date is not None and parsed_date > prev_date:
                    errors.append(
                        f"CHANGELOG.md:{lineno}: entries must be newest-first "
                        f"({date_str} appears after {prev_date.isoformat()})"
                    )
                prev_date = parsed_date

            body = "\n".join(body_lines)
            entry_reports = re.findall(
                r"\]\((benchmarks/([0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+)/README\.md)\)",
                body,
            )
            if not entry_reports:
                errors.append(
                    f"CHANGELOG.md:{lineno}: entry must link to a report under "
                    "'benchmarks/<YYYY-MM-DD>-<slug>/README.md'"
                )
            for rel_path, slug in entry_reports:
                linked_benchmarks.add(slug)
                if not (root / rel_path).is_file():
                    errors.append(f"CHANGELOG.md:{lineno}: linked report '{rel_path}' does not exist")

        for bdir in benchmark_dirs:
            if bdir.name not in linked_benchmarks:
                errors.append(
                    f"CHANGELOG.md: benchmark directory 'benchmarks/{bdir.name}/' is not indexed"
                )

    # 4. README.md conformance (winner-only, no duplicated changelog)
    readme_path = root / "README.md"
    if readme_path.is_file():
        readme = readme_path.read_text(encoding="utf-8")

        winner_matches = list(WINNER_HEADING_RE.finditer(readme))
        if len(winner_matches) != 1:
            errors.append(
                "README.md: must contain exactly one '## Current winner (YYYY-MM-DD)' heading"
            )
        else:
            winner_date_str = winner_matches[0].group(1)
            winner_date = parse_iso_date(winner_date_str)
            if winner_date is None:
                errors.append(f"README.md: invalid Current winner date '{winner_date_str}'")
            elif newest_changelog_date is not None and winner_date > newest_changelog_date:
                errors.append(
                    f"README.md: Current winner date ({winner_date_str}) is newer than latest "
                    f"CHANGELOG.md entry ({newest_changelog_date.isoformat()})"
                )

            winner_section = extract_h2_section(readme, WINNER_HEADING_RE) or ""
            if not QUALIFIED_VERSION_RE.search(winner_section):
                errors.append(
                    "README.md: Current winner section must identify the winning build as "
                    "'<Name>@vX.Y.Z' (e.g. 'ArcFlash@v1.6.1')"
                )
            for pat in SECONDARY_LANE_PATTERNS:
                if pat.search(winner_section):
                    errors.append(
                        f"README.md: Current winner section must only describe the winner "
                        f"(matched forbidden pattern {pat.pattern!r})"
                    )

        if re.search(r"^##\s+Changelog\b", readme, re.M | re.I):
            errors.append("README.md: must not duplicate a '## Changelog' section (link CHANGELOG.md)")

        if re.search(r"benchmarks/\d{4}-\d{2}-\d{2}-", readme):
            errors.append(
                "README.md: must not enumerate dated benchmark reports (link CHANGELOG.md and benchmarks/)"
            )

        for lineno, line in enumerate(readme.splitlines(), 1):
            if WINNER_HEADING_RE.match(line):
                continue
            dates_on_line = ISO_DATE_RE.findall(URL_OR_LINK_TARGET_RE.sub("", line))
            if dates_on_line:
                errors.append(
                    f"README.md:{lineno}: dated entries belong in CHANGELOG.md, not README.md "
                    f"(found {dates_on_line})"
                )

        required_readme_links = (
            "CHANGELOG.md",
            "benchmarks/",
            "scripts/sparkdash_replay.py",
            "scripts/check_repo.py",
            "LICENSE",
            "NOTICE",
        )
        readme_links = set(MD_LINK_RE.findall(readme))
        for target in required_readme_links:
            if target not in readme_links:
                errors.append(f"README.md: missing required link to '{target}'")

    # 5. Global markdown checks: qualified versions, links, legacy refs, public hygiene
    for md in sorted(root.rglob("*.md")):
        if ".git" in md.parts:
            continue
        rel = md.relative_to(root)
        text = md.read_text(encoding="utf-8")

        if "changelog.d" in text:
            errors.append(f"{rel}: stale reference to removed 'changelog.d'")

        for lineno, line in enumerate(text.splitlines(), 1):
            cleaned = URL_OR_LINK_TARGET_RE.sub("", line)
            bare_versions = BARE_VERSION_RE.findall(cleaned)
            if bare_versions:
                errors.append(
                    f"{rel}:{lineno}: unqualified version token(s) {bare_versions} "
                    "(use '<Name>@vX.Y.Z', e.g. 'ArcFlash@v1.6.1')"
                )
            for pat, desc in PRIVATE_LEAK_PATTERNS:
                if pat.search(line):
                    errors.append(f"{rel}:{lineno}: public hygiene violation: {desc}")

        for target in MD_LINK_RE.findall(text):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md.parent / target).resolve()
            try:
                resolved.relative_to(root)
            except ValueError:
                errors.append(f"{rel}: relative link '{target}' escapes repository root")
                continue
            if not resolved.exists():
                errors.append(f"{rel}: broken relative link '{target}'")

    return errors


def run_self_test(repo_root: Path) -> int:
    """Verify live repo passes and every key non-conforming mutation fails."""
    live_errors = check_repo(repo_root)
    if live_errors:
        print("SELF-TEST ABORTED: live repository currently fails:", file=sys.stderr)
        for err in live_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    mutations: list[tuple[str, callable]] = [
        (
            "re-introducing changelog.d/",
            lambda r: (r / "changelog.d").mkdir(),
        ),
        (
            "repeating ## Changelog in README.md",
            lambda r: (r / "README.md").write_text(
                (r / "README.md").read_text() + "\n## Changelog\n- 2026-12-28 item\n"
            ),
        ),
        (
            "adding secondary on-demand GLP lane to README.md winner section",
            lambda r: (r / "README.md").write_text(
                (r / "README.md").read_text().replace(
                    "### Measured live performance",
                    "| **On-demand lane** | GLP |\n\n### Measured live performance",
                )
            ),
        ),
        (
            "using unqualified bare v1.6.1 in README.md",
            lambda r: (r / "README.md").write_text(
                (r / "README.md").read_text().replace("ArcFlash@v1.6.1", "v1.6.1", 1)
            ),
        ),
        (
            "adding orphan benchmark directory not indexed in CHANGELOG.md",
            lambda r: (
                (r / "benchmarks/2026-12-29-orphan").mkdir(),
                (r / "benchmarks/2026-12-29-orphan/README.md").write_text("# Orphan\n"),
            ),
        ),
        (
            "putting CHANGELOG.md entries out of chronological order",
            lambda r: (r / "CHANGELOG.md").write_text(
                (r / "CHANGELOG.md").read_text().replace("## 2026-12-28", "## 2026-12-20", 1)
            ),
        ),
        (
            "adding a broken relative link in README.md",
            lambda r: (r / "README.md").write_text(
                (r / "README.md").read_text() + "\nSee [missing](does-not-exist.md).\n"
            ),
        ),
        (
            "leaking a private LAN IP in a report",
            lambda r: (
                r / "benchmarks/2026-12-28-r595-cuda135-and-arcflash-v161/README.md"
            ).write_text(
                (r / "benchmarks/2026-12-28-r595-cuda135-and-arcflash-v161/README.md").read_text()
                + "\nHost: 192.168.192.48\n"
            ),
        ),
        (
            "invalid JSON receipt under benchmarks/*/data/",
            lambda r: (
                r / "benchmarks/2026-12-27-deepseek-v41-flash-1214-tp2/data/bad.json"
            ).write_text("{not valid json"),
        ),
    ]

    failed_mutations = 0
    for desc, mutate in mutations:
        with tempfile.TemporaryDirectory() as tmp:
            copy_root = Path(tmp) / "repo"
            shutil.copytree(repo_root, copy_root, ignore=shutil.ignore_patterns(".git"))
            mutate(copy_root)
            errs = check_repo(copy_root)
            if not errs:
                print(f"SELF-TEST FAIL: mutation '{desc}' unexpectedly passed!", file=sys.stderr)
                failed_mutations += 1
            else:
                print(f"PASS (rejected): {desc} -> {errs[0]}")

    if failed_mutations:
        return 1
    print(f"OK: live repo passed and all {len(mutations)}/{len(mutations)} negative self-tests caught.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate mbicz/dgx repository conformance.")
    parser.add_argument(
        "root",
        nargs="?",
        default=str(Path(__file__).resolve().parent.parent),
        help="Path to repository root (defaults to parent of scripts/)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run negative mutation self-tests in temporary copies",
    )
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()

    if args.self_test:
        return run_self_test(root)

    errors = check_repo(root)
    if errors:
        print(f"FAIL: {len(errors)} conformance error(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"OK: {root.name} conforms to repository layout, winner-only README, changelog, version, link, and hygiene rules.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
