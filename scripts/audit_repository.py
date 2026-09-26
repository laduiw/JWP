#!/usr/bin/env python3
"""Fail on local paths, credentials, symlinks, or large payloads in the repository."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".sh", ".md", ".yaml", ".yml", ".toml", ".txt", ".cff", ".csv"}


def repository_files(root: Path) -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    return [root / item.decode() for item in result.stdout.split(b"\0") if item]


def audit(root: Path = ROOT) -> list[str]:
    violations: list[str] = []
    local_fragments = ["/" + "home" + "/", "/" + "tmp" + "/"]
    token_pattern = re.compile("h" + r"f_[A-Za-z0-9]{20,}")
    external_import_pattern = re.compile(r"(?:from|import)\s+reproduction(?:\.|\s)")
    for path in repository_files(root):
        relative = path.relative_to(root)
        if path.is_symlink():
            violations.append(f"symlink:{relative}")
            continue
        if not path.is_file():
            continue
        if path.stat().st_size > 20 * 1024 * 1024:
            violations.append(f"large:{relative}:{path.stat().st_size}")
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {"NOTICE", "LICENSE"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(fragment in text for fragment in local_fragments):
            violations.append(f"local-path:{relative}")
        if token_pattern.search(text):
            violations.append(f"credential:{relative}")
        if "vendor" not in relative.parts and external_import_pattern.search(text):
            violations.append(f"external-checkout-import:{relative}")
    return violations


def main() -> None:
    violations = audit()
    if violations:
        raise SystemExit("Repository audit failed:\n" + "\n".join(violations))
    print("Repository audit passed: no local paths, credentials, symlinks, or large payloads.")


if __name__ == "__main__":
    main()
