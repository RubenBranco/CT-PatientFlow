"""Provenance records (git state, code and data hashes) and atomic output files."""

import hashlib
import os
import subprocess
from pathlib import Path
from typing import BinaryIO, Callable, Iterable, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent


def git_state(files: Iterable[str]) -> dict:
    """
    Returns the git commit, whether the work tree has uncommitted changes (both None
    outside a git checkout), and the SHA-1 of each of `files` (paths relative to the
    repository root).
    """

    def git(*args) -> Optional[str]:
        try:
            return subprocess.run(
                ["git", "--no-optional-locks", *args],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            return None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    return {
        "git_commit": None if commit is None else commit.strip(),
        "git_dirty": None if status is None else bool(status.strip()),
        "code_sha1": {
            name: hashlib.sha1((REPO_ROOT / name).read_bytes()).hexdigest()
            for name in files
        },
    }


def build_sha1(data_dir: Path) -> Optional[str]:
    """
    Returns the SHA-1 of ``build.json`` in `data_dir`, the record that
    `preprocessing_notebooks/build_dataset.py` writes, or None if there is none (as
    for the submitted data).
    """
    build = Path(data_dir) / "build.json"
    return hashlib.sha1(build.read_bytes()).hexdigest() if build.exists() else None


def write_atomic(path: Path, write: Callable[[BinaryIO], None]) -> None:
    """
    Writes `path` through `write` under a temporary name, then renames it, so a reader
    never sees half a file.
    """
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)
