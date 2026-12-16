"""Code provenance for results files: every JSON a writer in src/ or scripts/ saves carries the git commit of the code.

stamp(d) returns d plus code_commit (HEAD of this repository) and code_dirty (True if tracked code files differ from it,
None if git is unavailable). Results themselves are not versioned (see .gitignore); this field ties a local result to code.
"""
import functools
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@functools.lru_cache(maxsize=None)
def code_commit() -> dict:
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True, timeout=60).stdout.strip()
    try:
        return dict(code_commit=git("rev-parse", "HEAD"), code_dirty=bool(git("status", "--porcelain", "--untracked-files=no")))
    except Exception:  # no git, no repository, or a timeout: record that the commit is unknown
        return dict(code_commit="unknown", code_dirty=None)


def stamp(d: dict) -> dict:
    """d with code_commit / code_dirty added (existing values are replaced: the writer's code is what counts)."""
    return {**d, **code_commit()}
