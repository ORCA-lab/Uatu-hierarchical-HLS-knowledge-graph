from __future__ import annotations

from pathlib import Path


def resolve_benchmark_path(path: str | Path) -> Path:
    """Return benchmark paths exactly as configured."""
    return Path(path)


def display_benchmark_path(path: str | Path) -> str:
    return str(path)
