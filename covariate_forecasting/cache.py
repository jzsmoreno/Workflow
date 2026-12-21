"""Writable Hugging Face cache management (path selection and env setup)."""

from __future__ import annotations

import os
from pathlib import Path

#: Subdirectories created inside the cache root.
SUBDIRS = ("hub", "datasets", "assets", "transformers")


def prepare_cache_dir() -> Path:
    """Create a writable Hugging Face cache directory tree.

    Candidate roots are probed in order: the `MODEL_CACHE_DIR` override, the
    working directory, the Windows `%LOCALAPPDATA%` fallback (avoids accented
    or OneDrive-synced paths) and finally `~/.cache/hf-notebook`. The first
    root that passes a write test is returned.

    Returns
    -------
    root : `Path`
        Writable cache root directory.
    """
    candidates = []

    override = os.environ.get("MODEL_CACHE_DIR")
    if override:
        candidates.append(Path(override).expanduser().resolve())

    candidates.append(Path.cwd())

    if local := os.environ.get("LOCALAPPDATA"):
        candidates.append(Path(local) / "hf-notebook")

    candidates.append(Path.home() / ".cache" / "hf-notebook")

    for root in candidates:
        try:
            root.mkdir(parents=True, exist_ok=True)
            for sub in SUBDIRS:
                (root / sub).mkdir(parents=True, exist_ok=True)
            probe = root / ".write_test"
            probe.touch()
            probe.unlink()
        except OSError:
            continue
        return root

    raise RuntimeError("no writable cache directory found")


def setup_hf_env(cache_dir: Path | str) -> None:
    """Export the Hugging Face environment variables for the cache tree.

    Must be called before importing any Hugging Face module. If `HF_TOKEN` is
    not already set, it is loaded from a `.hf_token` file (working directory
    or cache root) when present.

    Parameters
    ----------
    cache_dir : `Path` or `str`
        Cache root directory, as returned by :func:`prepare_cache_dir`.
    """
    root = Path(cache_dir)
    os.environ["HF_HOME"] = str(root / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(root / "datasets")
    os.environ["HF_ASSETS_CACHE"] = str(root / "assets")
    os.environ["TRANSFORMERS_CACHE"] = str(root / "transformers")
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "True"

    if not os.environ.get("HF_TOKEN"):
        for p in (Path.cwd() / ".hf_token", root / ".hf_token"):
            if p.is_file():
                os.environ["HF_TOKEN"] = p.read_text(encoding="utf-8").strip()
                break
