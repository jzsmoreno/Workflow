"""In-memory and on-disk cache for per-covariate GRU models.

One directory per covariate, one ``.keras`` model per history length,
validated against a SHA-256 hash of the series prefix so a stale model is
never reused. The in-memory cache is guarded by a per-covariate lock so
parallel backtest steps cannot fit the same covariate twice.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np

#: Log callback: receives a single human-readable message.
LogFn = Callable[[str], None]


def _noop_log(_msg: str) -> None:
    pass


class GruCache:
    """Cache of trained GRU models, keyed by covariate name.

    Parameters
    ----------
    root : `Path` or `None`
        Directory for the persistent cache (created if missing); `None`
        disables on-disk persistence, keeping only the in-memory cache.
    log : callable or `None`, default `None`
        Called with a warning when a disk save fails (saving is best-effort).
    """

    def __init__(self, root: Path | None = None, log: LogFn | None = None) -> None:
        self._root = root
        if root is not None:
            root.mkdir(parents=True, exist_ok=True)
        self._log = log or _noop_log
        self._memory: dict[Any, tuple[Any, int]] = {}
        self._locks: dict[Any, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # -- locking ---------------------------------------------------------
    def lock_for(self, name) -> threading.Lock:
        """Return the lock guarding the cache entry for `name`."""
        with self._locks_guard:
            return self._locks.setdefault(name, threading.Lock())

    # -- in-memory -------------------------------------------------------
    def get(self, name):
        """Return the cached ``(model, history_length)`` for `name`, or None."""
        return self._memory.get(name)

    def put(self, name, model, history_length: int) -> None:
        """Store a fitted model under `name`, tagged with its history length."""
        self._memory[name] = (model, history_length)

    def clear(self) -> None:
        """Drop every in-memory model and delete the on-disk cache directory.

        Best-effort: a missing or unreadable cache directory is ignored. Call
        this before a run that must not reuse any previously trained GRU.
        """
        with self._locks_guard:
            self._memory.clear()
        if self._root is not None:
            shutil.rmtree(self._root, ignore_errors=True)
            self._log("GRU cache cleared")

    # -- disk ------------------------------------------------------------
    def disk_path(self, name) -> Path | None:
        """Directory holding the saved models for `name` (`None` if disabled)."""
        if name is None or self._root is None:
            return None
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))
        return self._root / safe

    @staticmethod
    def prefix_hash(scaled: np.ndarray, t: int) -> str:
        """Hash of the first `t` scaled values, used to validate saved models."""
        return hashlib.sha256(
            np.ascontiguousarray(scaled[:t], dtype=np.float32).tobytes()
        ).hexdigest()

    def find(self, path: Path | None, scaled: np.ndarray, n: int, t: int):
        """Load the newest saved GRU whose prefix matches `scaled[:saved_t]`.

        Candidates are tried newest-first and loading stops at the first
        valid one (the previous implementation loaded every candidate).
        Returns ``(model, saved_t)`` or ``(None, -1)`` when nothing is usable.
        """
        if path is None or not path.exists():
            return None, -1
        candidates = []
        for f in path.glob("T*.keras"):
            try:
                saved_t = int(f.stem[1:])
            except ValueError:
                continue
            if saved_t <= t:
                candidates.append((saved_t, f))
        for saved_t, f in sorted(candidates, reverse=True):
            meta_f = path / f"meta_T{saved_t}.json"
            if not meta_f.exists():
                continue
            try:
                meta = json.loads(meta_f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if meta.get("n") != n or meta.get("T") != saved_t:
                continue
            if meta.get("hash") != self.prefix_hash(scaled, saved_t):
                continue
            try:
                import tensorflow as tf

                return tf.keras.models.load_model(f), saved_t
            except Exception:
                continue
        return None, -1

    def save(self, path: Path | None, model, scaled: np.ndarray, n: int, t: int) -> None:
        """Persist `model` and its metadata under `path` (best-effort).

        The metadata is written only after the model itself is saved, so a
        failed save never leaves a metadata file pointing at a missing model.
        """
        if path is None:
            return
        try:
            path.mkdir(parents=True, exist_ok=True)
            model.save(path / f"T{t}.keras")
            (path / f"meta_T{t}.json").write_text(
                json.dumps({"T": t, "n": n, "hash": self.prefix_hash(scaled, t)}),
                encoding="utf-8",
            )
        except Exception as exc:  # cache persistence must never break forecasting
            self._log(f"    warning: could not save GRU cache to {path}: {exc}")
