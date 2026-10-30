"""Configuration loading, path resolution and seed derivation."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "default.yaml"


class Config(dict[str, Any]):
    """The resolved YAML configuration with path helpers."""

    @property
    def data_dir(self) -> Path:
        return resolve_path(self["paths"]["data_dir"])

    @property
    def manifest(self) -> Path:
        return resolve_path(self["paths"]["manifest"])

    @property
    def sources_dir(self) -> Path:
        return resolve_path(self["paths"]["sources_dir"])

    @property
    def cache_dir(self) -> Path:
        return resolve_path(self["paths"]["cache_dir"])

    @property
    def outputs_dir(self) -> Path:
        return resolve_path(self["paths"]["outputs_dir"])

    @property
    def seed(self) -> int:
        return int(self["seed"])

    @property
    def n_jobs(self) -> int:
        return int(self["n_jobs"])


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Read a YAML config. A file with `extends: <file>` (relative to its own directory) is merged over that
    file, so a variant such as config/fast.yaml lists only what it changes."""
    file = Path(path or DEFAULT_CONFIG)
    with open(file, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    parent = raw.pop("extends", None)
    if parent is not None:
        base = dict(load_config(file.parent / parent))
        _merge(base, raw)
        raw = base
    if overrides:
        _merge(raw, overrides)
    return Config(raw)


def with_overrides(cfg: Config, overrides: dict[str, Any]) -> Config:
    """A copy of `cfg` with `overrides` merged over it; `cfg` is unchanged."""
    raw = copy.deepcopy(dict(cfg))
    _merge(raw, copy.deepcopy(overrides))
    return Config(raw)


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> None:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def derive_seed(global_seed: int, *keys: object) -> int:
    """A stable 32-bit seed for a named random component.

    The same global seed and key path always give the same seed, and different key paths give
    independent streams (numpy SeedSequence with a key-derived spawn key).
    """
    digest = hashlib.sha256("/".join(str(k) for k in keys).encode()).digest()
    spawn_key = tuple(int.from_bytes(digest[i : i + 4], "big") for i in range(0, 16, 4))
    sequence = np.random.SeedSequence(entropy=global_seed, spawn_key=spawn_key)
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def rng_for(global_seed: int, *keys: object) -> np.random.Generator:
    return np.random.default_rng(derive_seed(global_seed, *keys))
