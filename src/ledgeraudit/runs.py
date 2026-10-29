"""Run records: outputs/runs/<timestamp>_<git-short-hash>/ with the resolved config, package versions,
seeds, the dataset manifest hash, metrics JSON and figures."""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ledgeraudit.config import PROJECT_ROOT, Config, derive_seed
from ledgeraudit.io import read_manifest, sha256_file

PACKAGES = (
    "pandas",
    "numpy",
    "scipy",
    "scikit-learn",
    "xgboost",
    "shap",
    "numba",
    "pyod",
    "statsmodels",
    "matplotlib",
    "pyarrow",
    "pandera",
    "pyyaml",
)


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        result = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
        return result.stdout.strip()

    short = run("rev-parse", "--short", "HEAD") or "nogit"
    dirty = bool(run("status", "--porcelain", "--untracked-files=no"))
    return {"short_hash": short, "commit": run("rev-parse", "HEAD"), "dirty": dirty}


def package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


@dataclass
class Run:
    cfg: Config
    step: str
    directory: Path
    seeds: dict[str, int] = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return self.directory.name

    def seed(self, *keys: object) -> int:
        value = derive_seed(self.cfg.seed, *keys)
        self.seeds["/".join(str(k) for k in keys)] = value
        self._write_seeds()
        return value

    def rng(self, *keys: object) -> np.random.Generator:
        return np.random.default_rng(self.seed(*keys))

    def write_metrics(self, name: str, metrics: dict[str, Any]) -> Path:
        path = self.directory / "metrics" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(to_jsonable(metrics), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def figures_dir(self) -> Path:
        path = self.directory / "figures"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _write_seeds(self) -> None:
        text = json.dumps({"global_seed": self.cfg.seed, "derived": self.seeds}, indent=2, sort_keys=True)
        (self.directory / "seeds.json").write_text(text + "\n", encoding="utf-8")


def start_run(cfg: Config, step: str) -> Run:
    git = git_state()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base = cfg.outputs_dir / "runs"
    directory = base / f"{stamp}_{git['short_hash']}"
    suffix = 2
    while directory.exists():
        directory = base / f"{stamp}_{git['short_hash']}-{suffix}"
        suffix += 1
    directory.mkdir(parents=True)
    with open(directory / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(cfg), handle, sort_keys=False)
    manifest = {
        "manifest_path": str(cfg.manifest),
        "manifest_sha256": sha256_file(cfg.manifest),
        "files": read_manifest(cfg.manifest),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    run_info = {"step": step, "git": git, "platform": platform.platform(), "n_jobs": cfg.n_jobs}
    (directory / "run.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    (directory / "versions.json").write_text(
        json.dumps(package_versions(), indent=2) + "\n", encoding="utf-8"
    )
    run = Run(cfg=cfg, step=step, directory=directory)
    run._write_seeds()
    return run
