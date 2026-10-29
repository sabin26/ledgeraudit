"""The models of the `train` step as one typed bundle, saved with an integrity and version record.

Every XGBoost booster (each model and each bootstrap retrain) is also written in XGBoost's own JSON format,
which other XGBoost versions and languages can read. Isolation Forest, ECOD, the logistic-regression pipeline
and the calibrators have no format of their own and are pickled with the bundle. `load_bundle` unpickles only a
file whose SHA-256 matches the record written beside it, and only under the package versions that wrote it, so a
changed or foreign file or a changed environment stops with a message to re-run `make train` instead of loading
silently.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from xgboost import XGBClassifier

from ledgeraudit.models.train import Threshold, Trained
from ledgeraudit.runs import package_versions

FORMAT = 1
BUNDLE_FILE = "trained.pkl"
RECORD_FILE = "bundle.json"
# Packages whose objects are inside the pickle: a different version may unpickle into a different model.
PINNED = ("python", "numpy", "pandas", "scipy", "scikit-learn", "xgboost", "pyod")
FRAMEWORK = "xgboost_integrated"


class BundleError(RuntimeError):
    """The saved bundle is missing, altered, or was written under other package versions."""


@dataclass
class ModelBundle:
    models: dict[str, Trained]
    framework_threshold: Threshold
    columns: dict[str, list[str]]
    train_columns: list[str]
    # SHA-256 of the saved file, set by `load_bundle` (empty for a bundle not loaded from disk).
    digest: str = field(default="", compare=False)

    @property
    def framework(self) -> Trained:
        """The framework's Layer 3 model (integrated XGBoost)."""
        return self.models[FRAMEWORK]

    @property
    def tau(self) -> float:
        return float(self.framework_threshold.value)

    def with_framework(self, model: Trained, threshold: Threshold) -> ModelBundle:
        """A copy with another framework model and threshold (robustness refits); the other models are shared."""
        return replace(self, models={**self.models, FRAMEWORK: model}, framework_threshold=threshold, digest="")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _boosters(bundle: ModelBundle) -> dict[str, Any]:
    """Every XGBoost model in the bundle by file stem: the models and their bootstrap retrains."""
    out: dict[str, Any] = {}
    for name, trained in bundle.models.items():
        if isinstance(trained.model, XGBClassifier):
            out[name] = trained.model
            for i, calibrated in enumerate(trained.bootstrap, start=1):
                out[f"{name}-retrain-{i:02d}"] = calibrated.estimator.estimator
    return out


def save_bundle(bundle: ModelBundle, directory: Path, run_id: str) -> dict[str, Any]:
    """Write the bundle, its XGBoost boosters as JSON, and the record that `load_bundle` checks."""
    directory.mkdir(parents=True, exist_ok=True)
    data = pickle.dumps(replace(bundle, digest=""), protocol=pickle.HIGHEST_PROTOCOL)
    (directory / BUNDLE_FILE).write_bytes(data)
    boosters = directory / "xgboost"
    boosters.mkdir(exist_ok=True)
    exported = {}
    for stem, model in _boosters(bundle).items():
        path = boosters / f"{stem}.json"
        model.save_model(str(path))
        exported[f"xgboost/{stem}.json"] = _sha256(path.read_bytes())
    versions = package_versions()
    record = {
        "format": FORMAT,
        "file": BUNDLE_FILE,
        "sha256": _sha256(data),
        "versions": {name: versions.get(name, "not installed") for name in PINNED},
        "run_id": run_id,
        "models": sorted(bundle.models),
        "xgboost_json": exported,
    }
    (directory / RECORD_FILE).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def load_bundle(directory: Path) -> ModelBundle:
    """The bundle saved in `directory`, after checking its record (format, package versions, SHA-256)."""
    record_path = directory / RECORD_FILE
    if not record_path.exists():
        raise BundleError(f"no model bundle record in {directory}; run `make train`")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("format") != FORMAT:
        raise BundleError(f"bundle format {record.get('format')} is not {FORMAT}; run `make train`")
    current = package_versions()
    changed = {
        name: f"{record['versions'].get(name)} -> {current.get(name, 'not installed')}"
        for name in PINNED
        if record["versions"].get(name) != current.get(name, "not installed")
    }
    if changed:
        raise BundleError(f"models were trained under other package versions ({changed}); run `make train`")
    data = (directory / str(record["file"])).read_bytes()
    digest = _sha256(data)
    if digest != record["sha256"]:
        raise BundleError(f"{directory / str(record['file'])} does not match its record; refusing to unpickle it")
    bundle = pickle.loads(data)
    if not isinstance(bundle, ModelBundle):
        raise BundleError(f"{directory / str(record['file'])} does not hold a model bundle")
    bundle.digest = digest
    return bundle
