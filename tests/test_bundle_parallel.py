"""The typed model bundle and its integrity record, the worker pool, and reuse of stored scores."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from ledgeraudit.config import load_config
from ledgeraudit.context import Context
from ledgeraudit.evaluate.detectors import EvalWorld
from ledgeraudit.evaluate.loading import _score, save_scores
from ledgeraudit.models.bundle import BundleError, ModelBundle, load_bundle, save_bundle
from ledgeraudit.models.train import Threshold, Trained
from ledgeraudit.parallel import Pool
from ledgeraudit.registry import load_registry
from ledgeraudit.runs import Run


def _bundle() -> tuple[ModelBundle, pd.DataFrame]:
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
    y = (x["a"] > 0.5).astype(int)
    model = xgb.XGBClassifier(n_estimators=10, max_depth=2, n_jobs=1, random_state=0).fit(x, y)
    t = Threshold(0.5, 0, 0, 0, 0)
    trained = Trained("xgboost_integrated", model, list(x.columns), threshold=t)
    return ModelBundle({"xgboost_integrated": trained}, t, {"integrated": list(x.columns)}, list(x.columns)), x


def test_bundle_round_trip_with_booster_json(tmp_path: Path) -> None:
    bundle, x = _bundle()
    record = save_bundle(bundle, tmp_path, "run-1")
    assert (tmp_path / "xgboost" / "xgboost_integrated.json").exists()
    assert record["xgboost_json"]["xgboost/xgboost_integrated.json"]
    loaded = load_bundle(tmp_path)
    assert loaded.digest == record["sha256"] and loaded.tau == 0.5
    assert np.array_equal(loaded.framework.score(x), bundle.framework.score(x))
    native = xgb.XGBClassifier()
    native.load_model(str(tmp_path / "xgboost" / "xgboost_integrated.json"))
    assert np.allclose(native.predict_proba(x)[:, 1], bundle.framework.score(x))


def test_bundle_refuses_an_altered_file_or_other_versions(tmp_path: Path) -> None:
    bundle, _ = _bundle()
    save_bundle(bundle, tmp_path, "run-1")
    record = json.loads((tmp_path / "bundle.json").read_text())
    record["versions"]["xgboost"] = "0.0.1"
    (tmp_path / "bundle.json").write_text(json.dumps(record))
    with pytest.raises(BundleError, match="other package versions"):
        load_bundle(tmp_path)
    save_bundle(bundle, tmp_path, "run-1")
    data = bytearray((tmp_path / "trained.pkl").read_bytes())
    data[-2] ^= 1
    (tmp_path / "trained.pkl").write_bytes(bytes(data))
    with pytest.raises(BundleError, match="does not match its record"):
        load_bundle(tmp_path)
    with pytest.raises(BundleError, match="make train"):
        load_bundle(tmp_path / "missing")


def _square_plus(shared: int, value: int) -> int:
    return shared + value * value


def test_pool_gives_the_same_results_in_workers_and_in_process() -> None:
    with Pool(1, {"k": 10}) as serial:
        here = [serial.submit(_square_plus, v, shared="k").result() for v in range(5)]
    with Pool(2, {"k": 10}) as workers:
        futures = [workers.submit(_square_plus, v, shared="k") for v in range(5)]
        there = [f.result() for f in futures]
        plain = workers.submit(pow, 2, 5).result()
    assert here == there == [10, 11, 14, 19, 26] and plain == 32


def test_stored_scores_are_reused_only_for_the_same_bundle(tmp_path: Path) -> None:
    cfg = load_config(overrides={"paths": {"outputs_dir": str(tmp_path)}})
    ctx = Context(cfg=cfg, run=Run(cfg, "test", tmp_path))
    bundle, x = _bundle()
    bundle.digest = "abc"
    frame = x.assign(label=0)
    frame.index = pd.Index([f"e{i}" for i in range(len(x))])
    world = EvalWorld("test-r01", 1, frame, pd.DataFrame(), set(), 0)
    world.flags["framework"] = np.zeros(len(x), dtype=bool)
    world.scores["xgboost_integrated"] = np.linspace(0, 1, len(x), dtype=np.float32)
    world.rank_score = np.arange(len(x), dtype=float)
    save_scores(ctx, [world], bundle)
    again = EvalWorld("test-r01", 1, frame, pd.DataFrame(), set(), 0)
    _score(ctx, again, load_registry(), bundle, True)
    assert again.scores["xgboost_integrated"].dtype == np.float32
    assert np.array_equal(again.scores["xgboost_integrated"], world.scores["xgboost_integrated"])
    other = EvalWorld("test-r01", 1, frame, pd.DataFrame(), set(), 0)
    with pytest.raises(KeyError):  # another bundle: scored afresh, and this toy bundle has no isolation forest
        bundle.digest = "def"
        _score(ctx, other, load_registry(), bundle, True)


def test_bootstraps_in_workers_equal_the_serial_ones() -> None:
    from ledgeraudit.evaluate.run import Settings, bootstraps, entry_fbeta, rows_stat

    rng = np.random.default_rng(0)
    groups = [np.column_stack([rng.integers(0, 2, 50), rng.random(50)]) for _ in range(3)]
    jobs = [(groups, rows_stat(entry_fbeta(2.0))), ([g[:, 1] for g in groups], np.mean)]
    serial = bootstraps(jobs, Settings(100, 1, 5, 10))
    with Pool(2) as pool:
        parallel = bootstraps(jobs, Settings(100, 1, 5, 10, pool))
    assert serial == parallel
