from pathlib import Path

import numpy as np
import pytest

from ledgeraudit.config import derive_seed, load_config, resolve_path, with_overrides
from ledgeraudit.context import Context
from ledgeraudit.evaluate.replication import ledger_difference, replication_context
from ledgeraudit.runs import Run


def test_with_overrides_leaves_the_original_unchanged() -> None:
    cfg = load_config()
    changed = with_overrides(cfg, {"injection": {"rate": 0.05}})
    assert changed["injection"]["rate"] == 0.05
    assert cfg["injection"]["rate"] == 0.03
    assert changed["injection"]["test_replicates"] == cfg["injection"]["test_replicates"]


def test_replication_context_changes_only_data_seed_and_outputs(tmp_path: Path) -> None:
    cfg = load_config(overrides={"paths": {"outputs_dir": str(tmp_path)}})
    rep = replication_context(Context(cfg=cfg, run=Run(cfg, "test", tmp_path)))
    extra = cfg["replication"]
    assert rep.cfg.data_dir == resolve_path(extra["paths"]["data_dir"])
    assert rep.cfg.manifest == resolve_path(extra["paths"]["manifest"])
    assert rep.cfg.outputs_dir == tmp_path / "work" / "replication"
    assert rep.cfg.seed == derive_seed(cfg.seed, "replication") != cfg.seed
    assert rep.cfg["cleaning"]["expected"] == extra["cleaning"]["expected"]
    assert rep.cfg["split"]["expected_entries"] == extra["split"]["expected_entries"]
    # Every rule, injection, model and evaluation setting stays the main configuration's.
    for key in ("tax", "layer1", "layer2", "injection", "models", "evaluation"):
        assert rep.cfg[key] == cfg[key]
    assert rep.cfg["split"]["test_bs_months"] == cfg["split"]["test_bs_months"]


def test_ledger_difference_of_identical_ledgers_is_zero() -> None:
    rng = np.random.default_rng(0)
    groups = [rng.integers(0, 2, 60).astype(float) for _ in range(5)]
    stat = ledger_difference(groups, groups, 400, 1)
    assert stat["difference"] == 0
    assert stat["difference_ci_low"] < 0 < stat["difference_ci_high"]
    assert stat["first_ledger"] == stat["second_ledger"] == pytest.approx(np.mean([g.mean() for g in groups]))
    assert stat["first_ci_low"] <= stat["first_ledger"] <= stat["first_ci_high"]


def test_ledger_difference_detects_a_shift() -> None:
    rng = np.random.default_rng(1)
    first = [(rng.random(80) < 0.3).astype(float) for _ in range(5)]
    second = [(rng.random(80) < 0.8).astype(float) for _ in range(5)]
    stat = ledger_difference(first, second, 400, 2)
    assert stat["difference"] == pytest.approx(stat["second_ledger"] - stat["first_ledger"])
    assert stat["difference_ci_low"] > 0
    # Empty replicates (no violation of a kind) are left out, as in the replicate bootstrap.
    assert ledger_difference([*first, np.array([])], second, 50, 2)["first_ledger"] == stat["first_ledger"]
