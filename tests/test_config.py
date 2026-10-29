from ledgeraudit.config import derive_seed, load_config, rng_for


def test_derived_seeds_are_stable_and_distinct() -> None:
    assert derive_seed(1, "inject", "test", 3) == derive_seed(1, "inject", "test", 3)
    assert derive_seed(1, "inject", "test", 3) != derive_seed(1, "inject", "test", 4)
    assert derive_seed(1, "a") != derive_seed(2, "a")
    assert rng_for(7, "x").integers(0, 10**9) == rng_for(7, "x").integers(0, 10**9)


def test_default_config_loads_with_overrides() -> None:
    cfg = load_config(overrides={"injection": {"rate": 0.05}})
    assert cfg["injection"]["rate"] == 0.05
    assert cfg["injection"]["test_replicates"] == 10
    assert cfg.data_dir.name == "data"


def test_fast_config_extends_the_default() -> None:
    from ledgeraudit.config import PROJECT_ROOT

    cfg = load_config(PROJECT_ROOT / "config" / "fast.yaml")
    assert "extends" not in cfg
    assert cfg["injection"]["test_replicates"] == 2
    assert cfg["injection"]["rate"] == 0.03  # inherited
    assert cfg["models"]["xgboost"]["subsample"] == 0.8  # nested keys merge
    assert cfg.outputs_dir.name == "fast-outputs"
