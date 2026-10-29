import math

import numpy as np
import pandas as pd
import pytest

from ledgeraudit.baseline_sampling import sampling
from ledgeraudit.evaluate import metrics
from ledgeraudit.evaluate.run import average_precision
from ledgeraudit.models.train import f2_threshold, framework_threshold


def test_attribute_sample_size_derivation() -> None:
    assert sampling.attribute_sample_size(0.95, 0.05) == 59
    d = sampling.derivation(0.95, 0.05)
    assert math.isclose(d["n_exact"], math.log(0.05) / math.log(0.95))
    assert (1 - 0.05) ** 59 <= 0.05 < (1 - 0.05) ** 58


def test_allocation_is_proportional_and_capped() -> None:
    assert sampling.allocate(np.array([100, 300, 2]), 40).tolist() == [10, 30, 0]
    assert sampling.allocate(np.array([1, 1]), 10).tolist() == [1, 1]
    assert sampling.allocate(np.array([5, 5]), 0).tolist() == [0, 0]


def _entries() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entry_id": [f"e{i}" for i in range(200)],
            "month": [i % 2 for i in range(200)],
            "amount": [100] * 199 + [1_000_000],
        }
    )


def test_attribute_sampling_detection_probability_matches_theory() -> None:
    injections = pd.DataFrame({"entries": [["e0"], ["e1", "e3"], ["nope"]]})
    p = sampling.sampling_detection(_entries(), injections, 10, None, 4000, 1, "attribute")
    assert p[0] == pytest.approx(10 / 100, abs=0.02)
    assert p[1] == pytest.approx(1 - (90 / 100) * (89 / 99), abs=0.02)
    assert p[2] == 0


def test_monetary_unit_sampling_favours_large_amounts() -> None:
    injections = pd.DataFrame({"entries": [["e199"], ["e1"]]})
    p = sampling.sampling_detection(_entries(), injections, 5, None, 500, 2, "mus")
    assert p[0] == 1.0 and p[1] < 0.2


def test_confusion_and_calibration() -> None:
    y = np.array([1, 1, 0, 0, 0])
    c = metrics.confusion(y, np.array([1, 0, 1, 0, 0]))
    assert (c["tp"], c["fp"], c["fn"]) == (1, 1, 1)
    assert c["precision"] == 0.5 and c["recall"] == 0.5
    assert c["f2"] == pytest.approx(0.5)
    assert metrics.expected_calibration_error(np.array([0, 1]), np.array([0.0, 1.0])) == 0.0
    assert metrics.expected_calibration_error(np.array([0, 0]), np.array([0.9, 0.9])) == pytest.approx(0.9)


def test_replicate_bootstrap_and_holm() -> None:
    groups = [np.ones(20), np.zeros(20)]
    stat = metrics.replicate_bootstrap(groups, np.mean, 200, 0)
    assert stat["mean"] == 0.5 and stat["ci_low"] == 0.5 == stat["ci_high"]
    assert metrics.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_average_precision_matches_sklearn() -> None:
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = rng.random(300) + y * 0.3
    assert average_precision(y, s) == pytest.approx(average_precision_score(y, s))


def test_f2_threshold_respects_capacity() -> None:
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    t = f2_threshold(y, s, capacity=0.2)
    assert t.value == 0.8 and t.recall == 1.0 and t.flagged_share == 0.2
    assert f2_threshold(y, s, capacity=0.1).value == 0.9


def test_framework_threshold_adds_layer3_only_when_it_helps() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    rules = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    p = np.array([0.1, 0.9, 0.8, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0])
    t = framework_threshold(y, rules, p, capacity=0.3)
    assert t.value == 0.8 and t.recall == 1.0
    useless = framework_threshold(y, rules, np.zeros(10), capacity=0.3)
    assert useless.value == 1.0
