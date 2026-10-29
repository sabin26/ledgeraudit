import numpy as np
import pandas as pd

from ledgeraudit.layer2 import benford


def test_expected_probabilities_sum_to_one() -> None:
    assert np.isclose(benford.expected(1).sum(), 1.0)
    assert np.isclose(benford.expected(2).sum(), 1.0)
    assert np.isclose(benford.expected(1).loc[1], np.log10(2))


def test_benford_population_conforms_and_uniform_does_not() -> None:
    rng = np.random.default_rng(0)
    benford_like = pd.Series((10 ** rng.uniform(3, 9, 20_000)).astype("int64"))
    uniform = pd.Series(rng.integers(100_000, 999_999, 20_000))
    mad_b, n_b = benford.mad(benford_like, 1)
    mad_u, _ = benford.mad(uniform, 1)
    assert n_b == 20_000
    assert benford.conformity(mad_b, 1) == "close conformity"
    assert benford.conformity(mad_u, 1) == "nonconformity"


def test_small_amounts_are_ignored_and_bands_are_ordered() -> None:
    assert benford.leading_digits(pd.Series([999, 1000, 23456]), 2).tolist() == [10, 23]
    assert benford.conformity(0.0010, 2) == "close conformity"
    assert benford.conformity(0.0015, 2) == "acceptable conformity"
    assert benford.conformity(0.0020, 2) == "marginally acceptable conformity"
    assert benford.conformity(0.0030, 2) == "nonconformity"
    assert benford.conformity(float("nan"), 1) == "not assessed"
