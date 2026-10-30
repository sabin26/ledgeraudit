"""Search strategies, the genetic fuzzy system, linguistic grades, conformal prediction and the complexity counts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score

from ledgeraudit.alternatives import complexity, conformal, fuzzy
from ledgeraudit.alternatives import search as S  # noqa: N812

SPACE = S.space_from_config({"a": {"low": 0.0, "high": 1.0}, "b": {"low": 0.0, "high": 1.0}})
GA = {"tournament": 2, "alpha": 0.3, "mutation_sd": 0.15, "elite": 1}
BAYES = {"candidates": 500, "xi": 0.001}


def _bowl(params: dict[str, Any]) -> float:
    return -((params["a"] - 0.7) ** 2) - (params["b"] - 0.2) ** 2


def test_dimension_decoding() -> None:
    depth = S.Dimension("max_depth", 2, 8, integer=True)
    trees = S.Dimension("n_estimators", 100, 600, integer=True, step=50)
    rate = S.Dimension("learning_rate", 0.01, 0.3, log=True)
    assert (depth.decode(0.0), depth.decode(1.0), depth.decode(2.0)) == (2, 8, 8)
    assert trees.decode(0.5) % 50 == 0
    assert rate.decode(0.0) == pytest.approx(0.01)
    assert rate.decode(1.0) == pytest.approx(0.3)
    # Log scale: the midpoint is the geometric mean.
    assert rate.decode(0.5) == pytest.approx(np.sqrt(0.01 * 0.3), rel=1e-3)


def test_every_strategy_spends_exactly_its_budget() -> None:
    history = S.run_all(_bowl, SPACE, budget=20, initial=6, seed=3, ga=GA, bayes=BAYES)
    assert history.groupby("method").size().to_dict() == {"bayesian": 20, "genetic": 20, "random": 20}
    # The genetic algorithm and Bayesian optimisation start from the first random points (cached, not refitted).
    for method in ("genetic", "bayesian"):
        first = history[history["method"] == method].head(6)
        assert first["cached"].all()
        assert np.allclose(first["objective"], history[history["method"] == "random"].head(6)["objective"])


def test_guided_strategies_improve_on_their_start_and_bayes_finds_the_optimum() -> None:
    history = S.run_all(_bowl, SPACE, budget=25, initial=6, seed=11, ga=GA, bayes=BAYES)
    start = history[history["method"] == "random"].head(6)["objective"].max()
    for method in ("genetic", "bayesian"):
        assert history.loc[history["method"] == method, "objective"].max() >= start
    assert history.loc[history["method"] == "bayesian", "objective"].max() > -0.005
    assert (history.groupby("method")["best_so_far"].diff().dropna() >= 0).all()


def test_search_is_deterministic() -> None:
    a = S.run_all(_bowl, SPACE, budget=12, initial=4, seed=5, ga=GA, bayes=BAYES)
    b = S.run_all(_bowl, SPACE, budget=12, initial=4, seed=5, ga=GA, bayes=BAYES)
    pd.testing.assert_frame_equal(a, b)


def test_tracker_marks_repeated_points_as_cached() -> None:
    calls: list[dict[str, Any]] = []

    def objective(params: dict[str, Any]) -> float:
        calls.append(params)
        return 1.0

    tracker = S.Tracker(objective, SPACE)
    evaluate = tracker.evaluator("random")
    evaluate(np.array([0.5, 0.5]))
    evaluate(np.array([0.5, 0.5]))
    assert len(calls) == 1
    assert tracker.history()["cached"].tolist() == [False, True]


def test_memberships_form_a_partition_and_missing_is_zero() -> None:
    u = np.array([0.0, 0.1, 0.3, 0.5, 0.6, 0.9, 1.0, np.nan])
    m = fuzzy.memberships(u, np.array([0.2, 0.5, 0.8]))
    assert np.allclose(m[:-1].sum(axis=1), 1.0)
    assert (m >= 0).all()
    assert m[-1].tolist() == [0.0, 0.0, 0.0]
    assert m[0].tolist() == [1.0, 0.0, 0.0]
    assert m[3].tolist() == [0.0, 1.0, 0.0]
    assert m[6].tolist() == [0.0, 0.0, 1.0]
    # Coinciding peaks give a crisp boundary rather than a division by zero.
    crisp = fuzzy.memberships(np.array([0.4, 0.6]), np.array([0.5, 0.5, 0.5]))
    assert crisp.tolist() == [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]


def test_rule_scores_take_the_largest_weighted_firing() -> None:
    u = np.array([[0.95, 0.05], [0.05, 0.05], [0.95, 0.95]])
    peaks = np.array([[0.2, 0.5, 0.8], [0.2, 0.5, 0.8]])
    # Rule 1: x0 high (weight 0.9); rule 2: x0 high AND x1 high (weight 0.5); rule 3: no antecedent, never fires.
    antecedents = np.array([[3, 0], [3, 3], [0, 0]])
    score, which = fuzzy.rule_scores(u, peaks, antecedents, np.array([0.9, 0.5, 1.0]))
    assert score.tolist() == [0.9, 0.0, 0.9]
    assert which.tolist() == [0, -1, 0]


def _separable(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"signal": rng.random(n), "noise": rng.random(n), "partial": rng.random(n)})
    x.loc[x.index[::7], "partial"] = np.nan
    y = (x["signal"] > 0.9).to_numpy(dtype=int)
    return x, y


def test_genetic_fuzzy_classifier_learns_a_threshold_rule() -> None:
    x, y = _separable(2000, 0)
    model = fuzzy.GeneticFuzzyClassifier(n_rules=4, population=20, generations=15, random_state=1).fit(x, y)
    p = model.predict_proba(x)
    assert p.shape == (2000, 2)
    assert ((p >= 0) & (p <= 1)).all()
    assert average_precision_score(y, p[:, 1]) > 0.8
    assert model.history_["best_fitness"].is_monotonic_increasing
    assert "signal is high" in " ".join(model.rules()["if"])
    assert list(model.membership_table()["input"]) == ["signal", "noise", "partial"]
    x_new, y_new = _separable(1000, 1)
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="isotonic").fit(x_new, y_new)
    assert calibrated.predict_proba(x_new).shape == (1000, 2)


def test_genetic_fuzzy_classifier_is_deterministic() -> None:
    x, y = _separable(500, 2)
    a = fuzzy.GeneticFuzzyClassifier(n_rules=3, population=10, generations=5, random_state=4).fit(x, y)
    b = fuzzy.GeneticFuzzyClassifier(n_rules=3, population=10, generations=5, random_state=4).fit(x, y)
    assert np.array_equal(a.predict_proba(x), b.predict_proba(x))
    pd.testing.assert_frame_equal(a.history_, b.history_)


BREAKS = [0.10, 0.25, 0.40, 0.60, 0.75, 0.90]


def test_grades_partition_the_probability_scale() -> None:
    p = np.linspace(0, 1, 101)
    m = fuzzy.grade_memberships(p, BREAKS)
    assert np.allclose(m.sum(axis=1), 1.0)
    grade = fuzzy.dominant_grade(p, BREAKS)
    assert (np.diff(grade) >= 0).all()
    assert fuzzy.GRADES[int(grade[0])] == "unlikely"
    assert fuzzy.GRADES[int(grade[-1])] == "very likely"
    # Between cores an entry belongs to two grades at once.
    assert fuzzy.grade_memberships(np.array([0.5]), BREAKS)[0].tolist() == pytest.approx([0.0, 0.5, 0.5, 0.0])
    with pytest.raises(ValueError, match="increasing"):
        fuzzy.grade_memberships(p, [0.5, 0.4, 0.6, 0.7, 0.8, 0.9])


def test_grade_table_reports_rates_per_grade() -> None:
    p = np.array([0.01, 0.02, 0.3, 0.95, 0.97])
    y = np.array([0, 0, 1, 1, 1])
    table = fuzzy.grade_table(y, p, p - 0.005, np.minimum(p + 0.3, 1.0), BREAKS, replicates=1)
    assert table["grade"].tolist() == list(fuzzy.GRADES)
    rows = table.set_index("grade")
    assert rows.loc["unlikely", "violation_rate"] == 0.0
    assert rows.loc["very likely", "violation_rate"] == 1.0
    assert rows.loc["possible", "interval_spans_grades_share"] == 1.0
    assert np.isnan(rows.loc["likely", "violation_rate"])


def test_conformal_pvalues_exact_values() -> None:
    reference = np.array([1.0, 2.0, 3.0, 4.0])
    assert conformal.pvalues(reference, np.array([5.0, 4.0, 0.0])).tolist() == [0.2, 0.4, 1.0]


def test_conformal_pvalues_control_the_false_positive_rate() -> None:
    rng = np.random.default_rng(0)
    rates = []
    for _ in range(300):
        p = conformal.pvalues(rng.normal(size=200), rng.normal(size=200))
        rates.append(float((p <= 0.05).mean()))
    assert np.mean(rates) <= 0.05 + 0.005


def test_benjamini_hochberg_step_up() -> None:
    p = np.array([0.01, 0.04, 0.03, 0.2, 0.5])
    # Sorted: 0.01 <= 0.02, 0.03 <= 0.04, 0.04 <= 0.06, 0.2 > 0.08: the three smallest are rejected.
    assert conformal.benjamini_hochberg(p, 0.1).tolist() == [True, True, True, False, False]
    assert not conformal.benjamini_hochberg(np.array([0.5, 0.9]), 0.05).any()


def test_prediction_sets_cover_each_class() -> None:
    rng = np.random.default_rng(1)

    def draw(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = (rng.random(n) < 0.2).astype(int)
        return rng.normal(loc=y * 1.5), y

    cal_score, cal_y = draw(3000)
    score, y = draw(3000)
    sets = conformal.prediction_sets(cal_score, cal_y, score, alpha=0.1)
    assert sets[y == 0, 0].mean() >= 0.88
    assert sets[y == 1, 1].mean() >= 0.88
    assert (sets[:, 0] & sets[:, 1]).any()


def test_dag_counts_match_robinson() -> None:
    assert [complexity.dag_count(n) for n in range(6)] == [1, 1, 3, 25, 543, 29281]


def test_naive_bayes_accepts_missing_features() -> None:
    x, y = _separable(500, 3)
    p = complexity.naive_bayes(0).fit(x, y).predict_proba(x)[:, 1]
    assert np.isfinite(p).all()
    assert average_precision_score(y, p) > 0.8


def test_complexity_table() -> None:
    table = complexity.complexity_table(16, 96, 8, 10, 3060, 32)
    assert len(table) == 8
    sizes = table.set_index("search_space")
    assert sizes.loc["pre-registered XGBoost grid", "size"] == "16"
    assert sizes.loc["complete fuzzy rule grid, 8 inputs", "size"] == "6,561"
    assert sizes.loc["ledger feature subsets", "log10_size"] == pytest.approx(28.9)
