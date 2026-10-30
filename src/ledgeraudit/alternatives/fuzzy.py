"""Fuzzy logic in two roles.

1. A genetic fuzzy system (Cordón et al. 2001; Herrera 2008) as an alternative Layer 3 detector: a Pittsburgh-style
   genetic algorithm learns a whole fuzzy rule base at once, both the membership functions of every input and the
   rules "IF x1 is high AND x3 is low THEN violation (weight w)". Inputs are mapped to their train percentile, each
   carries three terms (low, medium, high) forming a Ruspini partition, a rule fires with the product of its
   memberships, and an entry's score is the largest weighted firing over the rules. Fitness is average precision on
   train minus a small penalty per antecedent, so shorter rules win ties.
2. Linguistic risk grades (Zadeh 1975): a calibrated probability expressed as degrees of membership in
   "unlikely", "possible", "likely" and "very likely" instead of one crisp band.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import average_precision_score

TERMS = ("low", "medium", "high")
GRADES = ("unlikely", "possible", "likely", "very likely")
_EPS = 1e-9


def percentiles(sorted_values: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    """Mid-rank empirical CDF of each column against its sorted train values; missing stays missing."""
    out = np.full(x.shape, np.nan)
    for j, ref in enumerate(sorted_values):
        col = x[:, j]
        ok = ~np.isnan(col)
        if len(ref) == 0:
            continue
        left = np.searchsorted(ref, col[ok], side="left")
        right = np.searchsorted(ref, col[ok], side="right")
        out[ok, j] = (left + right) / (2.0 * len(ref))
    return out


def memberships(u: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """Low / medium / high membership of percentiles `u` for sorted peaks (p1, p2, p3): low is 1 up to p1 and 0
    from p2, high is 0 up to p2 and 1 from p3, medium is the rest, so the three sum to 1. A missing input (feature
    not applicable to the entry) has membership 0 in every term."""
    p1, p2, p3 = (float(v) for v in peaks)
    with np.errstate(invalid="ignore"):
        low = np.clip((p2 - u) / max(p2 - p1, _EPS), 0.0, 1.0)
        high = np.clip((u - p2) / max(p3 - p2, _EPS), 0.0, 1.0)
    out = np.column_stack([low, 1.0 - low - high, high])
    out[np.isnan(u)] = 0.0
    return out


def rule_scores(
    u: np.ndarray, peaks: np.ndarray, antecedents: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per entry: the largest weighted firing strength and the index of the rule that gave it (-1 when none
    fired). Antecedent 0 is "don't care"; 1-3 are low, medium and high; a rule with no antecedent never fires."""
    n = len(u)
    grades = [memberships(u[:, i], peaks[i]) for i in range(u.shape[1])]
    best, which = np.zeros(n), np.full(n, -1)
    for r, (rule, weight) in enumerate(zip(antecedents, weights, strict=True)):
        active = np.flatnonzero(rule)
        if len(active) == 0:
            continue
        firing = np.full(n, float(weight))
        for i in active:
            firing *= grades[i][:, rule[i] - 1]
        better = firing > best
        best, which = np.where(better, firing, best), np.where(better, r, which)
    return best, which


class GeneticFuzzyClassifier(ClassifierMixin, BaseEstimator):
    """A fuzzy rule-based classifier whose membership functions, rules and rule weights are learned together by a
    genetic algorithm. `predict_proba` returns the rule-base score, which is calibrated afterwards like the other
    models."""

    def __init__(
        self,
        n_rules: int = 10,
        population: int = 60,
        generations: int = 50,
        tournament: int = 3,
        elite: int = 2,
        dont_care: float = 0.75,
        crossover: float = 0.9,
        parsimony: float = 0.01,
        random_state: int = 0,
    ) -> None:
        self.n_rules = n_rules
        self.population = population
        self.generations = generations
        self.tournament = tournament
        self.elite = elite
        self.dont_care = dont_care
        self.crossover = crossover
        self.parsimony = parsimony
        self.random_state = random_state

    # Chromosome: peaks (k, 3) sorted in [0, 1]; antecedents (R, k) in 0..3; weights (R,) in [0, 1].
    def _random(self, rng: np.random.Generator, k: int) -> dict[str, np.ndarray]:
        antecedents = rng.integers(1, 4, (self.n_rules, k))
        antecedents[rng.random((self.n_rules, k)) < self.dont_care] = 0
        return {
            "peaks": np.sort(rng.random((k, 3)), axis=1),
            "antecedents": antecedents,
            "weights": rng.random(self.n_rules),
        }

    def _fitness(self, ind: dict[str, np.ndarray], u: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        score, _ = rule_scores(u, ind["peaks"], ind["antecedents"], ind["weights"])
        ap = float(average_precision_score(y, score)) if score.max() > 0 else float(y.mean())
        size = float((ind["antecedents"] > 0).sum()) / ind["antecedents"].size
        return ap - self.parsimony * size, ap

    def _pick(
        self, pop: list[dict[str, np.ndarray]], fitness: np.ndarray, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        """Tournament selection."""
        contenders = rng.choice(len(pop), self.tournament, replace=False)
        return pop[int(contenders[np.argmax(fitness[contenders])])]

    def _child(
        self, a: dict[str, np.ndarray], b: dict[str, np.ndarray], rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        k = a["peaks"].shape[0]
        if rng.random() < self.crossover:
            from_b = np.less(rng.random(self.n_rules), 0.5)
            inputs_b = np.less(rng.random(k), 0.5)
            child = {
                "peaks": np.where(inputs_b[:, None], b["peaks"], a["peaks"]),
                "antecedents": np.where(from_b[:, None], b["antecedents"], a["antecedents"]),
                "weights": np.where(from_b, b["weights"], a["weights"]),
            }
        else:
            child = {name: value.copy() for name, value in a.items()}
        flip = rng.random(child["antecedents"].shape) < 2.0 / child["antecedents"].size
        child["antecedents"] = np.where(flip, rng.integers(0, 4, child["antecedents"].shape), child["antecedents"])
        nudge = rng.random(self.n_rules) < 0.2
        child["weights"] = np.clip(child["weights"] + nudge * rng.normal(0.0, 0.1, self.n_rules), 0.0, 1.0)
        shift = rng.random((k, 1)) < 1.0 / k
        child["peaks"] = np.sort(np.clip(child["peaks"] + shift * rng.normal(0.0, 0.05, (k, 3)), 0.0, 1.0), axis=1)
        return child

    def fit(self, x: Any, y: Any) -> GeneticFuzzyClassifier:
        data = _matrix(x)
        target = np.asarray(y, dtype=int)
        self.feature_names_ = (
            list(x.columns) if isinstance(x, pd.DataFrame) else [f"x{i}" for i in range(data.shape[1])]
        )
        self.classes_ = np.array([0, 1])
        self.reference_ = [np.sort(col[~np.isnan(col)]) for col in data.T]
        u = percentiles(self.reference_, data)
        rng = np.random.default_rng(self.random_state)
        k = data.shape[1]
        pop = [self._random(rng, k) for _ in range(self.population)]
        scored = [self._fitness(ind, u, target) for ind in pop]
        history = []
        for generation in range(self.generations + 1):
            fitness = np.array([s[0] for s in scored])
            best = int(np.argmax(fitness))
            history.append(
                {
                    "generation": generation,
                    "best_fitness": float(fitness[best]),
                    "best_train_average_precision": scored[best][1],
                    "mean_fitness": float(fitness.mean()),
                    "best_active_antecedents": int((pop[best]["antecedents"] > 0).sum()),
                }
            )
            if generation == self.generations:
                break
            order = np.argsort(-fitness, kind="stable")
            nxt = [pop[i] for i in order[: self.elite]]
            nxt_scored = [scored[i] for i in order[: self.elite]]
            while len(nxt) < self.population:
                child = self._child(self._pick(pop, fitness, rng), self._pick(pop, fitness, rng), rng)
                nxt.append(child)
                nxt_scored.append(self._fitness(child, u, target))
            pop, scored = nxt, nxt_scored
        winner = pop[int(np.argmax([s[0] for s in scored]))]
        self.peaks_, self.antecedents_, self.weights_ = winner["peaks"], winner["antecedents"], winner["weights"]
        self.history_ = pd.DataFrame(history)
        return self

    def decision_function(self, x: Any) -> np.ndarray:
        u = percentiles(self.reference_, _matrix(x))
        return rule_scores(u, self.peaks_, self.antecedents_, self.weights_)[0]

    def predict_proba(self, x: Any) -> np.ndarray:
        s = self.decision_function(x)
        return np.column_stack([1.0 - s, s])

    def predict(self, x: Any) -> np.ndarray:
        return (self.decision_function(x) >= 0.5).astype(int)

    def rules(self) -> pd.DataFrame:
        """The learned rule base in words; rules without antecedents or with weight 0 never fire and are left out."""
        rows = []
        for r, (rule, weight) in enumerate(zip(self.antecedents_, self.weights_, strict=True)):
            active = np.flatnonzero(rule)
            if len(active) == 0 or weight <= 0:
                continue
            clauses = [f"{self.feature_names_[i]} is {TERMS[rule[i] - 1]}" for i in active]
            rows.append(
                {
                    "rule": r + 1,
                    "if": " AND ".join(clauses),
                    "then": "violation",
                    "weight": float(weight),
                    "antecedents": len(active),
                }
            )
        return pd.DataFrame(rows, columns=["rule", "if", "then", "weight", "antecedents"])

    def membership_table(self) -> pd.DataFrame:
        """Every input's percentile peaks (p1, p2, p3) as learned."""
        return pd.DataFrame(
            {
                "input": self.feature_names_,
                "p1_low_until": self.peaks_[:, 0],
                "p2_medium_peak": self.peaks_[:, 1],
                "p3_high_from": self.peaks_[:, 2],
                "used_by_rules": (self.antecedents_ > 0).sum(axis=0),
            }
        )


def _matrix(x: Any) -> np.ndarray:
    if isinstance(x, pd.DataFrame):
        return x.to_numpy(dtype=float, na_value=np.nan)
    return np.asarray(x, dtype=float)


def grade_memberships(p: np.ndarray, breakpoints: list[float]) -> np.ndarray:
    """Membership of probabilities in the four grades, a Ruspini partition of trapezoids from six sorted
    breakpoints b0..b5: "unlikely" falls from b0 to b1, "possible" rises b0-b1 and falls b2-b3, "likely" rises b2-b3
    and falls b4-b5, "very likely" rises from b4 to b5."""
    b0, b1, b2, b3, b4, b5 = (float(v) for v in breakpoints)
    if not b0 < b1 <= b2 < b3 <= b4 < b5:
        raise ValueError(f"grade breakpoints must be increasing: {breakpoints}")
    return np.column_stack(
        [
            np.interp(p, [0.0, b0, b1, 1.0], [1.0, 1.0, 0.0, 0.0]),
            np.interp(p, [0.0, b0, b1, b2, b3, 1.0], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
            np.interp(p, [0.0, b2, b3, b4, b5, 1.0], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
            np.interp(p, [0.0, b4, b5, 1.0], [0.0, 0.0, 1.0, 1.0]),
        ]
    )


def dominant_grade(p: np.ndarray, breakpoints: list[float]) -> np.ndarray:
    """Index of the grade with the largest membership (the higher grade on a tie at a crossover point)."""
    m = grade_memberships(p, breakpoints)
    return np.asarray(len(GRADES) - 1 - np.argmax(m[:, ::-1], axis=1))


def grade_table(
    y: np.ndarray, p: np.ndarray, low: np.ndarray, high: np.ndarray, breakpoints: list[float], replicates: int
) -> pd.DataFrame:
    """Per dominant grade: entries per replicate, the observed violation rate, the membership-weighted violation
    rate, the mean probability, and the share whose bootstrap interval ends fall in different grades."""
    m = grade_memberships(p, breakpoints)
    grade = dominant_grade(p, breakpoints)
    spans = dominant_grade(low, breakpoints) != dominant_grade(high, breakpoints)
    rows = []
    for g, name in enumerate(GRADES):
        sel = grade == g
        weight = m[:, g]
        rows.append(
            {
                "grade": name,
                "entries_per_replicate": float(sel.sum()) / replicates,
                "violation_rate": float(y[sel].mean()) if sel.any() else float("nan"),
                "membership_weighted_violation_rate": float((weight * y).sum() / weight.sum())
                if weight.sum()
                else float("nan"),
                "mean_probability": float(p[sel].mean()) if sel.any() else float("nan"),
                "interval_spans_grades_share": float(spans[sel].mean()) if sel.any() else float("nan"),
            }
        )
    return pd.DataFrame(rows)
