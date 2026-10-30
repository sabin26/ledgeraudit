"""Hyperparameter search strategies on a bounded box, compared at an equal number of evaluations with the
pre-registered grid (docs/decisions.md D-38):

- random search (Bergstra and Bengio 2012);
- a real-coded genetic algorithm (Holland 1992): tournament selection, BLX-alpha crossover, Gaussian mutation and
  elitism;
- Bayesian optimisation (Snoek, Larochelle and Adams 2012): a Gaussian-process surrogate with a Matern kernel and
  expected improvement over random candidates.

Every strategy proposes points in the unit cube and `Space` decodes them to parameters. The genetic algorithm and
Bayesian optimisation start from the first `initial` points of the random-search stream, so the three strategies
share their first evaluations and differ only in how they continue.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

METHODS = ("random", "genetic", "bayesian")


@dataclass(frozen=True)
class Dimension:
    name: str
    low: float
    high: float
    log: bool = False
    integer: bool = False
    step: int = 1

    def decode(self, u: float) -> float | int:
        u = min(max(float(u), 0.0), 1.0)
        if self.log:
            value = math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low)))
        else:
            value = self.low + u * (self.high - self.low)
        if self.integer:
            stepped = int(round(value / self.step) * self.step)
            return int(min(max(stepped, self.low), self.high))
        # Four significant digits: readable tables, and nearly equal points share a cache entry.
        return float(f"{value:.4g}")


@dataclass(frozen=True)
class Space:
    dimensions: tuple[Dimension, ...]

    @property
    def size(self) -> int:
        return len(self.dimensions)

    def decode(self, u: np.ndarray) -> dict[str, Any]:
        return {d.name: d.decode(v) for d, v in zip(self.dimensions, u, strict=True)}


def space_from_config(cfg: dict[str, dict[str, Any]]) -> Space:
    """`{name: {low, high, log?, integer?, step?}}` in config order."""
    return Space(
        tuple(
            Dimension(
                name,
                float(spec["low"]),
                float(spec["high"]),
                bool(spec.get("log", False)),
                bool(spec.get("integer", False)),
                int(spec.get("step", 1)),
            )
            for name, spec in cfg.items()
        )
    )


@dataclass
class Tracker:
    """Evaluates proposals through a cache shared by the strategies and records every proposal. A repeated point
    costs a proposal but no refit."""

    objective: Callable[[dict[str, Any]], float]
    space: Space
    cache: dict[tuple[tuple[str, Any], ...], float] = field(default_factory=dict)
    rows: list[dict[str, Any]] = field(default_factory=list)

    def evaluator(self, method: str) -> Callable[[np.ndarray], float]:
        def evaluate(u: np.ndarray) -> float:
            params = self.space.decode(u)
            key = tuple(sorted(params.items()))
            cached = key in self.cache
            if not cached:
                self.cache[key] = float(self.objective(params))
            value = self.cache[key]
            n = sum(r["method"] == method for r in self.rows) + 1
            self.rows.append({"method": method, "evaluation": n, **params, "objective": value, "cached": cached})
            return value

        return evaluate

    def history(self) -> pd.DataFrame:
        out = pd.DataFrame(self.rows)
        out["best_so_far"] = out.groupby("method")["objective"].cummax()
        return out


def random_search(evaluate: Callable[[np.ndarray], float], points: np.ndarray) -> None:
    for u in points:
        evaluate(u)


def genetic_search(
    evaluate: Callable[[np.ndarray], float],
    initial: np.ndarray,
    budget: int,
    rng: np.random.Generator,
    *,
    tournament: int = 2,
    alpha: float = 0.3,
    mutation_sd: float = 0.15,
    elite: int = 1,
) -> None:
    """Real-coded GA with a population the size of `initial`; stops after `budget` proposals."""
    population = np.array(initial, dtype=float)
    size, dims = population.shape
    fitness = np.array([evaluate(u) for u in population])
    used = size

    def pick() -> np.ndarray:
        contenders = rng.choice(size, tournament, replace=False)
        return population[contenders[np.argmax(fitness[contenders])]]

    while used < budget:
        order = np.argsort(-fitness, kind="stable")
        keep = population[order[:elite]], fitness[order[:elite]]
        children = []
        for _ in range(min(size - elite, budget - used)):
            a, b = pick(), pick()
            low, high = np.minimum(a, b), np.maximum(a, b)
            span = high - low
            child = rng.uniform(low - alpha * span, high + alpha * span)
            mutate = rng.random(dims) < 1.0 / dims
            child = np.clip(child + mutate * rng.normal(0.0, mutation_sd, dims), 0.0, 1.0)
            children.append(child)
        scores = np.array([evaluate(c) for c in children])
        used += len(children)
        population = np.vstack([keep[0], np.array(children)])
        fitness = np.concatenate([keep[1], scores])
        size = len(population)


def bayesian_search(
    evaluate: Callable[[np.ndarray], float],
    initial: np.ndarray,
    budget: int,
    rng: np.random.Generator,
    *,
    candidates: int = 2000,
    xi: float = 0.001,
) -> None:
    """GP-EI: fit the surrogate to every evaluation so far, evaluate the candidate with the largest expected
    improvement. Candidates are uniform in the cube plus perturbations of the best point."""
    x = np.array(initial, dtype=float)
    y = np.array([evaluate(u) for u in x])
    dims = x.shape[1]
    while len(y) < budget:
        kernel = ConstantKernel(1.0) * Matern(length_scale=np.full(dims, 0.3), nu=2.5) + WhiteKernel(1e-4)
        gp = GaussianProcessRegressor(
            kernel, normalize_y=True, n_restarts_optimizer=2, random_state=int(rng.integers(2**31))
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(x, y)
        best = x[int(np.argmax(y))]
        local = np.clip(best + rng.normal(0.0, 0.05, (candidates // 4, dims)), 0.0, 1.0)
        pool = np.vstack([rng.random((candidates, dims)), local])
        mean, sd = gp.predict(pool, return_std=True)
        gain = mean - y.max() - xi
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(sd > 0, gain / sd, 0.0)
        ei = np.where(sd > 0, gain * norm.cdf(z) + sd * norm.pdf(z), 0.0)
        chosen = pool[int(np.argmax(ei))]
        x = np.vstack([x, chosen])
        y = np.append(y, evaluate(chosen))


def run_all(
    objective: Callable[[dict[str, Any]], float],
    space: Space,
    budget: int,
    initial: int,
    seed: int,
    ga: dict[str, Any],
    bayes: dict[str, Any],
) -> pd.DataFrame:
    """The three strategies at `budget` proposals each, sharing a cache and their first `initial` points."""
    tracker = Tracker(objective, space)
    points = np.random.default_rng(seed).random((budget, space.size))
    random_search(tracker.evaluator("random"), points)
    genetic_search(
        tracker.evaluator("genetic"),
        points[:initial],
        budget,
        np.random.default_rng(seed + 1),
        tournament=int(ga["tournament"]),
        alpha=float(ga["alpha"]),
        mutation_sd=float(ga["mutation_sd"]),
        elite=int(ga["elite"]),
    )
    bayesian_search(
        tracker.evaluator("bayesian"),
        points[:initial],
        budget,
        np.random.default_rng(seed + 2),
        candidates=int(bayes["candidates"]),
        xi=float(bayes["xi"]),
    )
    return tracker.history()
