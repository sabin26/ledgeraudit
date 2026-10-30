"""Naive Bayes as a tractable Bayesian network, and the sizes of the search spaces behind the design choices.

Exact inference in a Bayesian network of unrestricted structure is NP-hard (Cooper 1990) and learning its structure
is NP-complete (Chickering 1996); the naive Bayes structure (every feature depends on the label only) fixes the
structure and makes inference linear in the number of features. The table below counts what each alternative would
have to search: grid points, feature subsets, fuzzy rule grids and rule bases, and directed acyclic graphs
(Robinson 1973; OEIS A003024). The counts are exact; nothing in it is measured.
"""

from __future__ import annotations

import math
from functools import cache

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import QuantileTransformer


def naive_bayes(seed: int) -> Pipeline:
    """Gaussian naive Bayes on normal-scored features; a missing feature (not applicable to the entry) is 0, as for
    the unsupervised detectors."""
    return make_pipeline(
        SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True),
        QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=seed),
        GaussianNB(),
    )


@cache
def dag_count(n: int) -> int:
    """Labelled directed acyclic graphs on n nodes (Robinson 1973; OEIS A003024):
    a(n) = sum_k (-1)^(k+1) C(n, k) 2^(k(n-k)) a(n-k), a(0) = 1."""
    if n == 0:
        return 1
    return sum((-1) ** (k + 1) * math.comb(n, k) * 2 ** (k * (n - k)) * dag_count(n - k) for k in range(1, n + 1))


def _log10(value: int) -> float:
    digits = len(str(value))
    lead = int(str(value)[:15])
    return math.log10(lead) + digits - 15 if digits > 15 else math.log10(value)


def _size(value: int) -> str:
    return f"{value:,}" if value < 10**9 else f"about 10^{_log10(value):.1f}"


def complexity_table(
    grid_points: int,
    ledger_features: int,
    fuzzy_inputs: int,
    fuzzy_rules: int,
    fuzzy_evaluations: int,
    search_budget: int,
) -> pd.DataFrame:
    terms = 3
    rows: list[tuple[str, int, str, str]] = [
        (
            "pre-registered XGBoost grid",
            grid_points,
            f"{grid_points} (all)",
            "exhaustive over 4 parameters x 2 values",
        ),
        (
            "ledger feature subsets",
            2**ledger_features,
            "0 (not searched)",
            f"2^{ledger_features}; best-subset selection is NP-hard in general, so wrappers use heuristics",
        ),
        (
            f"complete fuzzy rule grid, {fuzzy_inputs} inputs",
            terms**fuzzy_inputs,
            "n/a",
            f"{terms}^{fuzzy_inputs} rules with every input in the antecedent",
        ),
        (
            f"complete fuzzy rule grid, all {ledger_features} ledger features",
            terms**ledger_features,
            "n/a",
            "why the fuzzy system uses a few inputs and learns its rules (rule explosion)",
        ),
        (
            f"fuzzy rule bases of {fuzzy_rules} rules over {fuzzy_inputs} inputs",
            (4**fuzzy_inputs) ** fuzzy_rules,
            f"{fuzzy_evaluations:,} (genetic algorithm)",
            "each antecedent: don't care, low, medium or high; membership functions on top",
        ),
        (
            f"Bayesian-network structures over {ledger_features + 1} variables",
            dag_count(ledger_features + 1),
            "0 (not searched)",
            "structure learning is NP-complete and exact inference NP-hard in general",
        ),
        (
            "naive Bayes structure",
            1,
            "1",
            "fixed structure: inference linear in the number of features",
        ),
        (
            "continuous 7-parameter XGBoost box",
            0,
            f"{search_budget} per strategy",
            "uncountable; random search, genetic algorithm and Bayesian optimisation sample it",
        ),
    ]
    return pd.DataFrame(
        [
            {
                "search_space": name,
                "size": "uncountable" if size == 0 else _size(size),
                "log10_size": float("nan") if size == 0 else round(_log10(size), 1),
                "evaluated": evaluated,
                "note": note,
            }
            for name, size, evaluated, note in rows
        ]
    )
