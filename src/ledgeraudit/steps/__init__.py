"""The pipeline steps called by the CLI, one module per stage. Each step writes its tables, figures and metrics."""

from __future__ import annotations

from ledgeraudit.context import Context
from ledgeraudit.steps.data import baseline, eda
from ledgeraudit.steps.deliverables import report, tableau
from ledgeraudit.steps.injection import inject
from ledgeraudit.steps.modelling import features, train
from ledgeraudit.steps.natural import analytics, rules


def evaluate(ctx: Context) -> None:
    """Test-world evaluation, sampling baseline, H1 verdict, ablations, exploratory analyses, robustness and error
    analysis."""
    from ledgeraudit.evaluate.main import run

    run(ctx)


def alternatives(ctx: Context) -> None:
    """Exploratory alternatives: search strategies, a genetic fuzzy system, naive Bayes, conformal prediction and
    linguistic risk grades."""
    from ledgeraudit.alternatives.main import run

    run(ctx)


def replicate(ctx: Context) -> None:
    """Exploratory replication: the frozen framework on a second simulated business."""
    from ledgeraudit.evaluate.replication import run

    run(ctx)


def explain(ctx: Context) -> None:
    """SHAP, stability and fidelity, transparent vs opaque outputs, the H2 rubric and false-positive analysis."""
    from ledgeraudit.explain.main import run

    run(ctx)


__all__ = [
    "alternatives",
    "analytics",
    "baseline",
    "eda",
    "evaluate",
    "explain",
    "features",
    "inject",
    "replicate",
    "report",
    "rules",
    "tableau",
    "train",
]
