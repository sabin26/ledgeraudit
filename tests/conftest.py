from __future__ import annotations

import pandas as pd
import pytest
from hypothesis import settings

from tests.fixtures.builder import standard_ledger

Tables = dict[str, pd.DataFrame]

# Derandomised so that `make check` gives the same examples on every run.
settings.register_profile("deterministic", derandomize=True, print_blob=True)
settings.load_profile("deterministic")


@pytest.fixture(scope="session")
def ledger_cached() -> Tables:
    return standard_ledger(seed=0)


@pytest.fixture
def ledger(ledger_cached: Tables) -> Tables:
    """A fresh shallow copy per test (pandas copy-on-write keeps the cached tables unchanged)."""
    return {name: frame.copy() for name, frame in ledger_cached.items()}
