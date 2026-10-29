from __future__ import annotations

import pandas as pd
import pytest

from tests.fixtures.builder import standard_ledger

Tables = dict[str, pd.DataFrame]


@pytest.fixture(scope="session")
def ledger_cached() -> Tables:
    return standard_ledger(seed=0)


@pytest.fixture
def ledger(ledger_cached: Tables) -> Tables:
    """A fresh shallow copy per test (pandas copy-on-write keeps the cached tables unchanged)."""
    return {name: frame.copy() for name, frame in ledger_cached.items()}
