"""Shared state for one pipeline invocation: config, run record, and the loaded, cleaned, split data."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import pandas as pd

from ledgeraudit import clean, io, split
from ledgeraudit.config import Config
from ledgeraudit.runs import Run

Tables = dict[str, pd.DataFrame]


@dataclass
class Context:
    cfg: Config
    run: Run
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def outputs(self) -> Path:
        return self.cfg.outputs_dir

    @property
    def tables_dir(self) -> Path:
        return self.outputs / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.outputs / "figures"

    @property
    def work_dir(self) -> Path:
        path = self.outputs / "work"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @cached_property
    def raw(self) -> Tables:
        """All 32 tables, typed and validated, after the manifest check."""
        return io.load_tables(self.cfg)

    @cached_property
    def tagged(self) -> Tables:
        """The complete recorded ledger with a burst-day flag on every document table."""
        return clean.tag_burst(self.raw)

    @cached_property
    def clean(self) -> Tables:
        """Burst-day rows removed; counts checked against config."""
        return clean.clean_tables(self.tagged, self.cfg["cleaning"]["expected"])

    @cached_property
    def splits(self) -> pd.DataFrame:
        """entry_id -> train / validation / test for the clean population."""
        return split.entry_splits(self.clean["journal_entries"], self.cfg)

    @cached_property
    def train_entries(self) -> set[str]:
        """The clean entries of the train months: the source of every reference statistic."""
        return set(self.splits.loc[self.splits["split"] == "train", "entry_id"])
