"""Command line entry point: `uv run ledgeraudit <step>`."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Callable
from pathlib import Path

from ledgeraudit.config import load_config
from ledgeraudit.context import Context
from ledgeraudit.parallel import LOG_FORMAT
from ledgeraudit.runs import start_run

log = logging.getLogger("ledgeraudit")

StepFn = Callable[[Context], None]


def _steps() -> dict[str, StepFn]:
    from ledgeraudit import steps

    return {
        "baseline": steps.baseline,
        "eda": steps.eda,
        "rules": steps.rules,
        "analytics": steps.analytics,
        "inject": steps.inject,
        "features": steps.features,
        "train": steps.train,
        "evaluate": steps.evaluate,
        "alternatives": steps.alternatives,
        "replicate": steps.replicate,
        "explain": steps.explain,
        "tableau": steps.tableau,
        "report": steps.report,
    }


ORDER: tuple[str, ...] = (
    "baseline",
    "eda",
    "rules",
    "analytics",
    "inject",
    "features",
    "train",
    "evaluate",
    "alternatives",
    "replicate",
    "explain",
    "tableau",
    "report",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ledgeraudit")
    parser.add_argument("steps", nargs="+", choices=[*ORDER, "all"], help="steps to run in this order, or all")
    parser.add_argument("--config", default=None, help="path to a YAML config (default: config/default.yaml)")
    parser.add_argument("--outputs", default=None, help="write outputs to this directory instead of the config's")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    overrides = {"paths": {"outputs_dir": str(Path(args.outputs).resolve())}} if args.outputs else None
    cfg = load_config(args.config, overrides)
    names = list(ORDER) if "all" in args.steps else list(args.steps)
    # One run record for every step of this invocation, so the results summary never mixes runs.
    run = start_run(cfg, "all" if "all" in args.steps else "+".join(names))
    ctx = Context(cfg=cfg, run=run)
    registry = _steps()
    started = time.perf_counter()
    for name in names:
        t0 = time.perf_counter()
        log.info("step %s: start (run %s)", name, run.run_id)
        registry[name](ctx)
        ctx.timings[name] = round(time.perf_counter() - t0, 2)
        log.info("step %s: done in %.1fs", name, ctx.timings[name])
    ctx.timings["total"] = round(time.perf_counter() - started, 2)
    run.write_metrics("runtime", {"seconds": ctx.timings})
    return 0


if __name__ == "__main__":
    sys.exit(main())
