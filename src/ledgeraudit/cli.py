"""Command line entry point: `uv run ledgeraudit <step>`."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Callable

from ledgeraudit.config import load_config
from ledgeraudit.context import Context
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
    "explain",
    "tableau",
    "report",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ledgeraudit")
    parser.add_argument("step", choices=[*ORDER, "all"])
    parser.add_argument("--config", default=None, help="path to a YAML config (default: config/default.yaml)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    run = start_run(cfg, args.step)
    ctx = Context(cfg=cfg, run=run)
    registry = _steps()
    names = list(ORDER) if args.step == "all" else [args.step]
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
