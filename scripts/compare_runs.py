"""Compare two pipeline output directories (`make reproduce-check`).

Every table, metrics file, finding, injection log, Tableau extract and figure must be byte-identical between
the two directories, apart from what records time or the run itself: the runtime table and figure, world build
timings, seconds in metrics files, run ids and the runtime section of the results summary. Prints every
difference and exits with status 1 if there is one.

Usage: uv run python scripts/compare_runs.py <outputs_a> <outputs_b>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

# Outputs that record time, not results.
TIMED = {"runtime", "world_timings"}
SECONDS_KEYS = {"seconds", "runtime_seconds"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files(root: Path, sub: str) -> dict[str, Path]:
    base = root / sub
    return {str(p.relative_to(base)): p for p in sorted(base.rglob("*")) if p.is_file()} if base.exists() else {}


def compare_files(a: Path, b: Path, sub: str, skip: set[str]) -> list[str]:
    fa, fb = files(a, sub), files(b, sub)
    fa = {k: v for k, v in fa.items() if Path(k).stem not in skip}
    fb = {k: v for k, v in fb.items() if Path(k).stem not in skip}
    diffs = [f"{sub}/{name}: only in {a if name in fa else b}" for name in sorted(set(fa) ^ set(fb))]
    diffs += [
        f"{sub}/{name}: content differs" for name in sorted(set(fa) & set(fb)) if digest(fa[name]) != digest(fb[name])
    ]
    return diffs


def without_seconds(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: without_seconds(v) for k, v in value.items() if k not in SECONDS_KEYS}
    if isinstance(value, list):
        return [without_seconds(v) for v in value]
    return value


def latest_metrics(root: Path) -> dict[str, Any]:
    """Each metrics file from the latest run that wrote it."""
    out: dict[str, Any] = {}
    for run in sorted((root / "runs").iterdir()):
        for path in sorted((run / "metrics").glob("*.json")):
            if path.stem != "runtime":
                out[path.stem] = without_seconds(json.loads(path.read_text(encoding="utf-8")))
    return out


def summary_body(root: Path) -> list[str]:
    """results_summary.md without the run table and the runtime section."""
    path = root / "results_summary.md"
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").split("\n## Runtime")[0]
    return [line for line in text.splitlines() if not (line.startswith("| ") and "Z_" in line)]


def compare(a: Path, b: Path) -> list[str]:
    diffs: list[str] = []
    for sub in ("tables", "findings", "injection", "tableau", "figures"):
        diffs += compare_files(a, b, sub, TIMED)
    for name in ("h1_verdict.json",):
        if (a / name).exists() != (b / name).exists() or ((a / name).exists() and digest(a / name) != digest(b / name)):
            diffs.append(f"{name}: differs")
    ma, mb = latest_metrics(a), latest_metrics(b)
    diffs += [f"metrics/{key}.json: differs" for key in sorted(set(ma) | set(mb)) if ma.get(key) != mb.get(key)]
    if summary_body(a) != summary_body(b):
        diffs.append("results_summary.md: differs outside the run table and runtimes")
    return diffs


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    a, b = Path(argv[0]), Path(argv[1])
    diffs = compare(a, b)
    counted = {sub: len(files(a, sub)) for sub in ("tables", "findings", "injection", "tableau", "figures")}
    print(f"compared {a} and {b}: " + ", ".join(f"{n} {sub} files" for sub, n in counted.items()))
    if diffs:
        print(f"{len(diffs)} differences:")
        print("\n".join(f"  {d}" for d in diffs))
        return 1
    print("identical apart from runtimes and run ids")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
