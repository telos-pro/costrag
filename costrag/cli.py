"""CostRAG command-line interface.

Subcommands:

* ``costrag run``      — execute an experiment from a YAML config
* ``costrag analyze``  — post-hoc analysis of a JSONL token log
* ``costrag report``   — generate paper-ready tables and figures

This CLI is the user-facing entry point for the project. Inspired by
STELA's CLI and RTK's ``rtk gain``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from costrag.instrumentation.attributor import load, summary
from costrag.instrumentation.reports import (
    mechanism_breakdown_markdown,
    stage_breakdown_markdown,
)


def _cmd_run(args: argparse.Namespace) -> int:
    print(f"[costrag run] config={args.config}")
    print("(experiment dispatcher is implemented per-experiment in"
          " costrag.experiments.*; invoke those directly until the"
          " unified dispatcher is wired up in Week 1)")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    records = load(args.log)
    # Optional: read a resolved.json sidecar to compute $/resolved
    resolved = None
    sidecar = Path(args.log).with_suffix(".resolved.json")
    if sidecar.exists():
        resolved = json.loads(sidecar.read_text())

    s = summary(records, resolved=resolved)
    if args.by == "stage":
        print(stage_breakdown_markdown(s))
    elif args.by == "mechanism":
        print(mechanism_breakdown_markdown(s))
    elif args.by == "all":
        print("## Per-stage breakdown\n")
        print(stage_breakdown_markdown(s))
        print("\n## Per-mechanism breakdown\n")
        print(mechanism_breakdown_markdown(s))
        print("\n## Full summary\n")
        print(json.dumps(s, indent=2, default=str))
    else:
        print(json.dumps(s, indent=2, default=str))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    print(f"[costrag report] runs={args.runs} → {args.out}")
    raise NotImplementedError(
        "Report rendering — implement once experiments produce data."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="costrag")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run an experiment")
    p_run.add_argument("--config", required=True)
    p_run.set_defaults(func=_cmd_run)

    p_an = sub.add_parser("analyze", help="Analyze a JSONL token log")
    p_an.add_argument("--log", required=True)
    p_an.add_argument("--by", default="stage",
                      choices=["stage", "mechanism", "all"])
    p_an.set_defaults(func=_cmd_analyze)

    p_rep = sub.add_parser("report", help="Generate paper tables / figures")
    p_rep.add_argument("--runs", required=True)
    p_rep.add_argument("--figure", default="pareto")
    p_rep.add_argument("--out", required=True)
    p_rep.set_defaults(func=_cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
