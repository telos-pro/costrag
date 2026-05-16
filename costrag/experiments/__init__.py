"""Experiment scripts (E1–E7).

Each script is a runnable module that:

1. Loads its config from YAML.
2. Builds the appropriate index, controller, backends.
3. Runs the experiment, writing JSONL token logs and per-query results
   to ``runs/<experiment_id>/``.
4. Emits a summary table to stdout.

The actual analysis (Pareto plots, $-cost decomposition) is done
*after* execution by ``costrag analyze`` / ``costrag report`` reading
the JSONL logs.
"""
