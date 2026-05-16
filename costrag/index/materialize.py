"""Materialization strategies (sync vs async).

The default in CostRAG is **synchronous materialization**: when a node
crosses the ``k_mat`` threshold, the LLM call happens immediately,
inline with the retrieval flow. This is the simplest and easiest to
reason about; it adds latency to the triggering query but is acceptable
in research settings.

An **asynchronous** variant is provided as a hook for future work: the
materialization request is enqueued to a background worker, the
triggering query uses the proxy score for one more round, and
subsequent queries benefit from the materialized field.

For the CIKM paper, all experiments use sync. Async is documented for
production deployment guidance.
"""

from __future__ import annotations

import queue
import threading
from typing import Callable


class AsyncMaterializationQueue:
    """Background worker queue for async materialization.

    Reserved for future work; not used in the paper's experiments.
    """

    def __init__(self, worker: Callable[..., None], n_threads: int = 1) -> None:
        self.worker = worker
        self.q: queue.Queue = queue.Queue()
        self.threads = [
            threading.Thread(target=self._run, daemon=True) for _ in range(n_threads)
        ]
        for t in self.threads:
            t.start()

    def enqueue(self, *args, **kwargs) -> None:
        self.q.put((args, kwargs))

    def _run(self) -> None:
        while True:
            args, kwargs = self.q.get()
            try:
                self.worker(*args, **kwargs)
            finally:
                self.q.task_done()
