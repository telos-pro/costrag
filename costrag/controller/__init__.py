"""CostRAG test-time controller with SGT prefilter.

The controller orchestrates the read loop over the index. On each
iteration it:

1. Asks the ``ScoreGate`` whether the next action is determined.
2. If yes, executes the gate's choice without invoking the planner LLM.
3. If no, invokes the planner LLM as a fallback.
4. Executes the chosen action (read_breadth / read_depth / final).
5. Logs the round to a ``Trajectory``.
"""

from costrag.controller.actions import dispatch
from costrag.controller.loop import CostRAGController

__all__ = ["CostRAGController", "dispatch"]
