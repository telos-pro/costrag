"""CostRAG: Cost-Stratified RAG with free-signal gating and demand-driven materialization.

Two core mechanisms:

* **SGT** (Score-Gated Termination): the tri-channel (or 2-channel) min-fusion score
  distribution gates planner-LLM invocation. Deterministic rules eliminate calls in
  saturation, failure, and forced-action states; only ambiguous states reach the
  planner LLM.

* **ADM** (Access-Driven Materialization): expensive write-side LLM calls (metadata,
  link relations, hypothetical questions) are deferred until the corresponding node
  is actually retrieved (`hit_count >= k_mat`) or selected for depth-following.

See ``DESIGN.md`` at the project root for the full design rationale.
"""

__version__ = "0.1.0"

from costrag.core import types as types
from costrag.core import score as score
from costrag.core import gate as gate
from costrag.core import lifecycle as lifecycle
from costrag.core import budget as budget
from costrag.core import trajectory as trajectory

__all__ = ["types", "score", "gate", "lifecycle", "budget", "trajectory"]
