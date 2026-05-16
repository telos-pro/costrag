"""CostRAG: Cost-Stratified RAG with free-signal gating and demand-driven materialization.

Two core mechanisms:

* **SGT** (Score-Gated Termination): the two-channel min-fusion score
  distribution gates planner-LLM invocation. Deterministic rules eliminate calls in
  saturation, failure, and forced-action states; only ambiguous states reach the
  planner LLM.

* **ADM** (Access-Driven Materialization): the expensive write-side LLM call
  (A-MEM link-relation judgment) is deferred until the corresponding note is
  selected for depth-following (`READ_DEPTH`).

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
