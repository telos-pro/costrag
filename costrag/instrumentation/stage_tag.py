"""Thread-local stage tagging.

Every LLM call inherits its stage tag from the surrounding
``stage_tag(...)`` context manager. This is the mechanism by which
``LLMClient.call`` knows whether a call was made during ``summary``,
``metadata``, ``planner``, ``generator``, etc., without each call site
having to pass the stage explicitly.

Similarly, ``query_context(...)`` propagates the current ``query_id``
across the entire controller loop for a query.

Usage
-----
>>> with query_context("q_42"):
...     with stage_tag("retrieval_bootstrap"):
...         retriever.retrieve(query)
...     for t in range(L_max):
...         with stage_tag("planner"):
...             planner.call(prompt)

The context managers are reentrant and nest correctly.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator

_local = threading.local()


def _stack(name: str) -> list[str]:
    """Get the named stack from thread-local storage, creating if needed."""
    stack = getattr(_local, name, None)
    if stack is None:
        stack = []
        setattr(_local, name, stack)
    return stack


@contextmanager
def stage_tag(name: str, **extras) -> Iterator[None]:
    """Push a stage name onto the thread-local stack.

    Parameters
    ----------
    name : str
        Stage identifier (e.g. ``"planner"``, ``"qgen"``).
    **extras : dict
        Optional context (e.g. ``node_id``, ``round``) reserved for
        future enriched logging.
    """
    stack = _stack("stage_stack")
    stack.append(name)
    try:
        yield
    finally:
        stack.pop()


@contextmanager
def query_context(query_id: str) -> Iterator[None]:
    """Set the active query_id for the duration of the block."""
    stack = _stack("query_stack")
    stack.append(query_id)
    try:
        yield
    finally:
        stack.pop()


def current_stage_tag() -> str | None:
    """Return the topmost stage tag, or None if none is active."""
    stack = _stack("stage_stack")
    return stack[-1] if stack else None


def current_query_id() -> str | None:
    """Return the topmost query_id, or None if none is active."""
    stack = _stack("query_stack")
    return stack[-1] if stack else None
