"""Dataset loaders + evaluation metrics.

Each dataset has its own loader module that yields tuples in a consistent
schema::

    (query_id: str, query_text: str, gold_answers: list[str])

Evaluation metrics (F1, ROUGE, BLEU) are in ``eval.py`` and are shared
across datasets.

These are stubs; full implementations are filled in Week 2 alongside
the index implementation.
"""
