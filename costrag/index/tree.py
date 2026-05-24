"""Hybrid RAPTOR tree index — wraps the external RAPTOR package.

The RAPTOR repository (default ``/Users/george/Code/raptor/raptor``,
overridable via ``$COSTRAG_RAPTOR_ROOT``) builds the cluster-summary
tree. CostRAG does **not** use RAPTOR's own retriever: it flattens the
tree into ``TreeNode`` objects and runs its own two-channel
``min(s_sem, s_kw)`` collapsed-tree retrieval (DESIGN §3, ``retriever.py``).

* RAPTOR's per-cluster summarization is routed through CostRAG's
  instrumented ``LLMClient`` (stage ``summary``), so build-time tokens/$
  land in the same token log.
* Tree-node vectors used for retrieval are (re-)embedded with CostRAG's
  own ``Embedder``, guaranteeing the query and the nodes share one
  encoder.

The RAPTOR API used here — ``RetrievalAugmentationConfig(embedding_model=,
summarization_model=)``, ``RetrievalAugmentation(config=).add_documents``,
``Tree.all_nodes`` / ``Tree.layer_to_nodes``, ``Node.text/index/children``
— was verified against the package source in ``references/raptor/raptor``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

from costrag.backends.base import LLMClient
from costrag.backends.embedder import Embedder
from costrag.core.lifecycle import MaterializationScheduler
from costrag.core.types import ChannelScore, TreeNode
from costrag.index.base import Index
from costrag.index.retriever import Candidate, tokenize, two_channel_retrieve
from costrag.instrumentation.stage_tag import stage_tag

# The tree-retrieval RAPTOR package lives at ``references/raptor/raptor``;
# ``references/raptor`` is the directory placed on sys.path so ``import
# raptor`` resolves the package (which, being a package, takes precedence
# over the unrelated ``raptor.py`` script co-located in that directory).
_DEFAULT_RAPTOR_ROOT = str(
    Path(__file__).resolve().parents[3] / "references" / "raptor"
)


def _import_raptor(root: str):
    """Put the RAPTOR repo on ``sys.path`` and import the retrieval package."""
    if root not in sys.path:
        sys.path.insert(0, root)
    import raptor  # noqa: F401

    if not hasattr(raptor, "RetrievalAugmentation"):
        raise ImportError(
            f"The 'raptor' package imported from {root!r} is not the "
            f"tree-retrieval RAPTOR (no RetrievalAugmentation export). "
            f"Set $COSTRAG_RAPTOR_ROOT to the directory containing the "
            f"correct raptor package."
        )
    return raptor


def _build_summarizer(llm: LLMClient):
    """A RAPTOR ``BaseSummarizationModel`` backed by our instrumented LLM."""
    from raptor.SummarizationModels import BaseSummarizationModel

    class _CostRAGSummarizer(BaseSummarizationModel):
        def summarize(self, context, max_tokens: int = 256, **kwargs) -> str:  # noqa: D102
            with stage_tag("summary"):
                return llm.call(
                    "Write a concise summary of the following text, "
                    "keeping as many key details as possible:\n\n" + str(context),
                    max_tokens=max_tokens,
                )

    return _CostRAGSummarizer()


class TreeIndex(Index):
    """RAPTOR tree, retrieved with CostRAG two-channel min-fusion.

    Parameters
    ----------
    embedder    : Encoder for node and query vectors.
    llm         : LLM used for RAPTOR's cluster summarization.
    raptor_root : Path to the RAPTOR repository (defaults to
                  ``$COSTRAG_RAPTOR_ROOT`` or the local checkout).
    """

    def __init__(
        self,
        embedder: Embedder,
        llm: LLMClient,
        *,
        raptor_root: Optional[str] = None,
    ) -> None:
        self.embedder = embedder
        self.llm = llm
        self.raptor_root = raptor_root or os.getenv(
            "COSTRAG_RAPTOR_ROOT", _DEFAULT_RAPTOR_ROOT
        )
        self.nodes: dict[str, TreeNode] = {}
        self._order: list[str] = []

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self, text: str) -> None:
        """Build the RAPTOR tree for one document and flatten it."""
        _import_raptor(self.raptor_root)
        from raptor import RetrievalAugmentation, RetrievalAugmentationConfig
        from raptor import SBertEmbeddingModel

        config = RetrievalAugmentationConfig(
            embedding_model=SBertEmbeddingModel(),  # local; clustering only
            summarization_model=_build_summarizer(self.llm),
        )
        ra = RetrievalAugmentation(config=config)
        with stage_tag("build"):
            ra.add_documents(text)
        self._ingest_tree(ra.tree)

    def _ingest_tree(self, tree) -> None:
        """Convert a RAPTOR ``Tree`` into a flat dict of ``TreeNode``."""
        level: dict[int, int] = {}
        for layer, layer_nodes in tree.layer_to_nodes.items():
            for n in layer_nodes:
                level[n.index] = layer

        raw_nodes = tree.all_nodes
        all_nodes = list(
            raw_nodes.values() if isinstance(raw_nodes, dict) else raw_nodes
        )
        # Re-embed node texts with our encoder (query/node encoder parity).
        embeds = self.embedder.embed([n.text for n in all_nodes])
        for n, emb in zip(all_nodes, embeds):
            nid = str(n.index)
            self.nodes[nid] = TreeNode(
                id=nid,
                text=n.text,
                embedding=emb,
                keywords=tokenize(n.text)[:16],
                level=level.get(n.index, 0),
                children=[str(c) for c in n.children],
            )
            self._order.append(nid)

    # ------------------------------------------------------------------
    # Retrieve  (collapsed tree, two-channel min-fusion)
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        k: int = 10,
        shortlist_n: int = 100,
        exclude: Optional[set[str]] = None,
        scheduler: Optional[MaterializationScheduler] = None,
    ) -> list[tuple[str, ChannelScore]]:
        """Two-channel ``min(s_sem, s_kw)`` retrieval over all tree nodes.

        ``shortlist_n`` / ``scheduler`` are accepted for interface
        stability but unused — see ``index/retriever.py`` and DESIGN §4.2
        (ADM does not act on the tree scenario).
        """
        exclude = exclude or set()
        ids = [nid for nid in self._order if nid not in exclude]
        if not ids:
            return []
        q_embed = self.embedder.embed_one(query)
        candidates = [
            Candidate(
                node_id=nid,
                embedding=self.nodes[nid].embedding,
                kw_tokens=tokenize(self.nodes[nid].text),
            )
            for nid in ids
        ]
        return two_channel_retrieve(q_embed, tokenize(query), candidates, k)

    # ------------------------------------------------------------------
    # Index interface
    # ------------------------------------------------------------------

    def get_text(self, node_id: str) -> str:
        return self.nodes[node_id].text

    def follow_links(
        self,
        node_ids: list[str],
        scheduler: Optional[MaterializationScheduler] = None,
    ) -> dict[str, list[str]]:
        """``READ_DEPTH`` on the tree = descend to children.

        No ADM here: with the answerability channel dropped, tree nodes
        carry no lazy field (DESIGN §4.2). ``scheduler`` is ignored.
        """
        return {nid: list(self.nodes[nid].children) for nid in node_ids}

    def __len__(self) -> int:
        return len(self.nodes)

    # ------------------------------------------------------------------
    # Persistence  (cache an expensive RAPTOR build)
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Pickle the flattened tree (nodes + order) to ``path``.

        Only the retrieval-side state is persisted: node texts, embeddings,
        keywords, levels and child links. The RAPTOR build (clustering +
        per-cluster summarization LLM calls) is the expensive part — caching
        ``self.nodes`` lets a re-run skip it entirely. The embedder/LLM are
        *not* pickled; they are re-injected by :meth:`load`.
        """
        import pickle

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump({"nodes": self.nodes, "order": self._order}, f)

    @classmethod
    def load(
        cls,
        path: str,
        embedder: Embedder,
        llm: LLMClient,
        *,
        raptor_root: Optional[str] = None,
    ) -> "TreeIndex":
        """Rehydrate a :class:`TreeIndex` from a :meth:`save` pickle.

        Node embeddings were produced by the original run's encoder; pass the
        same ``embedder`` so query vectors stay in the same space.
        """
        import pickle

        with open(path, "rb") as f:
            state = pickle.load(f)
        index = cls(embedder=embedder, llm=llm, raptor_root=raptor_root)
        index.nodes = state["nodes"]
        index._order = state["order"]
        return index

