"""Vendored, patched copy of A-MEM's ``memory_layer.py``.

Provenance
----------
Upstream: ``references/A-mem/memory_layer.py`` (the A-MEM agentic-memory
reference implementation). This file is a faithful copy of the *runtime*
classes used by the LoCoMo comparison — ``MemoryNote``,
``SimpleEmbeddingRetriever``, ``LLMController``, ``AgenticMemorySystem`` —
with the minimal edits needed to (a) import and run on this project's
Python 3.14 environment and (b) route LLM calls through CostRAG's
instrumented client. The A-MEM *algorithm* (metadata extraction, memory
evolution, embedding retrieval) is unchanged.

Patches applied vs. upstream (for reviewer transparency / reproducibility)
--------------------------------------------------------------------------
1. Deleted ``from ast import Str`` — ``ast.Str`` was removed in Python 3.12
   (the venv is 3.14); the name was never used upstream.
2. Dropped the ``Ollama``/``SGLang``/``LiteLLM`` controllers and
   ``HybridRetriever`` — none are used with the OpenAI backend. This also
   removes the top-level ``from litellm import completion`` (litellm is not
   a project dependency) and the ``nltk`` / ``transformers`` / ``torch`` /
   ``requests`` imports those classes pulled in.
3. Added the missing ``import re`` (upstream uses ``re.sub`` in
   ``analyze_content`` but never imports it).
4. Fixed an unbound-name bug in ``analyze_content``: the inner JSON-parse
   ``except:`` referenced ``e`` which was only bound by the *outer*
   handler. Changed to ``except Exception as e:`` so the real parse error
   is reported instead of masked by a ``NameError``.
5. Added an optional ``controller`` parameter to ``LLMController`` and
   ``AgenticMemorySystem``: when supplied it is used directly and all
   backend branching is skipped — the clean injection point for routing
   A-MEM's LLM calls through CostRAG's instrumented ``LLMClient``.
6. Removed the unused ``save``/``load``/``load_from_local_memory`` cache
   methods and ``run_tests`` (and the ``pickle``/``Path`` imports).
7. Stripped upstream's noisy ``print(...)`` debug lines; kept error prints.
8. ``process_memory`` reads the parsed evolution JSON via ``.get(...)`` with
   defaults and rejects a non-dict payload, instead of upstream's bare
   ``response_json["should_evolve"]`` etc. A well-formed response is
   unaffected; a malformed / partial one degrades to "no evolution"
   rather than raising ``KeyError``/``TypeError`` mid-run.
9. ``add_note`` and ``consolidate_memories`` now build the retriever
   document via one shared ``_note_document`` helper. Upstream used two
   different string formats, so a run crossing ``evo_threshold`` silently
   changed its retrieval corpus format mid-run.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class BaseLLMController(ABC):
    @abstractmethod
    def get_completion(self, prompt: str, response_format: dict, temperature: float = 0.7) -> str:
        """Get completion from LLM."""


class OpenAIController(BaseLLMController):
    """Upstream's direct-OpenAI controller. Kept for reference; the
    comparison harness injects an instrumented controller instead."""

    def __init__(self, model: str = "gpt-4", api_key: Optional[str] = None):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "OpenAI package not found. Install it with: pip install openai"
            ) from exc
        self.model = model
        if api_key is None:
            api_key = os.getenv("OPENAI_API_KEY")
        if api_key is None:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY environment variable."
            )
        self.client = OpenAI(api_key=api_key)

    def get_completion(self, prompt: str, response_format: dict, temperature: float = 0.7) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You must respond with a JSON object."},
                {"role": "user", "content": prompt},
            ],
            response_format=response_format,
            temperature=temperature,
            max_tokens=1000,
        )
        return response.choices[0].message.content


class LLMController:
    """LLM-based controller for memory metadata generation.

    Patched: an explicit ``controller`` (a ``BaseLLMController``) may be
    injected, in which case it is used directly and the backend branching
    is skipped.
    """

    def __init__(
        self,
        backend: str = "openai",
        model: str = "gpt-4",
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        sglang_host: str = "http://localhost",
        sglang_port: int = 30000,
        controller: Optional[BaseLLMController] = None,
    ):
        if controller is not None:
            self.llm = controller
        elif backend == "openai":
            self.llm = OpenAIController(model, api_key)
        else:
            raise ValueError(
                "This vendored copy supports only the 'openai' backend or an "
                "explicitly injected controller."
            )


class MemoryNote:
    """Basic memory unit with metadata."""

    def __init__(
        self,
        content: str,
        id: Optional[str] = None,
        keywords: Optional[List[str]] = None,
        links: Optional[Dict] = None,
        importance_score: Optional[float] = None,
        retrieval_count: Optional[int] = None,
        timestamp: Optional[str] = None,
        last_accessed: Optional[str] = None,
        context: Optional[str] = None,
        evolution_history: Optional[List] = None,
        category: Optional[str] = None,
        tags: Optional[List[str]] = None,
        llm_controller: Optional[LLMController] = None,
    ):
        self.content = content

        # Generate metadata using LLM if not provided and controller available.
        if llm_controller and any(
            param is None for param in [keywords, context, category, tags]
        ):
            analysis = self.analyze_content(content, llm_controller)
            keywords = keywords or analysis["keywords"]
            context = context or analysis["context"]
            tags = tags or analysis["tags"]

        self.id = id or str(uuid.uuid4())
        self.keywords = keywords or []
        self.links = links or []
        self.importance_score = importance_score or 1.0
        self.retrieval_count = retrieval_count or 0
        current_time = datetime.now().strftime("%Y%m%d%H%M")
        self.timestamp = timestamp or current_time
        self.last_accessed = last_accessed or current_time

        self.context = context or "General"
        if isinstance(self.context, list):
            self.context = " ".join(self.context)

        self.evolution_history = evolution_history or []
        self.category = category or "Uncategorized"
        self.tags = tags or []

    @staticmethod
    def analyze_content(content: str, llm_controller: LLMController) -> Dict:
        """Analyze content to extract keywords, context, and tags."""
        prompt = (
            """Generate a structured analysis of the following content by:
            1. Identifying the most salient keywords (focus on nouns, verbs, and key concepts)
            2. Extracting core themes and contextual elements
            3. Creating relevant categorical tags

            Format the response as a JSON object:
            {
                "keywords": [
                    // several specific, distinct keywords that capture key concepts and terminology
                    // Order from most to least important
                    // Don't include keywords that are the name of the speaker or time
                    // At least three keywords, but don't be too redundant.
                ],
                "context":
                    // one sentence summarizing:
                    // - Main topic/domain
                    // - Key arguments/points
                    // - Intended audience/purpose
                ,
                "tags": [
                    // several broad categories/themes for classification
                    // Include domain, format, and type tags
                    // At least three tags, but don't be too redundant.
                ]
            }

            Content for analysis:
            """
            + content
        )
        response = ""
        try:
            response = llm_controller.llm.get_completion(
                prompt,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "response",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "keywords": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "context": {"type": "string"},
                                "tags": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                            "required": ["keywords", "context", "tags"],
                            "additionalProperties": False,
                        },
                        "strict": True,
                    },
                },
            )
            try:
                response = re.sub(
                    r"^```json\s*|\s*```$", "", response, flags=re.MULTILINE
                ).strip()
                analysis = json.loads(response)
            except Exception as e:
                print(f"JSON parsing error in analyze_content: {e}")
                print(f"Raw response: {response}")
                analysis = {"keywords": [], "context": "General", "tags": []}
            return analysis
        except Exception as e:
            print(f"Error analyzing content: {e}")
            print(f"Raw response: {response}")
            return {
                "keywords": [],
                "context": "General",
                "category": "Uncategorized",
                "tags": [],
            }


class SimpleEmbeddingRetriever:
    """Simple retrieval system using only text embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.corpus: List[str] = []
        self.embeddings = None
        self.document_ids: Dict[str, int] = {}

    def add_documents(self, documents: List[str]):
        """Add documents to the retriever."""
        if not self.corpus:
            self.corpus = documents
            self.embeddings = self.model.encode(documents)
            self.document_ids = {doc: idx for idx, doc in enumerate(documents)}
        else:
            start_idx = len(self.corpus)
            self.corpus.extend(documents)
            new_embeddings = self.model.encode(documents)
            if self.embeddings is None:
                self.embeddings = new_embeddings
            else:
                self.embeddings = np.vstack([self.embeddings, new_embeddings])
            for idx, doc in enumerate(documents):
                self.document_ids[doc] = start_idx + idx

    def search(self, query: str, k: int = 5) -> Any:
        """Return the indices of the top-k most cosine-similar documents."""
        if not self.corpus:
            return []
        query_embedding = self.model.encode([query])[0]
        similarities = cosine_similarity([query_embedding], self.embeddings)[0]
        top_k_indices = np.argsort(similarities)[-k:][::-1]
        return top_k_indices


class AgenticMemorySystem:
    """Memory management system with embedding-based retrieval."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        llm_backend: str = "openai",
        llm_model: str = "gpt-4o-mini",
        evo_threshold: int = 100,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        sglang_host: str = "http://localhost",
        sglang_port: int = 30000,
        controller: Optional[BaseLLMController] = None,
    ):
        self.memories: Dict[str, MemoryNote] = {}
        self.retriever = SimpleEmbeddingRetriever(model_name)
        self.llm_controller = LLMController(
            llm_backend,
            llm_model,
            api_key,
            api_base,
            sglang_host,
            sglang_port,
            controller=controller,
        )
        self.evolution_system_prompt = '''
                                You are an AI memory evolution agent responsible for managing and evolving a knowledge base.
                                Analyze the the new memory note according to keywords and context, also with their several nearest neighbors memory.
                                Make decisions about its evolution.

                                The new memory context:
                                {context}
                                content: {content}
                                keywords: {keywords}

                                The nearest neighbors memories:
                                {nearest_neighbors_memories}

                                Based on this information, determine:
                                1. Should this memory be evolved? Consider its relationships with other memories.
                                2. What specific actions should be taken (strengthen, update_neighbor)?
                                   2.1 If choose to strengthen the connection, which memory should it be connected to? Can you give the updated tags of this memory?
                                   2.2 If choose to update_neighbor, you can update the context and tags of these memories based on the understanding of these memories. If the context and the tags are not updated, the new context and tags should be the same as the original ones. Generate the new context and tags in the sequential order of the input neighbors.
                                Tags should be determined by the content of these characteristic of these memories, which can be used to retrieve them later and categorize them.
                                Note that the length of new_tags_neighborhood must equal the number of input neighbors, and the length of new_context_neighborhood must equal the number of input neighbors.
                                The number of neighbors is {neighbor_number}.
                                Return your decision in JSON format with the following structure:
                                {{
                                    "should_evolve": True or False,
                                    "actions": ["strengthen", "update_neighbor"],
                                    "suggested_connections": ["neighbor_memory_ids"],
                                    "tags_to_update": ["tag_1",..."tag_n"],
                                    "new_context_neighborhood": ["new context",...,"new context"],
                                    "new_tags_neighborhood": [["tag_1",...,"tag_n"],...["tag_1",...,"tag_n"]],
                                }}
                                '''
        self.evo_cnt = 0
        self.evo_threshold = evo_threshold

    @staticmethod
    def _note_document(note: "MemoryNote") -> str:
        """Retriever document string for one note.

        Patch #9: ``add_note`` and ``consolidate_memories`` upstream built
        the retriever document with two *different* string formats, so a
        run that crosses ``evo_threshold`` silently changed its retrieval
        corpus mid-run. Both paths now use this single builder.
        """
        return (
            "content:"
            + note.content
            + " context:"
            + note.context
            + " keywords: "
            + ", ".join(note.keywords)
            + " tags: "
            + ", ".join(note.tags)
        )

    def add_note(self, content: str, time: str = None, **kwargs) -> str:
        """Add a new memory note."""
        note = MemoryNote(
            content=content, llm_controller=self.llm_controller, timestamp=time, **kwargs
        )
        evo_label, note = self.process_memory(note)
        self.memories[note.id] = note
        self.retriever.add_documents([self._note_document(note)])
        if evo_label is True:
            self.evo_cnt += 1
            if self.evo_cnt % self.evo_threshold == 0:
                self.consolidate_memories()
        return note.id

    def consolidate_memories(self):
        """Re-initialize the retriever with all memory documents."""
        try:
            model_name = self.retriever.model.get_config_dict()["model_name"]
        except (AttributeError, KeyError):
            model_name = "all-MiniLM-L6-v2"
        self.retriever = SimpleEmbeddingRetriever(model_name)
        for memory in self.memories.values():
            self.retriever.add_documents([self._note_document(memory)])

    def process_memory(self, note: MemoryNote):
        """Process a memory note and return ``(should_evolve, note)``."""
        neighbor_memory, indices = self.find_related_memories(note.content, k=5)
        prompt_memory = self.evolution_system_prompt.format(
            context=note.context,
            content=note.content,
            keywords=note.keywords,
            nearest_neighbors_memories=neighbor_memory,
            neighbor_number=len(indices),
        )
        response = self.llm_controller.llm.get_completion(
            prompt_memory,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "should_evolve": {"type": "boolean"},
                            "actions": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "suggested_connections": {
                                "type": "array",
                                "items": {"type": "integer"},
                            },
                            "new_context_neighborhood": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "tags_to_update": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "new_tags_neighborhood": {
                                "type": "array",
                                "items": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                        },
                        "required": [
                            "should_evolve",
                            "actions",
                            "suggested_connections",
                            "tags_to_update",
                            "new_context_neighborhood",
                            "new_tags_neighborhood",
                        ],
                        "additionalProperties": False,
                    },
                    "strict": True,
                },
            },
        )
        try:
            response_cleaned = response.strip()
            if not response_cleaned.startswith("{"):
                start_idx = response_cleaned.find("{")
                if start_idx != -1:
                    response_cleaned = response_cleaned[start_idx:]
            if not response_cleaned.endswith("}"):
                end_idx = response_cleaned.rfind("}")
                if end_idx != -1:
                    response_cleaned = response_cleaned[: end_idx + 1]
            response_json = json.loads(response_cleaned)
        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {e}")
            return False, note
        if not isinstance(response_json, dict):
            return False, note
        should_evolve = response_json.get("should_evolve", False)
        if should_evolve:
            actions = response_json.get("actions", [])
            for action in actions:
                if action == "strengthen":
                    suggest_connections = response_json.get("suggested_connections", [])
                    new_tags = response_json.get("tags_to_update", [])
                    note.links.extend(suggest_connections)
                    note.tags = new_tags
                elif action == "update_neighbor":
                    new_context_neighborhood = response_json.get(
                        "new_context_neighborhood", []
                    )
                    new_tags_neighborhood = response_json.get(
                        "new_tags_neighborhood", []
                    )
                    noteslist = list(self.memories.values())
                    notes_id = list(self.memories.keys())
                    for i in range(min(len(indices), len(new_tags_neighborhood))):
                        tag = new_tags_neighborhood[i]
                        if i < len(new_context_neighborhood):
                            context = new_context_neighborhood[i]
                        else:
                            context = noteslist[indices[i]].context
                        memorytmp_idx = indices[i]
                        notetmp = noteslist[memorytmp_idx]
                        notetmp.tags = tag
                        notetmp.context = context
                        self.memories[notes_id[memorytmp_idx]] = notetmp
        return should_evolve, note

    def find_related_memories(self, query: str, k: int = 5):
        """Find related memories — returns ``(memory_str, indices)``."""
        if not self.memories:
            return "", []
        indices = self.retriever.search(query, k)
        all_memories = list(self.memories.values())
        memory_str = ""
        for i in indices:
            memory_str += (
                "memory index:"
                + str(i)
                + "\t talk start time:"
                + all_memories[i].timestamp
                + "\t memory content: "
                + all_memories[i].content
                + "\t memory context: "
                + all_memories[i].context
                + "\t memory keywords: "
                + str(all_memories[i].keywords)
                + "\t memory tags: "
                + str(all_memories[i].tags)
                + "\n"
            )
        return memory_str, indices
