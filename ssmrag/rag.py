from __future__ import annotations

import json
import math
import os
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

from .chunking import Chunker, ChunkSpan, FixedTokenChunker, chunker_from_config
from .souping import Souping, affine_distance_weights
from .state_backend import StateCapableBackend


IndexSpace = Literal["l2", "ip", "cosine"]
ReadThrough = Literal["full", "partial"]
IndexFactory = Callable[[str, int], Any]


@dataclass(frozen=True)
class ChunkRecord:
    label: int
    document_id: str
    title: str
    start: int
    end: int
    text: str


class RAG:
    _SCHEMA_VERSION = 1

    def __init__(
        self,
        backend: StateCapableBackend,
        *,
        chunker: Chunker | None = None,
        space: IndexSpace = "cosine",
        readthrough: ReadThrough = "partial",
        merge_method: str = "affine",
        ef_construction: int = 200,
        ef_search: int = 50,
        max_connections: int = 16,
        index_factory: IndexFactory | None = None,
    ):
        if space not in ("l2", "ip", "cosine"):
            raise ValueError("space must be 'l2', 'ip', or 'cosine'")
        if readthrough not in ("full", "partial"):
            raise ValueError("readthrough must be 'full' or 'partial'")
        if merge_method not in ("average", "sum", "max", "affine"):
            raise ValueError("Unsupported state merge method")
        if ef_construction <= 0 or ef_search <= 0 or max_connections <= 0:
            raise ValueError("HNSW parameters must be positive")

        self.backend = backend
        self.chunker = chunker or FixedTokenChunker()
        self.space = space
        self.readthrough = readthrough
        self.merge_method = merge_method
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.max_connections = max_connections
        self._index_factory = index_factory

        self.index: Any | None = None
        self.dim: int | None = None
        self.documents: dict[str, str] = {}
        self.chunks: list[ChunkRecord] = []
        self.souping = Souping(backend)

    @staticmethod
    def _new_hnsw_index(space: str, dim: int):
        try:
            import hnswlib
        except ImportError as error:
            raise RuntimeError("Building an index requires hnswlib") from error
        return hnswlib.Index(space=space, dim=dim)

    @staticmethod
    def _numpy_array(values: Any, *, dtype: Any = None):
        try:
            import numpy as np
        except ImportError as error:
            raise RuntimeError("HNSW operations require numpy") from error
        return np.asarray(values, dtype=dtype)

    def _make_index(self, dim: int):
        factory = self._index_factory or self._new_hnsw_index
        return factory(self.space, dim)

    def _synchronize(self) -> None:
        synchronize = getattr(self.backend, "synchronize", None)
        if synchronize is not None:
            synchronize()

    def ingest(self, documents: Mapping[str, str]) -> None:
        if not documents:
            raise ValueError("At least one document is required")
        if any(not isinstance(title, str) or not title for title in documents):
            raise ValueError("Document titles must be nonempty strings")
        if any(not isinstance(text, str) for text in documents.values()):
            raise TypeError("Document contents must be strings")

        source_documents = dict(documents)
        records: list[ChunkRecord] = []
        vectors: list[list[float]] = []
        dimension: int | None = None

        for document_id, (title, text) in enumerate(source_documents.items()):
            document_key = str(document_id)
            spans = self.chunker.split(text, self.backend)
            if not spans:
                continue
            encoded = self.backend.encode_chunks(
                text,
                spans,
                self.readthrough,
                include_states=False,
            )
            if len(encoded) != len(spans):
                raise ValueError("Backend returned the wrong number of chunk encodings")

            for span, result in zip(spans, encoded):
                vector = [float(value) for value in result.embedding]
                if not vector or any(not math.isfinite(value) for value in vector):
                    raise ValueError("Chunk embeddings must be nonempty and finite")
                if dimension is None:
                    dimension = len(vector)
                elif len(vector) != dimension:
                    raise ValueError("Backend returned inconsistent embedding dimensions")

                records.append(
                    ChunkRecord(
                        label=len(records),
                        document_id=document_key,
                        title=title,
                        start=span.start,
                        end=span.end,
                        text=span.text,
                    )
                )
                vectors.append(vector)

        if not records or dimension is None:
            raise ValueError("No chunks were generated")

        index = self._make_index(dimension)
        index.init_index(
            max_elements=len(records),
            ef_construction=self.ef_construction,
            M=self.max_connections,
        )
        index.set_ef(self.ef_search)
        index.add_items(
            self._numpy_array(vectors, dtype="float32"),
            ids=self._numpy_array(
                [record.label for record in records], dtype="int64"
            ),
        )

        self.index = index
        self.dim = dimension
        self.documents = {
            str(index): text
            for index, text in enumerate(source_documents.values())
        }
        self.chunks = records

    def query(
        self,
        question: str,
        *,
        k: int = 3,
        max_new_tokens: int = 100,
        merge_method: str | None = None,
    ) -> dict[str, Any]:
        if self.index is None or self.dim is None:
            raise RuntimeError("Ingest documents or load an index before querying")
        if not question.strip():
            raise ValueError("Question cannot be empty")
        if k <= 0:
            raise ValueError("k must be positive")
        method = merge_method or self.merge_method
        if method not in ("average", "sum", "max", "affine"):
            raise ValueError("Unsupported state merge method")

        self._synchronize()
        started = time.perf_counter()

        embedding_started = time.perf_counter()
        query_vector = [
            float(value) for value in self.backend.embed_after_eos(question)
        ]
        self._synchronize()
        embedding_seconds = time.perf_counter() - embedding_started
        if len(query_vector) != self.dim:
            raise ValueError(
                f"Query embedding dimension {len(query_vector)} does not match index "
                f"dimension {self.dim}"
            )
        if any(not math.isfinite(value) for value in query_vector):
            raise ValueError("Query embedding contains non-finite values")

        count = int(self.index.get_current_count())
        if count == 0:
            raise ValueError("The HNSW index is empty")
        retrieval_started = time.perf_counter()
        labels, distances = self.index.knn_query(
            self._numpy_array([query_vector], dtype="float32"),
            k=min(k, count),
        )
        retrieval_seconds = time.perf_counter() - retrieval_started

        selected: list[tuple[ChunkRecord, float]] = []
        for label, distance in zip(labels[0], distances[0]):
            index_label = int(label)
            if not 0 <= index_label < len(self.chunks):
                raise ValueError(f"HNSW returned unknown chunk label {index_label}")
            selected.append((self.chunks[index_label], float(distance)))
        if not selected:
            raise ValueError("HNSW returned no results")

        state_started = time.perf_counter()
        states_by_label: dict[int, Mapping[str, Any]] = {}
        selected_by_document: dict[str, list[ChunkRecord]] = {}
        for record, _ in selected:
            selected_by_document.setdefault(record.document_id, []).append(record)

        for document_id, records in selected_by_document.items():
            document = self.documents[document_id]
            spans = [
                ChunkSpan(record.start, record.end, document[record.start:record.end])
                for record in records
            ]
            encoded = self.backend.encode_chunks(
                document,
                spans,
                self.readthrough,
                include_states=True,
            )
            if len(encoded) != len(records):
                raise ValueError("Backend returned the wrong number of retrieved states")
            for record, result in zip(records, encoded):
                if result.state is None:
                    raise ValueError("Backend did not return a requested chunk state")
                states_by_label[record.label] = result.state
        self._synchronize()
        state_encoding_seconds = time.perf_counter() - state_started

        selected_states = [states_by_label[record.label] for record, _ in selected]
        selected_distances = [distance for _, distance in selected]
        selected_weights = (
            affine_distance_weights(selected_distances)
            if method == "affine"
            else None
        )
        merge_started = time.perf_counter()
        merged_state = self.souping.merge(
            selected_states,
            method,
            distances=selected_distances if method == "affine" else None,
        )
        self._synchronize()
        merge_seconds = time.perf_counter() - merge_started

        generation_started = time.perf_counter()
        answer = self.backend.generate_from_state(
            merged_state, question, max_new_tokens
        )
        self._synchronize()
        generation_seconds = time.perf_counter() - generation_started
        total_seconds = time.perf_counter() - started

        retrieved = []
        for index, (record, distance) in enumerate(selected):
            item = {
                "id": record.label,
                "title": record.title,
                "text": record.text,
                "distance": distance,
            }
            if selected_weights is not None:
                item["affine_weight"] = selected_weights[index]
            retrieved.append(item)

        timings = {
            "query_embedding_seconds": embedding_seconds,
            "retrieval_seconds": retrieval_seconds,
            "state_encoding_seconds": state_encoding_seconds,
            "state_merging_seconds": merge_seconds,
            "generation_seconds": generation_seconds,
            "total_seconds": total_seconds,
            "estimated_total_with_persisted_states_seconds": max(
                0.0, total_seconds - state_encoding_seconds
            ),
        }
        return {"answer": answer.strip(), "retrieved": retrieved, "timings": timings}

    def save(self, directory: str | Path) -> Path:
        if self.index is None or self.dim is None:
            raise RuntimeError("Cannot save before indexing documents")
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)

        generation = uuid.uuid4().hex
        index_name = f"index-{generation}.hnsw"
        metadata_name = f"metadata-{generation}.json"
        index_path = destination / index_name
        metadata_path = destination / metadata_name
        index_temporary = destination / f".{index_name}.tmp"
        metadata_temporary = destination / f".{metadata_name}.tmp"
        manifest_temporary = destination / ".manifest.json.tmp"

        try:
            self.index.save_index(str(index_temporary))
            os.replace(index_temporary, index_path)

            metadata = {
                "schema_version": self._SCHEMA_VERSION,
                "backend_fingerprint": self.backend.fingerprint,
                "space": self.space,
                "dim": self.dim,
                "readthrough": self.readthrough,
                "merge_method": self.merge_method,
                "ef_construction": self.ef_construction,
                "ef_search": self.ef_search,
                "max_connections": self.max_connections,
                "chunker": self.chunker.config(),
                "documents": self.documents,
                "chunks": [asdict(record) for record in self.chunks],
                "states_persisted": False,
            }
            metadata_temporary.write_text(
                json.dumps(metadata, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(metadata_temporary, metadata_path)

            manifest_temporary.write_text(
                json.dumps(
                    {
                        "schema_version": self._SCHEMA_VERSION,
                        "generation": generation,
                        "index": index_name,
                        "metadata": metadata_name,
                    }
                ),
                encoding="utf-8",
            )
            os.replace(manifest_temporary, destination / "manifest.json")
        finally:
            index_temporary.unlink(missing_ok=True)
            metadata_temporary.unlink(missing_ok=True)
            manifest_temporary.unlink(missing_ok=True)

        return destination

    @classmethod
    def load(
        cls,
        directory: str | Path,
        backend: StateCapableBackend,
        *,
        chunker: Chunker | None = None,
        index_factory: IndexFactory | None = None,
    ) -> RAG:
        source = Path(directory)
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema_version") != cls._SCHEMA_VERSION:
            raise ValueError("Unsupported persisted index schema")

        metadata = json.loads(
            (source / manifest["metadata"]).read_text(encoding="utf-8")
        )
        if metadata.get("schema_version") != cls._SCHEMA_VERSION:
            raise ValueError("Unsupported persisted metadata schema")
        if metadata.get("backend_fingerprint") != backend.fingerprint:
            raise ValueError("Backend does not match the persisted index")
        if metadata.get("states_persisted") is not False:
            raise ValueError("Unexpected persisted state configuration")

        instance = cls(
            backend,
            chunker=chunker or chunker_from_config(metadata["chunker"]),
            space=metadata["space"],
            readthrough=metadata["readthrough"],
            merge_method=metadata["merge_method"],
            ef_construction=metadata["ef_construction"],
            ef_search=metadata["ef_search"],
            max_connections=metadata["max_connections"],
            index_factory=index_factory,
        )
        instance.dim = int(metadata["dim"])
        instance.documents = {
            str(key): str(value) for key, value in metadata["documents"].items()
        }
        instance.chunks = [
            ChunkRecord(**record) for record in metadata["chunks"]
        ]
        if [record.label for record in instance.chunks] != list(
            range(len(instance.chunks))
        ):
            raise ValueError("Persisted chunk labels are not contiguous")
        if any(record.document_id not in instance.documents for record in instance.chunks):
            raise ValueError("Persisted chunk references a missing document")

        index = instance._make_index(instance.dim)
        index.load_index(str(source / manifest["index"]))
        index.set_ef(instance.ef_search)
        if int(index.get_current_count()) != len(instance.chunks):
            raise ValueError("Persisted HNSW index and chunk metadata disagree")
        instance.index = index
        return instance


def load_2wiki_corpus(dataset: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    documents: dict[str, str] = {}
    for example in dataset:
        titles = example["context"]["title"]
        sentences = example["context"]["sentences"]
        for title, sentence_list in zip(titles, sentences):
            if title not in documents:
                documents[title] = " ".join(sentence_list)
    return documents


def evaluate(
    rag: RAG,
    eval_dataset: Sequence[Mapping[str, Any]],
    k: int = 3,
    max_new_tokens: int = 100,
) -> list[dict[str, Any]]:
    results = []
    for example in eval_dataset:
        output = rag.query(
            example["question"],
            k=k,
            max_new_tokens=max_new_tokens,
        )
        results.append(
            {
                "id": example.get("id"),
                "question": example["question"],
                "expected": example.get("answer"),
                "predicted": output["answer"],
                "retrieved": output["retrieved"],
                "timings": output["timings"],
                "supporting_facts": example.get("supporting_facts"),
            }
        )
    return results
