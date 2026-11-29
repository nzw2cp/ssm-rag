from __future__ import annotations

import json
import math
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from ssmrag.chunking import (
    ChunkSpan,
    CosineSimilarityChunker,
    FixedTokenChunker,
    PerplexityChunker,
)
from ssmrag.rag import RAG
from ssmrag.souping import Souping, affine_distance_weights
from ssmrag.state_backend import FalconMambaBackend


class FakeBackend:
    fingerprint = "fake-backend-v1"

    def __init__(self):
        self.state_encodes = 0
        self.state_contexts = []

    @staticmethod
    def tokenize_with_offsets(text):
        matches = list(re.finditer(r"\S+", text))
        return (
            [index for index, _ in enumerate(matches)],
            [match.span() for match in matches],
        )

    def tokenize(self, text):
        return [match.group() for match in re.finditer(r"\S+", text)]

    def embed_after_eos(self, text):
        normalized = text.strip()
        vectors = {
            "One.": [1.0, 0.0],
            "Two.": [0.9, 0.1],
            "Three.": [0.0, 1.0],
        }
        return vectors.get(normalized, [float(len(self.tokenize(text))), 1.0])

    @staticmethod
    def sentence_perplexities(text, spans):
        return [5.0 if span.text.strip().startswith("Two") else 1.0 for span in spans]

    def encode_chunks(self, document, chunks, readthrough, *, include_states):
        results = []
        for chunk in chunks:
            context = document[:chunk.end] if readthrough == "full" else chunk.text
            value = float(len(self.tokenize(context)))
            state = {"value": value} if include_states else None
            if include_states:
                self.state_encodes += 1
                self.state_contexts.append(context)
            results.append(
                types.SimpleNamespace(
                    embedding=[value, float(chunk.end)],
                    state=state,
                )
            )
        return results

    @staticmethod
    def merge_states(states, method, weights=None):
        values = [state["value"] for state in states]
        if method == "max":
            value = max(values)
        elif method == "sum":
            value = sum(values)
        elif method == "affine":
            value = sum(weight * item for weight, item in zip(weights, values))
        else:
            value = sum(values) / len(values)
        return {"value": value}

    @staticmethod
    def generate_from_state(state, question, max_new_tokens):
        return f"{question}:{state['value']:.2f}"

    @staticmethod
    def synchronize():
        return None


class FakeIndex:
    def __init__(self, space, dim):
        self.space = space
        self.dim = dim
        self.vectors = {}

    def init_index(self, **kwargs):
        self.options = kwargs

    def set_ef(self, value):
        self.ef = value

    def add_items(self, vectors, ids):
        self.vectors = {
            int(label): [float(value) for value in vector]
            for label, vector in zip(ids, vectors)
        }

    def get_current_count(self):
        return len(self.vectors)

    def knn_query(self, query, k):
        vector = query[0]
        ranked = sorted(
            (
                (
                    label,
                    sum((a - b) ** 2 for a, b in zip(vector, candidate)),
                )
                for label, candidate in self.vectors.items()
            ),
            key=lambda item: item[1],
        )[:k]
        return [[item[0] for item in ranked]], [[item[1] for item in ranked]]

    def save_index(self, path):
        Path(path).write_text(
            json.dumps(
                {
                    "space": self.space,
                    "dim": self.dim,
                    "vectors": self.vectors,
                }
            ),
            encoding="utf-8",
        )

    def load_index(self, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.space = payload["space"]
        self.dim = payload["dim"]
        self.vectors = {
            int(label): vector for label, vector in payload["vectors"].items()
        }


def fake_numpy_module():
    return types.SimpleNamespace(
        asarray=lambda values, dtype=None: values,
        float32="float32",
        int64="int64",
    )


class ChunkingTests(unittest.TestCase):
    def setUp(self):
        self.backend = FakeBackend()

    def test_fixed_token_chunker_preserves_overlap_and_offsets(self):
        chunks = FixedTokenChunker(max_tokens=2, overlap=0.5).split(
            "a b c d", self.backend
        )
        self.assertEqual([chunk.text for chunk in chunks], ["a b", "b c", "c d"])
        self.assertEqual([(chunk.start, chunk.end) for chunk in chunks], [(0, 3), (2, 5), (4, 7)])

    def test_cosine_chunker_splits_on_low_adjacent_similarity(self):
        chunks = CosineSimilarityChunker(threshold=0.8).split(
            "One. Two. Three.", self.backend
        )
        self.assertEqual([chunk.text.strip() for chunk in chunks], ["One. Two.", "Three."])

    def test_perplexity_chunker_splits_after_high_perplexity_sentence(self):
        chunks = PerplexityChunker(threshold=4.0).split(
            "One. Two. Three.", self.backend
        )
        self.assertEqual([chunk.text.strip() for chunk in chunks], ["One. Two.", "Three."])

    def test_adaptive_chunkers_respect_maximum_tokens_for_long_sentences(self):
        text = "a b c d e"
        cosine_chunks = CosineSimilarityChunker(
            threshold=0.5, max_tokens=2
        ).split(text, self.backend)
        perplexity_chunks = PerplexityChunker(
            threshold=10.0, max_tokens=2
        ).split(text, self.backend)
        for chunks in (cosine_chunks, perplexity_chunks):
            self.assertTrue(
                all(len(self.backend.tokenize(chunk.text)) <= 2 for chunk in chunks)
            )


class TokenSpanMappingTests(unittest.TestCase):
    def test_partial_span_includes_whole_tokens_crossing_its_boundaries(self):
        ids = [10, 11, 12]
        offsets = [(0, 2), (1, 3), (3, 4)]

        selected = FalconMambaBackend._tokens_for_span(
            ids, offsets, ChunkSpan(0, 2, "ab")
        )

        self.assertEqual(selected, [10, 11])

    def test_full_readthrough_prefix_includes_token_crossing_chunk_end(self):
        offsets = [(0, 2), (1, 3), (3, 4)]

        prefix_length = FalconMambaBackend._token_prefix_length(offsets, 2)

        self.assertEqual(prefix_length, 2)


class SoupingTests(unittest.TestCase):
    def test_affine_distance_weights_favor_nearer_results(self):
        weights = affine_distance_weights([1.0, 3.0, 5.0])
        self.assertEqual(weights, [2 / 3, 1 / 3, 0.0])
        self.assertAlmostEqual(sum(weights), 1.0)

    def test_affine_distance_weights_are_uniform_for_ties(self):
        self.assertEqual(affine_distance_weights([2.0, 2.0]), [0.5, 0.5])

    def test_affine_soup_passes_weights_to_backend(self):
        backend = FakeBackend()
        result = Souping(backend).merge(
            [{"value": 2.0}, {"value": 10.0}],
            "affine",
            distances=[1.0, 3.0],
        )
        self.assertEqual(result["value"], 2.0)


class RagTests(unittest.TestCase):
    def test_index_persistence_reencodes_states_and_reports_separate_timing(self):
        backend = FakeBackend()
        with patch.dict(sys.modules, {"numpy": fake_numpy_module()}):
            rag = RAG(
                backend,
                chunker=FixedTokenChunker(max_tokens=2, overlap=0),
                index_factory=FakeIndex,
            )
            rag.ingest({"doc": "One. Two. Three."})
            self.assertEqual(backend.state_encodes, 0)

            with tempfile.TemporaryDirectory() as directory:
                rag.save(directory)
                loaded = RAG.load(
                    directory,
                    backend,
                    index_factory=FakeIndex,
                )
                self.assertEqual(loaded.chunker.config()["max_tokens"], 2)
                result = loaded.query("Two", k=2, max_new_tokens=5)

            self.assertEqual(backend.state_encodes, 2)
            self.assertGreaterEqual(result["timings"]["state_encoding_seconds"], 0)
            self.assertGreaterEqual(
                result["timings"]["estimated_total_with_persisted_states_seconds"],
                0,
            )
            self.assertEqual(len(result["retrieved"]), 2)
            self.assertAlmostEqual(
                sum(item["affine_weight"] for item in result["retrieved"]),
                1.0,
            )

    def test_full_readthrough_reencodes_prefix_but_partial_does_not(self):
        for mode, expected in (
            ("full", {"a b", "a b c d"}),
            ("partial", {"a b", "c d"}),
        ):
            backend = FakeBackend()
            with patch.dict(sys.modules, {"numpy": fake_numpy_module()}):
                rag = RAG(
                    backend,
                    chunker=FixedTokenChunker(max_tokens=2, overlap=0),
                    readthrough=mode,
                    index_factory=FakeIndex,
                )
                rag.ingest({"doc": "a b c d"})
                rag.query("q", k=2, max_new_tokens=2)
            self.assertEqual(set(backend.state_contexts), expected)


if __name__ == "__main__":
    unittest.main()
