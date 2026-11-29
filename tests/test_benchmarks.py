from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from benchmarks.datasets import EvaluationDataset, EvaluationExample, hotpot_qa, two_wiki
from benchmarks.metrics import MetricScorer, score_records, score_retrieval, summarize
from benchmarks.runner import read_jsonl, run_suite, score_jsonl


class FakeBleu:
    @staticmethod
    def sentence_score(prediction, references):
        return SimpleNamespace(score=42.0)


class FakeRouge:
    @staticmethod
    def score(reference, prediction):
        score = 0.75 if reference else 0.0
        value = SimpleNamespace(precision=score, recall=score, fmeasure=score)
        return {"rouge1": value, "rouge2": value, "rougeL": value}


class FakeBertScore:
    @staticmethod
    def score(predictions, references):
        f1 = [0.8 if reference == "matched reference" else 0.5 for reference in references]
        precision = [value - 0.1 for value in f1]
        recall = [value + 0.1 for value in f1]
        return precision, recall, f1


class FakeBackend:
    fingerprint = "benchmark-fake-backend"

    @staticmethod
    def synchronize():
        return None


class FakeSystem:
    def __init__(self):
        self.backend = FakeBackend()
        self.chunker = SimpleNamespace(config=lambda: {"type": "fake"})
        self.readthrough = "partial"
        self.merge_method = "affine"
        self.space = "cosine"
        self.dim = 4
        self.ingested = None
        self.calls = []

    def ingest(self, documents):
        self.ingested = dict(documents)

    def query(self, question, *, k, max_new_tokens):
        self.calls.append(question)
        return {
            "answer": "matched reference",
            "retrieved": [{"title": "doc-a", "distance": 0.1}],
            "timings": {
                "state_encoding_seconds": 0.02,
                "generation_seconds": 0.03,
            },
        }


class FakeMemoryProbe:
    @staticmethod
    def start(system):
        return "memory-snapshot"

    @staticmethod
    def stop(snapshot):
        return {
            "gpu_baseline_allocated_bytes": 100,
            "gpu_peak_allocated_bytes": 150,
            "gpu_peak_allocated_delta_bytes": 50,
            "gpu_baseline_reserved_bytes": 200,
            "gpu_peak_reserved_bytes": 250,
            "gpu_peak_reserved_delta_bytes": 50,
        }


class DatasetAdapterTests(unittest.TestCase):
    def test_two_wiki_adapter_merges_corpus_and_supporting_titles(self):
        dataset = two_wiki(
            [
                {
                    "id": "q1",
                    "question": "Question?",
                    "answer": "Answer",
                    "context": {
                        "title": ["doc-a"],
                        "sentences": [["First sentence."]],
                    },
                    "supporting_facts": {
                        "title": ["doc-a"],
                        "sent_id": [0],
                    },
                },
                {
                    "id": "q2",
                    "question": "Another?",
                    "answer": "Other",
                    "context": {
                        "title": ["doc-a"],
                        "sentences": [["First sentence.", "Second sentence."]],
                    },
                    "supporting_facts": {
                        "title": ["doc-a"],
                        "sent_id": [1],
                    },
                },
            ]
        )
        self.assertEqual(dataset.corpus["doc-a"], "First sentence. Second sentence.")
        self.assertEqual(dataset.examples[1].relevant_sources, ("doc-a",))

    def test_hotpot_adapter_handles_pair_shaped_supporting_facts(self):
        dataset = hotpot_qa(
            [
                {
                    "_id": "h1",
                    "question": "Question?",
                    "answer": "Answer",
                    "context": [["doc-a", ["Fact."]]],
                    "supporting_facts": [["doc-a", 0]],
                }
            ]
        )
        self.assertEqual(dataset.examples[0].relevant_sources, ("doc-a",))
        self.assertEqual(dataset.corpus["doc-a"], "Fact.")

    def test_adapter_can_build_full_corpus_for_a_smaller_eval_subset(self):
        full_records = [
            {
                "id": "q1",
                "question": "First?",
                "answer": "A",
                "context": {"title": ["doc-a"], "sentences": [["Fact A."]]},
                "supporting_facts": {"title": ["doc-a"]},
            },
            {
                "id": "q2",
                "question": "Second?",
                "answer": "B",
                "context": {"title": ["doc-b"], "sentences": [["Fact B."]]},
                "supporting_facts": {"title": ["doc-b"]},
            },
        ]
        dataset = two_wiki(
            full_records,
            evaluation_records=full_records[:1],
        )
        self.assertEqual(set(dataset.corpus), {"doc-a", "doc-b"})
        self.assertEqual([example.id for example in dataset.examples], ["q1"])


class MetricTests(unittest.TestCase):
    def test_answer_metrics_support_multiple_references_and_optional_scorers(self):
        scorer = MetricScorer(
            (
                "exact_match",
                "token_f1",
                "bleu",
                "rouge1",
                "bertscore_precision",
                "bertscore_recall",
                "bertscore_f1",
            ),
            bertscore_scorer=FakeBertScore(),
            bleu_scorer=FakeBleu(),
            rouge_scorer=FakeRouge(),
        )
        scores = scorer.score_batch(
            ["The answer."],
            [["a distractor", "matched reference"]],
        )[0]
        self.assertEqual(scores["exact_match"], 0.0)
        self.assertEqual(scores["bleu"], 42.0)
        self.assertEqual(scores["rouge1"], 0.75)
        self.assertEqual(scores["bertscore_f1"], 0.8)
        self.assertAlmostEqual(scores["bertscore_precision"], 0.7)
        self.assertAlmostEqual(scores["bertscore_recall"], 0.9)

    def test_em_and_token_f1_normalize_case_articles_and_punctuation(self):
        scorer = MetricScorer(("exact_match", "token_f1"))
        scores = scorer.score_batch(
            ["The Cat, sat."],
            [["cat sat"]],
        )[0]
        self.assertEqual(scores, {"exact_match": 1.0, "token_f1": 1.0})

    def test_retrieval_metrics_use_relevant_source_titles(self):
        scores = score_retrieval(
            [{"title": "irrelevant"}, {"title": "Doc-A"}],
            ["doc-a", "doc-b"],
            cutoffs=(1, 2),
        )
        self.assertEqual(scores["mrr"], 0.5)
        self.assertEqual(scores["recall@1"], 0.0)
        self.assertEqual(scores["recall@2"], 0.5)
        discounted_hit = 1 / 1.584962500721156
        self.assertAlmostEqual(
            scores["ndcg@2"],
            discounted_hit / (1 + discounted_hit),
        )

    def test_scoring_and_summary_aggregate_metrics_and_latency(self):
        scorer = MetricScorer(("exact_match", "token_f1"))
        rows = score_records(
            [
                {
                    "prediction": "right",
                    "references": ["right"],
                    "retrieved": [{"title": "doc-a"}],
                    "relevant_sources": ["doc-a"],
                    "wall_seconds": 1.0,
                },
                {
                    "prediction": "wrong",
                    "references": ["right"],
                    "retrieved": [],
                    "relevant_sources": ["doc-a"],
                    "wall_seconds": 3.0,
                },
            ],
            scorer,
            retrieval_cutoffs=(1,),
        )
        summary = summarize(rows)
        self.assertEqual(summary["exact_match"]["mean"], 0.5)
        self.assertEqual(summary["wall_seconds"]["median"], 2.0)
        self.assertEqual(summary["wall_seconds"]["p95"], 3.0)


class RunnerTests(unittest.TestCase):
    def test_runner_writes_repeatable_jsonl_manifest_and_scores(self):
        dataset = EvaluationDataset(
            name="tiny",
            split="validation",
            corpus={"doc-a": "Document text."},
            examples=(
                EvaluationExample(
                    id="q1",
                    question="Question?",
                    references=("matched reference",),
                    relevant_sources=("doc-a",),
                ),
                EvaluationExample(
                    id="q2",
                    question="Second?",
                    references=("matched reference",),
                ),
            ),
        )
        systems_created = []

        def make_system():
            system = FakeSystem()
            systems_created.append(system)
            return system

        with tempfile.TemporaryDirectory() as directory:
            paths = run_suite(
                [dataset],
                {"fake": make_system},
                directory,
                warmup_queries=1,
                repetitions=2,
                memory_probe=FakeMemoryProbe(),
            )
            rows = read_jsonl(paths[0])
            self.assertEqual(len(rows), 4)
            self.assertEqual(len(systems_created[0].calls), 5)
            self.assertEqual(rows[0]["gpu_peak_allocated_delta_bytes"], 50)
            self.assertTrue(paths[0].with_suffix(".manifest.json").exists())

            scorer = MetricScorer(("exact_match", "token_f1"))
            scored_path, summary_path = score_jsonl(
                paths[0],
                Path(directory) / "scored.jsonl",
                scorer,
                retrieval_cutoffs=(1,),
            )
            scored_rows = read_jsonl(scored_path)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(len(scored_rows), 4)
            self.assertEqual(summary["summary"]["exact_match"]["mean"], 1.0)


if __name__ == "__main__":
    unittest.main()
