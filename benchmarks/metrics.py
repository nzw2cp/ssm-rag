from __future__ import annotations

import math
import re
import statistics
import string
from collections import Counter
from typing import Any, Mapping, Sequence


_SUPPORTED_METRICS = {
    "exact_match",
    "token_f1",
    "bleu",
    "rouge1",
    "rouge2",
    "rougeL",
    "bertscore_precision",
    "bertscore_recall",
    "bertscore_f1",
}


def normalize_answer(text: str) -> str:
    lowered = text.lower()
    no_punctuation = "".join(
        character for character in lowered if character not in string.punctuation
    )
    no_articles = re.sub(r"\b(a|an|the)\b", " ", no_punctuation)
    return " ".join(no_articles.split())


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(reference))


def token_f1(prediction: str, reference: str) -> float:
    predicted = normalize_answer(prediction).split()
    expected = normalize_answer(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


class MetricScorer:
    def __init__(
        self,
        metrics: Sequence[str],
        *,
        language: str = "en",
        bertscore_model_type: str | None = None,
        bertscore_scorer: Any = None,
        bleu_scorer: Any = None,
        rouge_scorer: Any = None,
        rouge_stemmer: bool = False,
    ):
        unknown = set(metrics) - _SUPPORTED_METRICS
        if unknown:
            raise ValueError(f"Unsupported metrics: {sorted(unknown)}")
        self.metrics = tuple(dict.fromkeys(metrics))
        self.language = language
        self.bertscore_model_type = bertscore_model_type
        self._bertscore = bertscore_scorer
        self._bleu = bleu_scorer
        self._rouge = rouge_scorer
        self.rouge_stemmer = rouge_stemmer

        if any(metric.startswith("bertscore_") for metric in self.metrics):
            if not bertscore_model_type and bertscore_scorer is None:
                raise ValueError(
                    "bertscore_model_type is required when BERTScore is enabled"
                )
            if self._bertscore is None:
                try:
                    from bert_score import BERTScorer
                except ImportError as error:
                    raise RuntimeError(
                        "BERTScore requires bert-score; install requirements-evaluation.txt"
                    ) from error
                self._bertscore = BERTScorer(
                    model_type=bertscore_model_type,
                    lang=language,
                    rescale_with_baseline=False,
                )

        if "bleu" in self.metrics and self._bleu is None:
            try:
                from sacrebleu.metrics import BLEU
            except ImportError as error:
                raise RuntimeError(
                    "BLEU requires sacrebleu; install requirements-evaluation.txt"
                ) from error
            self._bleu = BLEU(effective_order=True, smooth_method="exp")

        if any(metric.startswith("rouge") for metric in self.metrics) and self._rouge is None:
            try:
                from rouge_score.rouge_scorer import RougeScorer
            except ImportError as error:
                raise RuntimeError(
                    "ROUGE requires rouge-score; install requirements-evaluation.txt"
                ) from error
            rouge_types = [
                metric for metric in self.metrics if metric in ("rouge1", "rouge2", "rougeL")
            ]
            self._rouge = RougeScorer(rouge_types, use_stemmer=rouge_stemmer)

    def config(self) -> dict[str, Any]:
        return {
            "metrics": list(self.metrics),
            "language": self.language,
            "bertscore_model_type": self.bertscore_model_type,
            "rouge_stemmer": self.rouge_stemmer,
            "bleu": {
                "effective_order": True,
                "smooth_method": "exp",
            }
            if "bleu" in self.metrics
            else None,
        }

    def score_batch(
        self,
        predictions: Sequence[str],
        references: Sequence[Sequence[str]],
    ) -> list[dict[str, float]]:
        if len(predictions) != len(references):
            raise ValueError("Predictions and references must have equal lengths")
        if any(not refs for refs in references):
            raise ValueError("Every prediction requires at least one reference")

        scores: list[dict[str, float]] = [dict() for _ in predictions]
        for index, (prediction, refs) in enumerate(zip(predictions, references)):
            if "exact_match" in self.metrics:
                scores[index]["exact_match"] = max(
                    exact_match(prediction, reference) for reference in refs
                )
            if "token_f1" in self.metrics:
                scores[index]["token_f1"] = max(
                    token_f1(prediction, reference) for reference in refs
                )
            if "bleu" in self.metrics:
                scores[index]["bleu"] = float(
                    self._bleu.sentence_score(prediction, list(refs)).score
                )
            rouge_metrics = [
                metric
                for metric in self.metrics
                if metric in ("rouge1", "rouge2", "rougeL")
            ]
            if rouge_metrics:
                reference_scores = [
                    self._rouge.score(reference, prediction) for reference in refs
                ]
                for metric in rouge_metrics:
                    scores[index][metric] = max(
                        float(result[metric].fmeasure) for result in reference_scores
                    )

        if any(metric.startswith("bertscore_") for metric in self.metrics):
            pairs: list[tuple[int, int]] = []
            candidates: list[str] = []
            references_flat: list[str] = []
            for index, (prediction, refs) in enumerate(zip(predictions, references)):
                for reference_index, reference in enumerate(refs):
                    pairs.append((index, reference_index))
                    candidates.append(prediction)
                    references_flat.append(reference)
            precision, recall, f1 = self._bertscore.score(
                candidates, references_flat
            )
            values = [
                self._to_float_list(value) for value in (precision, recall, f1)
            ]
            best: dict[int, tuple[float, float, float]] = {}
            for pair_index, (example_index, _) in enumerate(pairs):
                current = (values[0][pair_index], values[1][pair_index], values[2][pair_index])
                previous = best.get(example_index)
                if previous is None or current[2] > previous[2]:
                    best[example_index] = current
            for index, (precision_value, recall_value, f1_value) in best.items():
                if "bertscore_precision" in self.metrics:
                    scores[index]["bertscore_precision"] = precision_value
                if "bertscore_recall" in self.metrics:
                    scores[index]["bertscore_recall"] = recall_value
                if "bertscore_f1" in self.metrics:
                    scores[index]["bertscore_f1"] = f1_value
        return scores

    @staticmethod
    def _to_float_list(values: Any) -> list[float]:
        if hasattr(values, "detach"):
            values = values.detach().cpu()
        if hasattr(values, "tolist"):
            values = values.tolist()
        return [float(value) for value in values]


def score_records(
    records: Sequence[Mapping[str, Any]],
    scorer: MetricScorer,
    *,
    retrieval_cutoffs: Sequence[int] = (1, 3, 5),
) -> list[dict[str, Any]]:
    answer_scores = scorer.score_batch(
        [str(record["prediction"]) for record in records],
        [record["references"] for record in records],
    )
    scored: list[dict[str, Any]] = []
    for record, answer_score in zip(records, answer_scores):
        row = dict(record)
        row["metrics"] = {
            **answer_score,
            **score_retrieval(
                record.get("retrieved", ()),
                record.get("relevant_sources", ()),
                retrieval_cutoffs,
            ),
        }
        scored.append(row)
    return scored


def score_retrieval(
    retrieved: Sequence[Mapping[str, Any]],
    relevant_sources: Sequence[str],
    cutoffs: Sequence[int] = (1, 3, 5),
) -> dict[str, float | None]:
    if any(k <= 0 for k in cutoffs):
        raise ValueError("Retrieval cutoffs must be positive")
    if not relevant_sources:
        return {
            "mrr": None,
            **{
                metric: None
                for k in cutoffs
                for metric in (f"recall@{k}", f"ndcg@{k}")
            },
        }
    relevant = {source.casefold() for source in relevant_sources}
    ranked = [str(item.get("title", "")).casefold() for item in retrieved]
    first_rank = next(
        (rank for rank, title in enumerate(ranked, 1) if title in relevant),
        None,
    )
    result: dict[str, float | None] = {
        "mrr": 0.0 if first_rank is None else 1.0 / first_rank
    }
    for cutoff in cutoffs:
        found = {title for title in ranked[:cutoff] if title in relevant}
        result[f"recall@{cutoff}"] = len(found) / len(relevant)
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, title in enumerate(ranked[:cutoff], 1)
            if title in relevant
        )
        ideal_hits = min(len(relevant), cutoff)
        ideal_dcg = sum(
            1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1)
        )
        result[f"ndcg@{cutoff}"] = dcg / ideal_dcg if ideal_dcg else 0.0
    return result


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float | int]]:
    if not records:
        raise ValueError("Cannot summarize an empty result set")
    metric_values: dict[str, list[float]] = {}
    performance_values: dict[str, list[float]] = {}

    for record in records:
        for name, value in record.get("metrics", {}).items():
            if value is not None and math.isfinite(float(value)):
                metric_values.setdefault(name, []).append(float(value))
        wall = record.get("wall_seconds")
        if wall is not None and math.isfinite(float(wall)):
            performance_values.setdefault("wall_seconds", []).append(float(wall))
        for name, value in record.get("stage_timings", {}).items():
            if value is not None and math.isfinite(float(value)):
                performance_values.setdefault(name, []).append(float(value))
        for name in (
            "gpu_peak_allocated_bytes",
            "gpu_peak_allocated_delta_bytes",
            "gpu_peak_reserved_bytes",
            "gpu_peak_reserved_delta_bytes",
        ):
            value = record.get(name)
            if value is not None and math.isfinite(float(value)):
                performance_values.setdefault(name, []).append(float(value))

    result: dict[str, dict[str, float | int]] = {}
    for name, values in metric_values.items():
        result[name] = {
            "count": len(values),
            "mean": statistics.fmean(values),
        }
    for name, values in performance_values.items():
        ordered = sorted(values)
        p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
        result[name] = {
            "count": len(ordered),
            "mean": statistics.fmean(ordered),
            "median": statistics.median(ordered),
            "p95": ordered[p95_index],
        }
    return result
