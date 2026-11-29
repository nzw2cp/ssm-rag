from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class EvaluationExample:
    id: str
    question: str
    references: tuple[str, ...]
    relevant_sources: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Evaluation example id must be nonempty")
        if not self.question.strip():
            raise ValueError("Evaluation question must be nonempty")
        if not self.references or any(not answer.strip() for answer in self.references):
            raise ValueError("Each example requires at least one nonempty reference")


@dataclass(frozen=True)
class EvaluationDataset:
    name: str
    split: str
    corpus: Mapping[str, str]
    examples: Sequence[EvaluationExample]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or not self.split:
            raise ValueError("Dataset name and split must be nonempty")
        if not self.corpus:
            raise ValueError("Evaluation corpus must be nonempty")
        if not self.examples:
            raise ValueError("Evaluation dataset must contain examples")
        ids = [example.id for example in self.examples]
        if len(ids) != len(set(ids)):
            raise ValueError("Evaluation example ids must be unique")
        missing = {
            source
            for example in self.examples
            for source in example.relevant_sources
            if source not in self.corpus
        }
        if missing:
            raise ValueError(f"Relevant sources are missing from corpus: {sorted(missing)}")


def _references(record: Mapping[str, Any]) -> tuple[str, ...]:
    candidates = record.get("references")
    if candidates is None:
        candidates = record.get("answer")
    if isinstance(candidates, str):
        candidates = [candidates]
    if isinstance(candidates, Mapping):
        candidates = candidates.get("aliases") or candidates.get("value")
        if isinstance(candidates, str):
            candidates = [candidates]
    if not isinstance(candidates, Sequence):
        return ()
    return tuple(dict.fromkeys(str(value).strip() for value in candidates if str(value).strip()))


def _supporting_titles(value: Any) -> tuple[str, ...]:
    if isinstance(value, Mapping):
        titles = value.get("title", ()) or ()
    else:
        titles = value or ()
    if isinstance(titles, str):
        titles = [titles]
    result: list[str] = []
    for item in titles:
        if isinstance(item, Mapping):
            title = item.get("title")
        elif isinstance(item, Sequence) and not isinstance(item, str):
            title = item[0] if item else None
        else:
            title = item
        if title is not None and str(title) not in result:
            result.append(str(title))
    return tuple(result)


def _append_document(
    corpus_parts: dict[str, list[str]],
    title: Any,
    sentences: Iterable[Any],
) -> None:
    if title is None:
        return
    title = str(title)
    target = corpus_parts.setdefault(title, [])
    for sentence in sentences:
        text = str(sentence).strip()
        if text and text not in target:
            target.append(text)


def _finish(
    name: str,
    split: str,
    corpus_parts: Mapping[str, Sequence[str]],
    examples: Sequence[EvaluationExample],
    metadata: Mapping[str, Any] | None = None,
) -> EvaluationDataset:
    corpus = {
        title: " ".join(sentences)
        for title, sentences in corpus_parts.items()
        if sentences
    }
    return EvaluationDataset(name, split, corpus, tuple(examples), metadata or {})


def _example_from_record(
    record: Mapping[str, Any],
    index: int,
    *,
    source_field: str = "supporting_facts",
) -> EvaluationExample:
    references = _references(record)
    if not references:
        raise ValueError(f"Dataset record {index} has no answer reference")
    return EvaluationExample(
        id=str(record.get("id", record.get("_id", index))),
        question=str(record["question"]),
        references=references,
        relevant_sources=_supporting_titles(record.get(source_field)),
        metadata={"type": record.get("type"), "level": record.get("level")},
    )


def two_wiki(
    records: Iterable[Mapping[str, Any]],
    *,
    split: str = "validation",
    evaluation_records: Iterable[Mapping[str, Any]] | None = None,
) -> EvaluationDataset:
    corpus_parts: dict[str, list[str]] = {}
    examples: list[EvaluationExample] = []

    def add_context(record: Mapping[str, Any]) -> None:
        context = record.get("context", {})
        titles = context.get("title", ())
        sentences = context.get("sentences", ())
        for title, sentence_list in zip(titles, sentences):
            _append_document(corpus_parts, title, sentence_list)

    if evaluation_records is None:
        for index, record in enumerate(records):
            add_context(record)
            examples.append(_example_from_record(record, index))
    else:
        for record in records:
            add_context(record)
        examples.extend(
            _example_from_record(record, index)
            for index, record in enumerate(evaluation_records)
        )

    return _finish(
        "2wiki",
        split,
        corpus_parts,
        examples,
        {"source_dataset": "framolfese/2WikiMultihopQA"},
    )


def hotpot_qa(
    records: Iterable[Mapping[str, Any]],
    *,
    split: str = "validation",
    evaluation_records: Iterable[Mapping[str, Any]] | None = None,
) -> EvaluationDataset:
    corpus_parts: dict[str, list[str]] = {}
    examples: list[EvaluationExample] = []

    def add_context(record: Mapping[str, Any]) -> None:
        for item in record.get("context", ()):
            if len(item) >= 2:
                _append_document(corpus_parts, item[0], item[1])

    if evaluation_records is None:
        for index, record in enumerate(records):
            add_context(record)
            examples.append(_example_from_record(record, index))
    else:
        for record in records:
            add_context(record)
        examples.extend(
            _example_from_record(record, index)
            for index, record in enumerate(evaluation_records)
        )

    return _finish(
        "hotpotqa",
        split,
        corpus_parts,
        examples,
        {"source_dataset": "hotpot_qa"},
    )


def from_records(
    name: str,
    split: str,
    records: Iterable[Mapping[str, Any]],
    corpus: Mapping[str, str],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> EvaluationDataset:
    examples = []
    for index, record in enumerate(records):
        references = _references(record)
        if not references:
            raise ValueError(f"Record {index} has no answer reference")
        examples.append(
            EvaluationExample(
                id=str(record.get("id", index)),
                question=str(record["question"]),
                references=references,
                relevant_sources=_supporting_titles(
                    record.get("relevant_sources", record.get("supporting_facts"))
                ),
                metadata=record.get("metadata", {}),
            )
        )
    return EvaluationDataset(name, split, dict(corpus), tuple(examples), metadata or {})
