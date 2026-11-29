from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence


@dataclass(frozen=True)
class ChunkSpan:
    start: int
    end: int
    text: str


class ChunkSignalProvider(Protocol):
    def tokenize_with_offsets(
        self, text: str
    ) -> tuple[Sequence[int], Sequence[tuple[int, int]]]: ...

    def tokenize(self, text: str) -> Sequence[int]: ...

    def embed_after_eos(self, text: str) -> Sequence[float]: ...

    def sentence_perplexities(
        self, text: str, spans: Sequence[ChunkSpan]
    ) -> Sequence[float]: ...


class Chunker(Protocol):
    def split(self, text: str, signals: ChunkSignalProvider) -> list[ChunkSpan]: ...

    def config(self) -> dict[str, object]: ...


def sentence_spans(text: str) -> list[ChunkSpan]:
    spans: list[ChunkSpan] = []
    start = 0

    for match in re.finditer(r"[.!?]+(?=\s|$)", text):
        end = match.end()
        if text[start:end].strip():
            spans.append(ChunkSpan(start, end, text[start:end]))
        start = end

    if text[start:].strip():
        spans.append(ChunkSpan(start, len(text), text[start:]))

    if not spans and text.strip():
        spans.append(ChunkSpan(0, len(text), text))

    return spans


def _token_count(text: str, signals: ChunkSignalProvider) -> int:
    return len(signals.tokenize(text))


def _bounded_sentences(
    spans: Sequence[ChunkSpan],
    max_tokens: int,
    signals: ChunkSignalProvider,
) -> list[ChunkSpan]:
    result: list[ChunkSpan] = []
    splitter = FixedTokenChunker(max_tokens=max_tokens, overlap=0)
    for span in spans:
        if _token_count(span.text, signals) <= max_tokens:
            result.append(span)
            continue
        result.extend(
            ChunkSpan(
                span.start + part.start,
                span.start + part.end,
                part.text,
            )
            for part in splitter.split(span.text, signals)
        )
    return result


def _combine(spans: Sequence[ChunkSpan]) -> ChunkSpan:
    start, end = spans[0].start, spans[-1].end
    return ChunkSpan(start, end, "".join(span.text for span in spans))


class FixedTokenChunker:
    def __init__(self, max_tokens: int = 512, overlap: float = 0.1):
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if not 0 <= overlap < 1:
            raise ValueError("overlap must be in [0, 1)")
        self.max_tokens = max_tokens
        self.overlap = overlap

    def split(self, text: str, signals: ChunkSignalProvider) -> list[ChunkSpan]:
        token_ids, offsets = signals.tokenize_with_offsets(text)
        valid = [
            (start, end)
            for start, end in offsets
            if end > start and 0 <= start < end <= len(text)
        ]
        if len(valid) != len(token_ids):
            raise ValueError("Tokenizer returned invalid or missing offsets")
        if not valid:
            return []

        stride = max(1, int(self.max_tokens * (1 - self.overlap)))
        chunks: list[ChunkSpan] = []
        for token_start in range(0, len(valid), stride):
            token_end = min(token_start + self.max_tokens, len(valid))
            char_start = valid[token_start][0]
            char_end = valid[token_end - 1][1]
            chunks.append(
                ChunkSpan(char_start, char_end, text[char_start:char_end])
            )
            if token_end == len(valid):
                break

        return chunks

    def config(self) -> dict[str, object]:
        return {
            "type": "fixed_tokens",
            "max_tokens": self.max_tokens,
            "overlap": self.overlap,
        }


class CosineSimilarityChunker:
    def __init__(self, threshold: float, max_tokens: int = 512):
        if not -1 <= threshold <= 1:
            raise ValueError("threshold must be in [-1, 1]")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.threshold = threshold
        self.max_tokens = max_tokens

    @staticmethod
    def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
        if len(left) != len(right) or not left:
            raise ValueError("Sentence embeddings must have matching dimensions")
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return dot / (left_norm * right_norm)

    def split(self, text: str, signals: ChunkSignalProvider) -> list[ChunkSpan]:
        sentences = _bounded_sentences(
            sentence_spans(text), self.max_tokens, signals
        )
        if not sentences:
            return []

        embeddings = [signals.embed_after_eos(span.text) for span in sentences]
        counts = [_token_count(span.text, signals) for span in sentences]
        chunks: list[ChunkSpan] = []
        current: list[ChunkSpan] = [sentences[0]]
        current_count = counts[0]

        for index in range(1, len(sentences)):
            similarity = self._cosine(embeddings[index - 1], embeddings[index])
            over_limit = current_count + counts[index] > self.max_tokens
            if similarity < self.threshold or over_limit:
                chunks.append(_combine(current))
                current = []
                current_count = 0
            current.append(sentences[index])
            current_count += counts[index]

        if current:
            chunks.append(_combine(current))
        return chunks

    def config(self) -> dict[str, object]:
        return {
            "type": "cosine_similarity",
            "threshold": self.threshold,
            "max_tokens": self.max_tokens,
        }


class PerplexityChunker:
    def __init__(self, threshold: float, max_tokens: int = 512):
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("threshold must be a positive finite perplexity")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.threshold = threshold
        self.max_tokens = max_tokens

    def split(self, text: str, signals: ChunkSignalProvider) -> list[ChunkSpan]:
        original_sentences = sentence_spans(text)
        if not original_sentences:
            return []
        original_scores = signals.sentence_perplexities(text, original_sentences)
        if len(original_scores) != len(original_sentences):
            raise ValueError("Backend returned the wrong number of perplexity scores")
        if any(not math.isfinite(score) or score <= 0 for score in original_scores):
            raise ValueError("Perplexity scores must be positive and finite")

        sentences: list[ChunkSpan] = []
        scores: list[float] = []
        splitter = FixedTokenChunker(max_tokens=self.max_tokens, overlap=0)
        for sentence, score in zip(original_sentences, original_scores):
            parts = (
                [sentence]
                if _token_count(sentence.text, signals) <= self.max_tokens
                else [
                    ChunkSpan(
                        sentence.start + part.start,
                        sentence.start + part.end,
                        part.text,
                    )
                    for part in splitter.split(sentence.text, signals)
                ]
            )
            sentences.extend(parts)
            scores.extend([1.0] * (len(parts) - 1) + [score])

        chunks: list[ChunkSpan] = []
        current: list[ChunkSpan] = []
        current_count = 0

        for index, sentence in enumerate(sentences):
            count = _token_count(sentence.text, signals)
            if current and current_count + count > self.max_tokens:
                chunks.append(_combine(current))
                current = []
                current_count = 0

            current.append(sentence)
            current_count += count

            boundary_after_sentence = (
                scores[index] >= self.threshold and index < len(sentences) - 1
            )
            if boundary_after_sentence:
                chunks.append(_combine(current))
                current = []
                current_count = 0

        if current:
            chunks.append(_combine(current))
        return chunks

    def config(self) -> dict[str, object]:
        return {
            "type": "perplexity",
            "threshold": self.threshold,
            "max_tokens": self.max_tokens,
        }


def chunker_from_config(config: Mapping[str, object]) -> Chunker:
    chunker_type = config.get("type")
    if chunker_type == "fixed_tokens":
        return FixedTokenChunker(
            max_tokens=int(config["max_tokens"]),
            overlap=float(config["overlap"]),
        )
    if chunker_type == "cosine_similarity":
        return CosineSimilarityChunker(
            threshold=float(config["threshold"]),
            max_tokens=int(config["max_tokens"]),
        )
    if chunker_type == "perplexity":
        return PerplexityChunker(
            threshold=float(config["threshold"]),
            max_tokens=int(config["max_tokens"]),
        )
    raise ValueError(f"Unknown persisted chunker type: {chunker_type}")
