from __future__ import annotations

import hashlib
import json
import math
import threading
from bisect import bisect_left
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from .chunking import ChunkSpan


@dataclass
class EncodedChunk:
    embedding: list[float]
    state: Mapping[str, Any] | None = None


class StateCapableBackend(Protocol):
    @property
    def fingerprint(self) -> str: ...

    def tokenize(self, text: str) -> Sequence[int]: ...

    def tokenize_with_offsets(
        self, text: str
    ) -> tuple[Sequence[int], Sequence[tuple[int, int]]]: ...

    def embed_after_eos(self, text: str) -> Sequence[float]: ...

    def sentence_perplexities(
        self, text: str, spans: Sequence[ChunkSpan]
    ) -> Sequence[float]: ...

    def encode_chunks(
        self,
        document: str,
        chunks: Sequence[ChunkSpan],
        readthrough: str,
        *,
        include_states: bool,
    ) -> Sequence[EncodedChunk]: ...

    def merge_states(
        self,
        states: Sequence[Mapping[str, Any]],
        method: str,
        weights: Sequence[float] | None = None,
    ) -> Mapping[str, Any]: ...

    def generate_from_state(
        self, state: Mapping[str, Any], question: str, max_new_tokens: int
    ) -> str: ...


class FalconMambaBackend:
    def __init__(
        self,
        model_name: str = "tiiuae/falcon-mamba-7b-instruct",
        *,
        quantized: bool = True,
        device_map: str | Mapping[str, int] = "auto",
        dtype: Any = None,
        revision: str | None = None,
    ):
        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
            )
        except ImportError as error:
            raise RuntimeError(
                "FalconMambaBackend requires torch and transformers"
            ) from error

        if quantized and not torch.cuda.is_available():
            raise RuntimeError("4-bit Falcon Mamba loading requires CUDA")

        self._torch = torch
        self.model_name = model_name
        self.revision = revision
        self.quantized = quantized
        self._lock = threading.RLock()
        load_revision = {"revision": revision} if revision is not None else {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **load_revision)

        load_options: dict[str, Any] = {
            "device_map": device_map,
            "low_cpu_mem_usage": True,
        }
        if quantized:
            load_options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype or torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            load_options["torch_dtype"] = dtype or torch.float16
        else:
            load_options["torch_dtype"] = dtype or (
                torch.float16 if torch.cuda.is_available() else torch.float32
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, **load_revision, **load_options
        ).eval()
        if self.model.config.model_type != "falcon_mamba":
            raise ValueError("This backend requires Falcon Mamba")

        self.device = self.model.get_input_embeddings().weight.device
        self.eos_token_id = self.tokenizer.eos_token_id
        self._fingerprint = self._make_fingerprint()

    def _make_fingerprint(self) -> str:
        config = self.model.config.to_dict()
        payload = {
            "model_name": self.model_name,
            "config": config,
            "tokenizer": getattr(self.tokenizer, "name_or_path", self.model_name),
            "eos_token_id": self.eos_token_id,
            "transformers": __import__("transformers").__version__,
            "revision": self.revision
            or getattr(self.model.config, "_commit_hash", None),
            "quantized": self.quantized,
            "dtype": str(self.model.dtype),
        }
        encoded = json.dumps(payload, sort_keys=True, default=str).encode()
        return hashlib.sha256(encoded).hexdigest()

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def tokenize(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError("Text produced no tokens")
        if min(ids) < 0 or max(ids) >= self.model.config.vocab_size:
            raise ValueError("Token ID outside model vocabulary")
        return [int(token) for token in ids]

    def tokenize_with_offsets(
        self, text: str
    ) -> tuple[list[int], list[tuple[int, int]]]:
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        ids = [int(token) for token in encoded["input_ids"]]
        offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
        if len(ids) != len(offsets):
            raise ValueError("Tokenizer returned mismatched token offsets")
        if any(end <= start for start, end in offsets):
            raise ValueError("Tokenizer must provide a source offset for every token")
        if any(
            offsets[index][0] < offsets[index - 1][0]
            or offsets[index][1] < offsets[index - 1][1]
            for index in range(1, len(offsets))
        ):
            raise ValueError("Tokenizer offsets must be monotonic")
        if ids and (min(ids) < 0 or max(ids) >= self.model.config.vocab_size):
            raise ValueError("Token ID outside model vocabulary")
        return ids, offsets

    def _new_cache(self):
        from transformers import MambaCache

        cache = MambaCache(
            self.model.config,
            max_batch_size=1,
            device=self.device,
            dtype=self.model.dtype,
        )
        cache.seqlen_offset = 0
        return cache

    @staticmethod
    def _snapshot(cache: Any) -> dict[str, Any]:
        return {
            name: getattr(cache, name).detach().cpu().clone()
            for name in ("conv_states", "ssm_states")
        } | {"seqlen_offset": int(cache.seqlen_offset)}

    def _restore(self, state: Mapping[str, Any]):
        torch = self._torch
        cache = self._new_cache()
        with torch.no_grad():
            for name in ("conv_states", "ssm_states"):
                source = state[name]
                target = getattr(cache, name)
                if source.shape != target.shape:
                    raise ValueError(f"Incompatible {name} shape")
                target.copy_(source.to(device=target.device, dtype=target.dtype))
        cache.seqlen_offset = int(state["seqlen_offset"])
        return cache

    def _backbone_forward(self, ids: Sequence[int], cache: Any | None):
        if not ids:
            return None, cache
        if cache is not None and int(cache.seqlen_offset) > 0 and len(ids) > 1:
            output = None
            for token in ids:
                output, cache = self._backbone_forward([token], cache)
            return output, cache

        torch = self._torch
        input_ids = torch.tensor([list(ids)], device=self.device, dtype=torch.long)
        with torch.inference_mode(), self._lock:
            if cache is None:
                output = self.model.backbone(
                    input_ids=input_ids,
                    use_cache=True,
                    return_dict=True,
                )
                cache = output.cache_params
                if cache is None:
                    raise RuntimeError("Model did not return a recurrent cache")
                cache.seqlen_offset = len(ids)
            else:
                position = int(cache.seqlen_offset)
                output = self.model.backbone(
                    input_ids=input_ids,
                    use_cache=True,
                    return_dict=True,
                    cache_params=cache,
                    cache_position=torch.arange(
                        position, position + len(ids), device=self.device
                    ),
                )
                cache.seqlen_offset = position + len(ids)
        return output, cache

    @staticmethod
    def _tokens_for_span(
        ids: Sequence[int],
        offsets: Sequence[tuple[int, int]],
        span: ChunkSpan,
    ) -> list[int]:
        selected: list[int] = []
        for token, (start, end) in zip(ids, offsets):
            if end <= start:
                continue
            overlaps = start < span.end and end > span.start
            if overlaps:
                selected.append(int(token))
        return selected

    @staticmethod
    def _token_prefix_length(
        offsets: Sequence[tuple[int, int]], character_end: int
    ) -> int:
        token_starts = [start for start, _ in offsets]
        return bisect_left(token_starts, character_end)

    @staticmethod
    def _eos_id(eos_token_id: Any) -> int:
        if eos_token_id is None or isinstance(eos_token_id, (list, tuple)):
            raise ValueError("Falcon Mamba requires one EOS token ID")
        return int(eos_token_id)

    def _extract(self, cache: Any, include_state: bool) -> EncodedChunk:
        eos_id = self._eos_id(self.eos_token_id)
        branch = self._restore(self._snapshot(cache))
        output, branch = self._backbone_forward([eos_id], branch)
        if output is None:
            raise RuntimeError("EOS extraction returned no model output")
        vector = (
            output.last_hidden_state[0, -1]
            .detach()
            .float()
            .cpu()
            .tolist()
        )
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Non-finite EOS embedding")
        state = self._snapshot(branch) if include_state else None
        return EncodedChunk(embedding=vector, state=state)

    def embed_after_eos(self, text: str) -> list[float]:
        ids = self.tokenize(text)
        _, cache = self._backbone_forward(ids, None)
        return self._extract(cache, include_state=False).embedding

    def encode_chunks(
        self,
        document: str,
        chunks: Sequence[ChunkSpan],
        readthrough: str,
        *,
        include_states: bool,
    ) -> list[EncodedChunk]:
        if readthrough not in ("full", "partial"):
            raise ValueError("readthrough must be 'full' or 'partial'")
        if not chunks:
            return []

        ids, offsets = self.tokenize_with_offsets(document)
        outputs: list[EncodedChunk | None] = [None] * len(chunks)

        if readthrough == "partial":
            for index, chunk in enumerate(chunks):
                chunk_ids = self._tokens_for_span(ids, offsets, chunk)
                if not chunk_ids:
                    raise ValueError("Chunk contains no model tokens")
                _, cache = self._backbone_forward(chunk_ids, None)
                outputs[index] = self._extract(cache, include_states)
        else:
            indexed_chunks = sorted(
                enumerate(chunks), key=lambda item: (item[1].end, item[0])
            )
            cache = None
            consumed = 0
            for index, chunk in indexed_chunks:
                end_token = self._token_prefix_length(offsets, chunk.end)
                if end_token < consumed:
                    raise ValueError("Full-readthrough chunks must end in document order")
                _, cache = self._backbone_forward(ids[consumed:end_token], cache)
                consumed = end_token
                if consumed == 0:
                    raise ValueError("Chunk contains no model tokens")
                if cache is None:
                    raise RuntimeError("Model did not return a recurrent cache")
                outputs[index] = self._extract(cache, include_states)

        if any(output is None for output in outputs):
            raise RuntimeError("Backend failed to encode every chunk")
        return [output for output in outputs if output is not None]

    def sentence_perplexities(
        self, text: str, spans: Sequence[ChunkSpan]
    ) -> list[float]:
        import torch.nn.functional as functional

        ids, offsets = self.tokenize_with_offsets(text)
        if len(ids) < 2:
            return [1.0] * len(spans)
        torch = self._torch
        input_ids = torch.tensor([ids], device=self.device, dtype=torch.long)
        with torch.inference_mode(), self._lock:
            logits = self.model(input_ids=input_ids, use_cache=False).logits
            losses = functional.cross_entropy(
                logits[:, :-1, :].float().transpose(1, 2),
                input_ids[:, 1:],
                reduction="none",
            )[0]

        results: list[float] = []
        for span in spans:
            sentence_losses = [
                float(losses[index - 1].item())
                for index, (start, end) in enumerate(offsets)
                if index > 0 and end > start and span.start <= start < span.end
            ]
            if not sentence_losses:
                results.append(1.0)
            else:
                mean_loss = sum(sentence_losses) / len(sentence_losses)
                results.append(math.exp(min(mean_loss, 80.0)))
        return results

    def merge_states(
        self,
        states: Sequence[Mapping[str, Any]],
        method: str,
        weights: Sequence[float] | None = None,
    ) -> Mapping[str, Any]:
        if not states:
            raise ValueError("No states to merge")
        if method not in ("average", "sum", "max", "affine"):
            raise ValueError(f"Unknown state merge method: {method}")
        if method == "affine":
            if weights is None or len(weights) != len(states):
                raise ValueError("Affine merging requires one weight per state")
            if any(not math.isfinite(weight) or weight < 0 for weight in weights):
                raise ValueError("Affine weights must be finite and nonnegative")
            if not math.isclose(sum(weights), 1.0, rel_tol=1e-5, abs_tol=1e-6):
                raise ValueError("Affine weights must sum to one")

        torch = self._torch
        merged: dict[str, Any] = {
            "seqlen_offset": max(int(state["seqlen_offset"]) for state in states)
        }
        for name in ("conv_states", "ssm_states"):
            tensors = [state[name] for state in states]
            if any(tensor.shape != tensors[0].shape for tensor in tensors):
                raise ValueError(f"Incompatible {name} shapes")
            values = torch.stack([tensor.float() for tensor in tensors], dim=0)

            if method == "max":
                result = values.max(dim=0).values
            elif method == "sum":
                result = values.sum(dim=0)
            else:
                effective_weights = (
                    [1 / len(states)] * len(states)
                    if method == "average"
                    else list(weights or [])
                )
                weight_tensor = torch.tensor(
                    effective_weights, device=values.device, dtype=values.dtype
                ).view((-1,) + (1,) * (values.ndim - 1))
                result = (values * weight_tensor).sum(dim=0)

            if not torch.isfinite(result).all():
                raise ValueError(f"Non-finite values after {name} merging")
            merged[name] = result.to(tensors[0].dtype)
        return merged

    def generate_from_state(
        self, state: Mapping[str, Any], question: str, max_new_tokens: int
    ) -> str:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        prompt = (
            "\nAnswer the following question using only the provided context. "
            "If the context does not contain enough information, say that you "
            "cannot determine the answer.\n"
            f"Question: {question}\nAnswer:"
        )
        question_ids = self.tokenize(prompt)
        cache = self._restore(state)
        torch = self._torch

        def forward(ids: Sequence[int]):
            position = int(cache.seqlen_offset)
            input_ids = torch.tensor([list(ids)], device=self.device, dtype=torch.long)
            with self._lock:
                output = self.model(
                    input_ids=input_ids,
                    use_cache=True,
                    return_dict=True,
                    cache_params=cache,
                    cache_position=torch.arange(
                        position, position + len(ids), device=self.device
                    ),
                )
                cache.seqlen_offset = position + len(ids)
            return output

        with torch.inference_mode():
            logits = None
            for token in question_ids:
                logits = forward([token]).logits[:, -1, :]
            generated: list[int] = []
            eos_id = self._eos_id(self.eos_token_id)
            for _ in range(max_new_tokens):
                token = int(logits.argmax(dim=-1).item())
                if token == eos_id:
                    break
                generated.append(token)
                logits = forward([token]).logits[:, -1, :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def synchronize(self) -> None:
        if self._torch.cuda.is_available():
            self._torch.cuda.synchronize(self.device)
