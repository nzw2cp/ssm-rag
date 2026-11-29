
# Falcon inference adapter for baseline, PRECOG, Souping, and combined RAG.

import hashlib
import json
import pickle
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Precog" / "PRECOG_Falcon"))
sys.path.insert(0, str(ROOT / "Souping"))


class ModelWrapper:
    MODES = ("baseline", "precog", "souping", "combined")
    POOLING = ("average", "sum", "max")
    REQUIRED = (
        "forward",
        "prepare",
        "continue_tokens",
        "snapshot",
        "restore_snapshot",
        "encode_document",
        "restore_chunk",
    )

    def __init__(self, state_dir=None, engine=None, pool=None):
        # Reuse one Falcon model for all inference methods.
        if engine is None:
            from PRECOG import PRECOG

            engine = PRECOG(
                storage_dir=state_dir or ROOT / "RAG" / "falcon_states"
            )

        if pool is None:
            from Souping import Souping
            pool = Souping.merge

        missing = [
            name for name in self.REQUIRED
            if not callable(getattr(engine, name, None))
        ]

        if missing:
            raise TypeError(
                f"Incompatible PRECOG engine; missing: {', '.join(missing)}"
            )

        if not callable(pool):
            raise TypeError("Souping merge function must be callable")

        self.engine = engine
        self.pool = pool

    @staticmethod
    def _document(chunk):
        return f"Source: {chunk['title']}\n{chunk['text']}"

    @staticmethod
    def _suffix(question):
        return f"\nQuestion: {question}\nAnswer:"

    def _fingerprint(self, chunk):
        text = self._document(chunk)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _state_matches(self, chunk):
        entry = self.engine.manifest.get(chunk["id"], {})
        return entry.get("input_sha256") == self._fingerprint(chunk)

    def _save_manifest(self):
        path = self.engine.manifest_path
        temp = path.with_suffix(".tmp")

        temp.write_text(
            json.dumps(self.engine.manifest, indent=2),
            encoding="utf-8",
        )
        temp.replace(path)

    def prepare_states(self, chunks):
        # Rebuild missing, outdated, or unreadable saved states.
        updated = 0

        for chunk in chunks:
            if self._state_matches(chunk):
                try:
                    self.engine.restore_chunk(chunk["id"])
                    continue
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    KeyError,
                    EOFError,
                    pickle.UnpicklingError,
                ):
                    pass

            self.engine.encode_document(
                chunk["id"],
                self._document(chunk),
            )

            self.engine.manifest[chunk["id"]][
                "input_sha256"
            ] = self._fingerprint(chunk)

            self._save_manifest()
            updated += 1

        return updated

    def _cached_state(self, chunk):
        if not self._state_matches(chunk):
            raise ValueError(
                f"Missing/outdated state for {chunk['id']}; "
                "run prepare first"
            )

        try:
            cache = self.engine.restore_chunk(chunk["id"])
            return self.engine.snapshot(cache)

        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            EOFError,
            pickle.UnpicklingError,
        ) as error:
            raise ValueError(
                f"Invalid saved state for {chunk['id']}; "
                "run prepare again"
            ) from error

    @torch.inference_mode()
    def _decode(self, logits, state, limit):
        # Keep only the last-token logits and restore the cache once.
        cache = self.engine.restore_snapshot(state)
        next_logits = logits[:, -1, :].to(self.engine.device)

        generated = []
        eos = self.engine.tokenizer.eos_token_id

        for step in range(limit):
            token = int(next_logits.argmax(-1).item())

            if eos is not None and token == eos:
                break

            generated.append(token)

            # Avoid an unnecessary forward pass after the final token.
            if step + 1 < limit:
                output = self.engine.forward(
                    [token],
                    cache=cache,
                    position=cache.seqlen_offset,
                )
                next_logits = output.logits[:, -1, :]

        return self.engine.tokenizer.decode(
            generated,
            skip_special_tokens=True,
        ).strip()

    @torch.inference_mode()
    def generate(
        self,
        question,
        chunks,
        mode="baseline",
        max_new_tokens=64,
        pooling="average",
    ):
        if mode not in self.MODES:
            raise ValueError(f"Invalid inference mode: {mode}")

        if pooling not in self.POOLING:
            raise ValueError(f"Invalid pooling method: {pooling}")

        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")

        if not chunks:
            return "UNKNOWN"

        suffix = self._suffix(question)

        if mode == "baseline":
            # Process all retrieved documents together with the question.
            context = "\n\n".join(
                self._document(chunk) for chunk in chunks
            )

            result = self.engine.forward(
                self.engine.tokens(context + suffix)
            )

            last_logits = result.logits[:, -1:, :].detach().clone()
            state = self.engine.snapshot(result.cache_params)

            del result

            return self._decode(
                last_logits,
                state,
                max_new_tokens,
            )

        if mode == "precog":
            # PRECOG-only currently supports one retrieved chunk.
            if len(chunks) != 1:
                raise ValueError("PRECOG-only requires k=1")

            state = self._cached_state(chunks[0])

        elif mode == "souping":
            # Encode independently without reusing saved PRECOG states.
            states = [
                self.engine.prepare(self._document(chunk))[1]
                for chunk in chunks
            ]

            state = self.pool(states, pooling)

        else:
            # Restore saved PRECOG states and merge them using Souping.
            states = [
                self._cached_state(chunk)
                for chunk in chunks
            ]

            state = self.pool(states, pooling)

        method = (
            "sequential"
            if mode == "souping"
            else "multitoken"
        )

        logits, state = self.engine.continue_tokens(
            state,
            state["seqlen_offset"],
            suffix,
            method=method,
        )

        return self._decode(
            logits,
            state,
            max_new_tokens,
        )
