
# Test inference routing and saved-state recovery without loading Falcon.

import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from model_wrapper import ModelWrapper


class FakeEngine:
    def __init__(self, folder):
        self.manifest_path = Path(folder) / "manifest.json"

        self.manifest = {}
        self.saved = {}
        self.calls = []

        self.device = torch.device("cpu")

        self.tokenizer = SimpleNamespace(
            eos_token_id=99,
            decode=lambda ids, skip_special_tokens=True: "answer",
        )

    def tokens(self, text):
        return [ord(c) % 60 + 1 for c in text]

    def prepare(self, text):
        self.calls.append("encode")

        state = {
            "seqlen_offset": len(text),
            "conv_states": torch.ones(1, 2),
            "ssm_states": torch.ones(1, 2),
        }

        return len(text), state

    def encode_document(self, key, text):
        _, self.saved[key] = self.prepare(text)

        self.manifest[key] = {
            "file": "mock.pt",
        }

    def restore_chunk(self, key):
        self.calls.append("restore_chunk")

        if key not in self.saved:
            raise FileNotFoundError("Saved state missing")

        return self.saved[key]

    def snapshot(self, cache):
        if isinstance(cache, dict):
            return dict(cache)

        return {
            "seqlen_offset": cache.seqlen_offset,
            "conv_states": torch.ones(1, 2),
            "ssm_states": torch.ones(1, 2),
        }

    def restore_snapshot(self, state):
        return SimpleNamespace(
            seqlen_offset=state["seqlen_offset"]
        )

    def forward(self, ids, cache=None, position=None):
        self.calls.append("forward")

        if cache is not None:
            cache.seqlen_offset = position + len(ids)
        else:
            cache = SimpleNamespace(
                seqlen_offset=len(ids)
            )

        return SimpleNamespace(
            logits=torch.tensor([[[0.0, 1.0]]]),
            cache_params=cache,
        )

    def continue_tokens(
        self,
        state,
        length,
        suffix,
        method="multitoken",
    ):
        self.calls.append("continue_" + method)

        state = {
            **state,
            "seqlen_offset": length + len(suffix),
        }

        return torch.tensor([[[0.0, 1.0]]]), state


def fails(fn, exception):
    try:
        fn()
    except exception:
        return

    raise AssertionError(
        f"Expected {exception.__name__}"
    )


def main():
    chunks = [
        {
            "id": "a",
            "title": "A",
            "text": "one",
        },
        {
            "id": "b",
            "title": "B",
            "text": "two",
        },
    ]

    with tempfile.TemporaryDirectory() as folder:
        engine = FakeEngine(folder)
        merges = []

        def merge(states, method):
            merges.append((len(states), method))
            return states[0]

        wrapper = ModelWrapper(
            engine=engine,
            pool=merge,
        )

        # Verify baseline processing.
        wrapper.generate(
            "Q?",
            chunks,
            mode="baseline",
            max_new_tokens=3,
        )

        assert engine.calls.count("forward") == 3
        assert "encode" not in engine.calls

        # Verify independent Souping.
        engine.calls.clear()

        wrapper.generate(
            "Q?",
            chunks,
            mode="souping",
            max_new_tokens=2,
            pooling="max",
        )

        assert engine.calls.count("encode") == 2
        assert merges[-1] == (2, "max")
        assert "continue_sequential" in engine.calls

        # Prepare and reuse saved states.
        engine.calls.clear()

        assert wrapper.prepare_states(chunks) == 2
        assert wrapper.prepare_states(chunks) == 0

        # Simulate a missing saved state.
        del engine.saved["a"]

        assert wrapper.prepare_states(chunks) == 1

        # Verify PRECOG routing.
        engine.calls.clear()

        wrapper.generate(
            "Q?",
            chunks[:1],
            mode="precog",
            max_new_tokens=2,
        )

        assert "continue_multitoken" in engine.calls

        # Verify combined PRECOG and Souping.
        wrapper.generate(
            "Q?",
            chunks,
            mode="combined",
            max_new_tokens=2,
        )

        assert merges[-1] == (2, "average")

        # Check invalid and outdated states.
        fails(
            lambda: wrapper.generate(
                "Q?", chunks, mode="precog"
            ),
            ValueError,
        )

        altered = {
            **chunks[0],
            "text": "updated",
        }

        fails(
            lambda: wrapper.generate(
                "Q?", [altered], mode="precog"
            ),
            ValueError,
        )

        fails(
            lambda: wrapper.generate(
                "Q?", chunks, mode="invalid"
            ),
            ValueError,
        )

        # Missing saved states must not silently trigger new encoding.
        del engine.saved["b"]

        fails(
            lambda: wrapper.generate(
                "Q?", chunks, mode="combined"
            ),
            ValueError,
        )

        # Reject incompatible PRECOG implementations.
        fails(
            lambda: ModelWrapper(
                engine=object(),
                pool=merge,
            ),
            TypeError,
        )

    print("Inference routing and recovery: PASS")


if __name__ == "__main__":
    main()
