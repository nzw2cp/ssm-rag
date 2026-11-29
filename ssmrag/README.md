# State-capable RAG

This package separates model-specific recurrent-state operations from chunk
selection, HNSW retrieval, and state souping. `FalconMambaBackend` is the first
backend; another state-capable model can implement `StateCapableBackend`.

## Basic usage

```python
from ssmrag import FalconMambaBackend, FixedTokenChunker, RAG

backend = FalconMambaBackend()
rag = RAG(
    backend,
    chunker=FixedTokenChunker(max_tokens=512, overlap=0.1),
    readthrough="partial",
)
rag.ingest({"document title": "Document text."})
rag.save("/path/outside/the/source/tree/my-index")

loaded = RAG.load(
    "/path/outside/the/source/tree/my-index",
    backend,
)
result = loaded.query("A question", k=3)
```

Cosine and perplexity chunking are available through
`CosineSimilarityChunker(threshold=...)` and
`PerplexityChunker(threshold=...)`. Their thresholds depend on the backend and
corpus and should be selected through evaluation rather than assumed defaults.

## Read-through and EOS

Embeddings are taken from the hidden state at an explicitly appended EOS token.
Chunk states are snapshots after that EOS. In `full` mode, chunks are encoded in
document order and each EOS is evaluated on a cache fork; the rolling cache
continues from before the EOS. In `partial` mode, each chunk starts with a
fresh cache and sees only its own text.

Full-readthrough chunk states are cumulative. Merging retrieved states can
therefore repeat shared prefix context, and state pooling is an experimental
strategy rather than an equivalent to processing the text once.
The `affine` merge converts lower HNSW distances to larger query-relative
weights with inverse min-max normalization, then forms a weighted sum whose
weights total one. Equal distances receive uniform weights.

## Persistence and timings

Call `save(directory)` explicitly to persist the HNSW index, source documents,
chunk metadata, and configuration. No index files are written into the package
by default. Recurrent states are not persisted: they are re-encoded for
retrieved chunks on each query.

Query results include separate query-embedding, retrieval, state-encoding,
state-merging, and generation timings. `estimated_total_with_persisted_states_seconds`
subtracts measured state-encoding time from the query total; it is a
counterfactual estimate and excludes state loading and storage overhead.

## Tests

The package tests use fake backends and indexes:

```sh
PYTHONPATH=ssm-rag python -m unittest discover -s ssm-rag/tests -v
```

Running the FalconMamba backend and a real HNSW index additionally requires the
dependencies and hardware needed by those libraries.

The multi-dataset evaluation harness and offline BLEU/ROUGE/BERTScore metrics
live separately in `ssm-rag/benchmarks/`.

The existing notebooks that instantiate `RAG(model_id=..., tokenizer_id=...)`
are legacy Mamba3 experiments and have not been migrated to this state-capable
API. FalconMamba cache APIs are version-sensitive; run a CUDA-backed smoke test
with the intended Transformers version before relying on model-level results.
