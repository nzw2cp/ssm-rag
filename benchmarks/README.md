# Evaluation and benchmark harness

This folder is intentionally separate from `ssmrag` runtime logic. It provides
dataset adapters, offline metric scoring, and repeated inference/performance
measurement. The harness writes JSONL, manifests, and summaries only to the
caller-selected output directory.

## Dataset adapters

`two_wiki(records)` and `hotpot_qa(records)` convert Hugging Face-style records
to a common `EvaluationDataset` with a deduplicated document corpus, answer
references, and relevant source titles. Pass `evaluation_records` separately
to build the retrieval corpus from a full split while scoring a smaller
development sample. For other datasets, map records to the canonical fields
(`id`, `question`, `references`, `relevant_sources`) and call `from_records`, or
add a small adapter.

## Run and score a suite

```python
from datasets import load_dataset

from benchmarks.datasets import two_wiki
from benchmarks.metrics import MetricScorer
from benchmarks.runner import run_suite, score_jsonl
from ssmrag import FalconMambaBackend, FixedTokenChunker, RAG

full_split = load_dataset("framolfese/2WikiMultihopQA", split="validation")
evaluation_sample = full_split.shuffle(seed=42).select(range(100))
dataset = two_wiki(full_split, evaluation_records=evaluation_sample)

def make_system():
    backend = FalconMambaBackend(revision="PINNED_MODEL_REVISION")
    return RAG(
        backend,
        chunker=FixedTokenChunker(max_tokens=512, overlap=0.1),
        readthrough="partial",
        merge_method="affine",
    )

prediction_files = run_suite(
    [dataset],
    {"falcon-partial-affine": make_system},
    output_directory="/path/outside/the/source/tree/results",
    k=3,
    max_new_tokens=100,
    warmup_queries=2,
    repetitions=3,
)

scorer = MetricScorer(
    (
        "exact_match",
        "token_f1",
        "bleu",
        "rouge1",
        "rouge2",
        "rougeL",
        "bertscore_precision",
        "bertscore_recall",
        "bertscore_f1",
    ),
    bertscore_model_type="microsoft/deberta-xlarge-mnli",
)
for prediction_file in prediction_files:
    score_jsonl(
        prediction_file,
        prediction_file.with_name(
            prediction_file.stem + "-scored.jsonl"
        ),
        scorer,
    )
```

For several datasets and system variants, pass them to `run_suite`. A factory is
used so each system gets a fresh index for each dataset. To compare chunkers,
read-through modes, or merge methods, give each configuration a distinct system
name and factory. Keep the model revision, data split, prompts, generation
settings, HNSW settings, and decoding behavior fixed when comparing one factor.

The runner records predictions, references, retrieved sources/distances,
per-stage timings from `RAG.query`, wall time, and CUDA peak allocated/reserved
memory when the backend exposes CUDA telemetry. It runs warmups outside the
recorded rows. Metric scoring is a separate pass so BERTScore’s model loading
and memory use do not contaminate query measurements.

BLEU is recorded as sentence BLEU (SacreBLEU's 0-100 scale); ROUGE and
BERTScore are 0-1. Summaries report means for quality/retrieval scores and
median/p95 wall latency. Retrieval Recall@k, nDCG@k, and MRR use the dataset's
relevant source titles. Examples without relevant sources have null retrieval
scores.

Run the fast, dependency-light tests from the repository root:

```sh
PYTHONPATH=ssm-rag python -m unittest discover -s ssm-rag/tests -v
```

Install optional scoring packages with `pip install -r
ssm-rag/requirements-evaluation.txt`. BERTScore also needs the selected model
weights and may download them on first use. Model/HNSW integration benchmarks
require the corresponding GPU and runtime dependencies.
