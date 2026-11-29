from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from platform import python_version
from typing import Any, Callable, Mapping, Protocol, Sequence

from benchmarks.datasets import EvaluationDataset
from benchmarks.metrics import MetricScorer, score_records, summarize


class BenchmarkSystem(Protocol):
    def ingest(self, documents: Mapping[str, str]) -> None: ...

    def query(
        self, question: str, *, k: int, max_new_tokens: int
    ) -> Mapping[str, Any]: ...


SystemFactory = Callable[[], BenchmarkSystem]


class CudaPeakMemoryProbe:
    @staticmethod
    def _runtime(system: Any):
        backend = getattr(system, "backend", None)
        torch = getattr(backend, "_torch", None)
        if torch is None or not torch.cuda.is_available():
            return None
        return torch, getattr(backend, "device", None)

    def start(self, system: Any) -> tuple[Any, Any, int, int] | None:
        runtime = self._runtime(system)
        if runtime is None:
            return None
        torch, device = runtime
        torch.cuda.synchronize(device)
        allocated = int(torch.cuda.memory_allocated(device))
        reserved = int(torch.cuda.memory_reserved(device))
        torch.cuda.reset_peak_memory_stats(device)
        return torch, device, allocated, reserved

    def stop(self, snapshot: tuple[Any, Any, int, int] | None) -> dict[str, int | None]:
        if snapshot is None:
            return {
                "gpu_baseline_allocated_bytes": None,
                "gpu_peak_allocated_bytes": None,
                "gpu_peak_allocated_delta_bytes": None,
                "gpu_baseline_reserved_bytes": None,
                "gpu_peak_reserved_bytes": None,
                "gpu_peak_reserved_delta_bytes": None,
            }
        torch, device, baseline_allocated, baseline_reserved = snapshot
        torch.cuda.synchronize(device)
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
        return {
            "gpu_baseline_allocated_bytes": baseline_allocated,
            "gpu_peak_allocated_bytes": peak_allocated,
            "gpu_peak_allocated_delta_bytes": max(
                0, peak_allocated - baseline_allocated
            ),
            "gpu_baseline_reserved_bytes": baseline_reserved,
            "gpu_peak_reserved_bytes": peak_reserved,
            "gpu_peak_reserved_delta_bytes": max(
                0, peak_reserved - baseline_reserved
            ),
        }


def _synchronize(system: Any) -> None:
    backend = getattr(system, "backend", None)
    synchronize = getattr(backend, "synchronize", None)
    if synchronize is not None:
        synchronize()


def _system_config(system: Any) -> dict[str, Any]:
    backend = getattr(system, "backend", None)
    chunker = getattr(system, "chunker", None)
    config: dict[str, Any] = {
        "backend_fingerprint": getattr(backend, "fingerprint", None),
        "readthrough": getattr(system, "readthrough", None),
        "merge_method": getattr(system, "merge_method", None),
        "space": getattr(system, "space", None),
        "dim": getattr(system, "dim", None),
        "chunker": chunker.config() if chunker is not None else None,
    }
    return config


def _safe_name(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")
    if not sanitized:
        raise ValueError("Dataset and system names must contain a safe character")
    return sanitized


def _environment_versions() -> dict[str, str | None]:
    packages = (
        "torch",
        "transformers",
        "numpy",
        "hnswlib",
        "sacrebleu",
        "rouge-score",
        "bert-score",
    )
    versions: dict[str, str | None] = {"python": python_version()}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _warm_up(
    system: BenchmarkSystem,
    dataset: EvaluationDataset,
    count: int,
    k: int,
    max_new_tokens: int,
) -> None:
    if count <= 0:
        return
    examples = dataset.examples
    for index in range(count):
        example = examples[index % len(examples)]
        system.query(
            example.question,
            k=k,
            max_new_tokens=max_new_tokens,
        )
    _synchronize(system)


def run_suite(
    datasets: Sequence[EvaluationDataset],
    systems: Mapping[str, SystemFactory],
    output_directory: str | Path,
    *,
    k: int = 3,
    max_new_tokens: int = 100,
    warmup_queries: int = 1,
    repetitions: int = 1,
    memory_probe: CudaPeakMemoryProbe | None = None,
) -> list[Path]:
    if not datasets or not systems:
        raise ValueError("At least one dataset and one system are required")
    if k <= 0 or max_new_tokens <= 0 or warmup_queries < 0 or repetitions <= 0:
        raise ValueError("Invalid benchmark run parameters")

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    probe = memory_probe or CudaPeakMemoryProbe()
    result_paths: list[Path] = []
    used_paths: set[Path] = set()

    for dataset in datasets:
        for system_name, factory in systems.items():
            initialization_started = time.perf_counter()
            system = factory()
            _synchronize(system)
            initialization_seconds = time.perf_counter() - initialization_started
            ingest_started = time.perf_counter()
            system.ingest(dataset.corpus)
            _synchronize(system)
            ingestion_seconds = time.perf_counter() - ingest_started

            _warm_up(system, dataset, warmup_queries, k, max_new_tokens)

            stem = (
                f"{_safe_name(dataset.name)}-{_safe_name(dataset.split)}"
                f"--{_safe_name(system_name)}"
            )
            result_path = output_directory / f"{stem}.jsonl"
            manifest_path = output_directory / f"{stem}.manifest.json"
            if result_path in used_paths:
                raise ValueError(f"Dataset/system names produce duplicate path: {stem}")
            used_paths.add(result_path)

            manifest = {
                "schema_version": 1,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "dataset": dataset.name,
                "split": dataset.split,
                "dataset_metadata": dict(dataset.metadata),
                "environment": _environment_versions(),
                "system": system_name,
                "system_config": _system_config(system),
                "initialization_seconds": initialization_seconds,
                "ingestion_seconds": ingestion_seconds,
                "query_count": len(dataset.examples),
                "warmup_queries": warmup_queries,
                "repetitions": repetitions,
                "k": k,
                "max_new_tokens": max_new_tokens,
                "timing_note": (
                    "Per-query wall time is measured separately from model-reported "
                    "stage timings. GPU memory is null when CUDA telemetry is unavailable."
                ),
            }
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            with result_path.open("w", encoding="utf-8") as output_file:
                for example in dataset.examples:
                    for repeat in range(repetitions):
                        memory_snapshot = probe.start(system)
                        _synchronize(system)
                        query_started = time.perf_counter()
                        result = system.query(
                            example.question,
                            k=k,
                            max_new_tokens=max_new_tokens,
                        )
                        _synchronize(system)
                        wall_seconds = time.perf_counter() - query_started
                        memory = probe.stop(memory_snapshot)

                        row = {
                            "dataset": dataset.name,
                            "split": dataset.split,
                            "system": system_name,
                            "example_id": example.id,
                            "repeat": repeat,
                            "question": example.question,
                            "references": list(example.references),
                            "relevant_sources": list(example.relevant_sources),
                            "prediction": str(result["answer"]),
                            "retrieved": list(result.get("retrieved", ())),
                            "stage_timings": dict(result.get("timings", {})),
                            "wall_seconds": wall_seconds,
                            **memory,
                            "metadata": dict(example.metadata),
                        }
                        output_file.write(
                            json.dumps(row, ensure_ascii=False) + "\n"
                        )
                output_file.flush()

            result_paths.append(result_path)
    return result_paths


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSONL at line {line_number}") from error
    return rows


def write_jsonl(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    return destination


def score_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    scorer: MetricScorer,
    *,
    retrieval_cutoffs: Sequence[int] = (1, 3, 5),
) -> tuple[Path, Path]:
    records = read_jsonl(input_path)
    if not records:
        raise ValueError("Prediction JSONL contains no records")
    scored = score_records(
        records,
        scorer,
        retrieval_cutoffs=retrieval_cutoffs,
    )
    output = write_jsonl(output_path, scored)
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(
            {
            "metric_config": scorer.config(),
            "result_count": len(scored),
            "summary": summarize(scored),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return output, summary_path
