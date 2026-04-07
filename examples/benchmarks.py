from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BenchmarkSpec:
    benchmark_id: str
    label: str
    description: str
    default_selected: bool = True


REGISTERED_BENCHMARKS: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec(
        benchmark_id="rolebench",
        label="RoleBench",
        description="RoleBench with both shipped English generalization variants.",
        default_selected=False,
    ),
    BenchmarkSpec(
        benchmark_id="aime_2025",
        label="AIME 2025",
        description="MathArena AIME 2025 short-answer math benchmark.",
    ),
    BenchmarkSpec(
        benchmark_id="aime_2026",
        label="AIME 2026",
        description="MathArena AIME 2026 short-answer math benchmark.",
    ),
    BenchmarkSpec(
        benchmark_id="hmmt_feb_2025",
        label="HMMT Feb 2025",
        description="MathArena HMMT February 2025 short-answer math benchmark.",
        default_selected=False,
    ),
    BenchmarkSpec(
        benchmark_id="hmmt_nov_2025",
        label="HMMT Nov 2025",
        description="MathArena HMMT November 2025 short-answer math benchmark.",
        default_selected=False,
    ),
    BenchmarkSpec(
        benchmark_id="gpqa_diamond",
        label="GPQA Diamond",
        description="GPQA Diamond multiple-choice science benchmark.",
        default_selected=False,
    ),
    BenchmarkSpec(
        benchmark_id="mmlu_pro",
        label="MMLU Pro",
        description="MMLU Pro multiple-choice knowledge benchmark.",
        default_selected=False,
    ),
    BenchmarkSpec(
        benchmark_id="humaneval_plus",
        label="HumanEval+",
        description="EvalPlus HumanEval+ code-generation benchmark.",
        default_selected=False,
    ),
    BenchmarkSpec(
        benchmark_id="livecodebench",
        label="LiveCodeBench",
        description="LiveCodeBench code-generation benchmark on release_v6.",
        default_selected=False,
    ),
)

REGISTERED_BENCHMARKS_BY_ID = {
    spec.benchmark_id: spec for spec in REGISTERED_BENCHMARKS
}

DEFAULT_BENCHMARK_IDS = tuple(
    spec.benchmark_id for spec in REGISTERED_BENCHMARKS if spec.default_selected
)


def iter_registered_benchmarks() -> tuple[BenchmarkSpec, ...]:
    return REGISTERED_BENCHMARKS


def normalize_benchmark_ids(
    benchmark_ids: list[str] | tuple[str, ...],
) -> tuple[str, ...]:
    normalized: list[str] = []
    seen: set[str] = set()
    for benchmark_id in benchmark_ids:
        cleaned = benchmark_id.strip()
        if not cleaned or cleaned in seen:
            continue
        normalized.append(cleaned)
        seen.add(cleaned)
    if not normalized:
        raise ValueError("At least one benchmark must be selected.")
    return tuple(normalized)


def describe_benchmark(benchmark_id: str) -> str:
    spec = REGISTERED_BENCHMARKS_BY_ID.get(benchmark_id)
    if spec is not None:
        return f"{spec.label}: {spec.description}"
    return benchmark_id
