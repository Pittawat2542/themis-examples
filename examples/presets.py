from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PresetBenchmark:
    benchmark_id: str
    case_limit: int | None = None


@dataclass(frozen=True, slots=True)
class ExperimentPreset:
    preset_id: str
    label: str
    description: str
    benchmarks: tuple[PresetBenchmark, ...]
    model_id: str
    base_url: str
    api_mode: str
    api_key: str = "EMPTY"
    sandbox_fusion_url: str | None = "http://localhost:8080"
    notes: tuple[str, ...] = ()

    @property
    def benchmark_ids(self) -> tuple[str, ...]:
        return tuple(benchmark.benchmark_id for benchmark in self.benchmarks)

    @property
    def benchmark_case_limits(self) -> dict[str, int]:
        return {
            benchmark.benchmark_id: benchmark.case_limit
            for benchmark in self.benchmarks
            if benchmark.case_limit is not None
        }


LOCAL_GEMMA_SUITE_PRESET_ID = "local_gemma_suite"


EXPERIMENT_PRESETS: tuple[ExperimentPreset, ...] = (
    ExperimentPreset(
        preset_id=LOCAL_GEMMA_SUITE_PRESET_ID,
        label="Local Gemma Benchmark Suite",
        description=(
            "Runs the requested local OpenAI-compatible Gemma suite across "
            "RoleBench, AIME, HMMT, MCQ, and code benchmarks."
        ),
        benchmarks=(
            PresetBenchmark("rolebench"),
            PresetBenchmark("aime_2025"),
            PresetBenchmark("aime_2026"),
            PresetBenchmark("hmmt_nov_2025"),
            PresetBenchmark("gpqa_diamond", case_limit=500),
            PresetBenchmark("mmlu_pro", case_limit=500),
            PresetBenchmark("humaneval_plus"),
            PresetBenchmark("livecodebench"),
        ),
        model_id="google/gemma-4-26b-a4b",
        base_url="http://127.0.0.1:1234/v1",
        api_mode="responses",
        sandbox_fusion_url="http://localhost:8080",
    ),
)

EXPERIMENT_PRESETS_BY_ID = {
    preset.preset_id: preset for preset in EXPERIMENT_PRESETS
}


def iter_experiment_presets() -> tuple[ExperimentPreset, ...]:
    return EXPERIMENT_PRESETS


def get_experiment_preset(preset_id: str) -> ExperimentPreset:
    try:
        return EXPERIMENT_PRESETS_BY_ID[preset_id]
    except KeyError as exc:
        raise ValueError(f"Unknown experiment preset: {preset_id}") from exc
