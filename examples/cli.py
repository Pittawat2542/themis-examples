from __future__ import annotations

from collections.abc import Iterable
import sys
from typing import Annotated, Literal

from cyclopts import App, Parameter

from .benchmarks import (
    DEFAULT_BENCHMARK_IDS,
    describe_benchmark,
    iter_registered_benchmarks,
    normalize_benchmark_ids,
)
from .prompting import (
    DEFAULT_PROMPT_METHOD_ID,
    get_prompt_method,
    iter_prompt_methods,
)
from .presets import get_experiment_preset, iter_experiment_presets
from .runner import (
    API_MODES,
    DEFAULT_API_KEY,
    DEFAULT_API_MODE,
    DEFAULT_BASE_URL,
    DEFAULT_COMPLETION_TOKENS_PER_CASE,
    DEFAULT_MAX_CONCURRENT_TASKS,
    DEFAULT_MODEL_ID,
    DEFAULT_PROGRESS_LOG_EVERY,
    DEFAULT_STORE_PATH,
    EstimateOptions,
    EXISTING_RUN_POLICIES,
    RUN_STAGES,
    RunOptions,
    SharedOptions,
    compile_benchmarks,
    estimate_benchmarks,
    render_compile_report,
    render_estimate_report,
    render_run_report,
    run_benchmarks,
)

DEFAULT_PRESET_KIND = "presets"

ApiMode = Literal["responses", "chat_completions"]
RunStage = Literal["generate", "reduce", "parse", "score", "judge"]
ExistingRunPolicy = Literal["auto", "error", "rerun"]
ListKind = Literal["benchmarks", "prompt-methods", "presets"]

PresetArg = Annotated[
    str | None,
    Parameter(
        env_var="EXAMPLES_PRESET",
        help=(
            "Apply a curated experiment preset. If --benchmarks stays at its "
            "default value, the preset benchmark mix replaces it."
        ),
    ),
]
BenchmarksArg = Annotated[
    tuple[str, ...],
    Parameter(
        help=(
            "Catalog benchmark ids to load. Defaults to the curated AIME set in this repo."
        )
    ),
]
ModelIdArg = Annotated[
    str,
    Parameter(env_var="EXAMPLES_MODEL_ID", help="Model id to send to the endpoint."),
]
BaseUrlArg = Annotated[
    str,
    Parameter(
        env_var="EXAMPLES_BASE_URL",
        help="Base URL for the OpenAI-compatible endpoint.",
    ),
]
ApiKeyArg = Annotated[
    str,
    Parameter(
        env_var="EXAMPLES_API_KEY",
        help="API key for the endpoint. Local servers often accept a dummy value.",
    ),
]
ApiModeArg = Annotated[
    ApiMode,
    Parameter(
        env_var="EXAMPLES_API_MODE",
        help=(
            "Transport mode for the OpenAI-compatible server. "
            "responses is the default because it tends to return clean output_text."
        ),
    ),
]
StorePathArg = Annotated[
    str,
    Parameter(help="Sqlite path for persisted Themis runs."),
]
PromptMethodArg = Annotated[
    str,
    Parameter(
        env_var="EXAMPLES_PROMPT_METHOD",
        help="Prompt preset to use when no custom instructions override is provided.",
    ),
]
InstructionsArg = Annotated[
    str | None,
    Parameter(
        env_var="EXAMPLES_INSTRUCTIONS",
        help="Custom system instructions. Overrides --prompt-method when set.",
    ),
]
SandboxFusionUrlArg = Annotated[
    str | None,
    Parameter(
        env_var="EXAMPLES_SANDBOX_FUSION_URL",
        help=(
            "Sandbox Fusion base URL for code-execution benchmarks. "
            "Defaults to the preset value when a preset supplies one."
        ),
    ),
]

app = App(
    name="examples",
    help="Examples benchmark runner for catalog-backed Themis evaluations.",
    help_on_error=True,
)


@app.command
def compile(
    preset: PresetArg = None,
    benchmarks: BenchmarksArg = DEFAULT_BENCHMARK_IDS,
    model_id: ModelIdArg = DEFAULT_MODEL_ID,
    base_url: BaseUrlArg = DEFAULT_BASE_URL,
    api_key: ApiKeyArg = DEFAULT_API_KEY,
    api_mode: ApiModeArg = DEFAULT_API_MODE,
    store_path: StorePathArg = str(DEFAULT_STORE_PATH),
    prompt_method: PromptMethodArg = DEFAULT_PROMPT_METHOD_ID,
    instructions: InstructionsArg = None,
    sandbox_fusion_url: SandboxFusionUrlArg = None,
) -> str:
    """Compile benchmark experiments without downloading datasets or calling the model."""

    options = build_shared_options(
        preset_id=preset,
        benchmarks=benchmarks,
        model_id=model_id,
        base_url=base_url,
        api_key=api_key,
        api_mode=api_mode,
        store_path=store_path,
        prompt_method=prompt_method,
        instructions=instructions,
        sandbox_fusion_url=sandbox_fusion_url,
    )
    return render_compile_report(compile_benchmarks(options))


@app.command
def run(
    preset: PresetArg = None,
    benchmarks: BenchmarksArg = DEFAULT_BENCHMARK_IDS,
    model_id: ModelIdArg = DEFAULT_MODEL_ID,
    base_url: BaseUrlArg = DEFAULT_BASE_URL,
    api_key: ApiKeyArg = DEFAULT_API_KEY,
    api_mode: ApiModeArg = DEFAULT_API_MODE,
    store_path: StorePathArg = str(DEFAULT_STORE_PATH),
    prompt_method: PromptMethodArg = DEFAULT_PROMPT_METHOD_ID,
    instructions: InstructionsArg = None,
    sandbox_fusion_url: SandboxFusionUrlArg = None,
    limit: Annotated[
        int | None,
        Parameter(help="Limit each benchmark to the first N cases for a quick local run."),
    ] = None,
    max_concurrent_tasks: Annotated[
        int,
        Parameter(
            env_var="EXAMPLES_MAX_CONCURRENT_TASKS",
            help="Themis runtime concurrency for total in-flight work.",
        ),
    ] = DEFAULT_MAX_CONCURRENT_TASKS,
    provider_concurrency: Annotated[
        int | None,
        Parameter(
            help="Per-provider concurrency override. Defaults to --max-concurrent-tasks."
        ),
    ] = None,
    existing_run_policy: Annotated[
        ExistingRunPolicy,
        Parameter(help="How Themis should handle an already-seen compiled run id."),
    ] = "auto",
    until_stage: Annotated[
        RunStage,
        Parameter(
            help="Stop the run after a specific stage if you want partial execution."
        ),
    ] = "judge",
    progress_log_every: Annotated[
        int,
        Parameter(help="Print a progress line every N newly finished cases."),
    ] = DEFAULT_PROGRESS_LOG_EVERY,
) -> str:
    """Materialize datasets and execute the configured experiments."""

    shared = build_shared_options(
        preset_id=preset,
        benchmarks=benchmarks,
        model_id=model_id,
        base_url=base_url,
        api_key=api_key,
        api_mode=api_mode,
        store_path=store_path,
        prompt_method=prompt_method,
        instructions=instructions,
        sandbox_fusion_url=sandbox_fusion_url,
    )
    options = RunOptions(
        benchmark_ids=shared.benchmark_ids,
        model_id=shared.model_id,
        base_url=shared.base_url,
        api_key=shared.api_key,
        api_mode=shared.api_mode,
        store_path=shared.store_path,
        prompt_method_id=shared.prompt_method_id,
        instructions_override=shared.instructions_override,
        benchmark_case_limits=shared.benchmark_case_limits,
        sandbox_fusion_url=shared.sandbox_fusion_url,
        limit=limit,
        max_concurrent_tasks=max_concurrent_tasks,
        provider_concurrency=provider_concurrency,
        existing_run_policy=existing_run_policy,
        until_stage=until_stage,
        progress_log_every=progress_log_every,
    )
    return render_run_report(run_benchmarks(options))


@app.command
def estimate(
    preset: PresetArg = None,
    benchmarks: BenchmarksArg = DEFAULT_BENCHMARK_IDS,
    model_id: ModelIdArg = DEFAULT_MODEL_ID,
    base_url: BaseUrlArg = DEFAULT_BASE_URL,
    api_key: ApiKeyArg = DEFAULT_API_KEY,
    api_mode: ApiModeArg = DEFAULT_API_MODE,
    store_path: StorePathArg = str(DEFAULT_STORE_PATH),
    prompt_method: PromptMethodArg = DEFAULT_PROMPT_METHOD_ID,
    instructions: InstructionsArg = None,
    sandbox_fusion_url: SandboxFusionUrlArg = None,
    limit: Annotated[
        int | None,
        Parameter(help="Limit each benchmark to the first N cases for a quick estimate."),
    ] = None,
    completion_tokens_per_case: Annotated[
        int,
        Parameter(help="Estimated completion tokens to budget per generated candidate."),
    ] = DEFAULT_COMPLETION_TOKENS_PER_CASE,
) -> str:
    """Estimate prompt and completion token volume for the selected benchmarks."""

    shared = build_shared_options(
        preset_id=preset,
        benchmarks=benchmarks,
        model_id=model_id,
        base_url=base_url,
        api_key=api_key,
        api_mode=api_mode,
        store_path=store_path,
        prompt_method=prompt_method,
        instructions=instructions,
        sandbox_fusion_url=sandbox_fusion_url,
    )
    options = EstimateOptions(
        benchmark_ids=shared.benchmark_ids,
        model_id=shared.model_id,
        base_url=shared.base_url,
        api_key=shared.api_key,
        api_mode=shared.api_mode,
        store_path=shared.store_path,
        prompt_method_id=shared.prompt_method_id,
        instructions_override=shared.instructions_override,
        benchmark_case_limits=shared.benchmark_case_limits,
        sandbox_fusion_url=shared.sandbox_fusion_url,
        limit=limit,
        completion_tokens_per_case=completion_tokens_per_case,
    )
    return render_estimate_report(estimate_benchmarks(options))


@app.command(name="list")
def list_catalog(
    kind: Annotated[
        ListKind,
        Parameter(help="Which catalog surface to list."),
    ] = "benchmarks",
) -> str:
    """List curated benchmarks, prompt methods, or presets."""

    return render_catalog_list(kind)


def main(argv: list[str] | None = None) -> int:
    tokens = list(sys.argv[1:] if argv is None else argv)
    if not tokens:
        tokens = ["--help"]

    try:
        result = app(
            tokens,
            exit_on_error=False,
            print_error=True,
            help_on_error=True,
            result_action="return_value",
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if isinstance(result, str):
        print(result)
        return 0
    if isinstance(result, int):
        return result
    return 0


def build_shared_options(
    *,
    preset_id: str | None,
    benchmarks: Iterable[str],
    model_id: str,
    base_url: str,
    api_key: str,
    api_mode: ApiMode,
    store_path: str,
    prompt_method: str,
    instructions: str | None,
    sandbox_fusion_url: str | None,
) -> SharedOptions:
    preset = get_experiment_preset(preset_id) if preset_id else None
    benchmark_ids = normalize_benchmark_ids(
        list(resolve_benchmark_ids(tuple(benchmarks), preset))
    )
    return SharedOptions(
        benchmark_ids=benchmark_ids,
        model_id=resolve_preset_value(
            model_id, DEFAULT_MODEL_ID, None if preset is None else preset.model_id
        ),
        base_url=resolve_preset_value(
            base_url, DEFAULT_BASE_URL, None if preset is None else preset.base_url
        ),
        api_key=resolve_preset_value(
            api_key, DEFAULT_API_KEY, None if preset is None else preset.api_key
        ),
        api_mode=resolve_preset_value(
            api_mode, DEFAULT_API_MODE, None if preset is None else preset.api_mode
        ),
        store_path=store_path,
        prompt_method_id=prompt_method,
        instructions_override=instructions,
        benchmark_case_limits=resolve_case_limits(benchmark_ids, preset),
        sandbox_fusion_url=resolve_preset_value(
            sandbox_fusion_url,
            None,
            None if preset is None else preset.sandbox_fusion_url,
        ),
    )


def render_catalog_list(kind: ListKind) -> str:
    if kind == DEFAULT_PRESET_KIND:
        lines = []
        for preset in iter_experiment_presets():
            lines.append(f"{preset.preset_id}: {preset.label}")
            lines.append(f"  {preset.description}")
            lines.append(f"  benchmarks: {', '.join(preset.benchmark_ids)}")
            lines.append(
                f"  endpoint: {preset.base_url} | model: {preset.model_id} | api_mode: {preset.api_mode}"
            )
            if preset.notes:
                for note in preset.notes:
                    lines.append(f"  note: {note}")
        return "\n".join(lines)

    if kind == "prompt-methods":
        lines = []
        for method in iter_prompt_methods():
            lines.append(f"{method.method_id}: {method.label}")
            lines.append(f"  {method.description}")
        return "\n".join(lines)

    lines = []
    for spec in iter_registered_benchmarks():
        lines.append(f"{spec.benchmark_id}: {spec.label}")
        lines.append(f"  {describe_benchmark(spec.benchmark_id)}")
    lines.append("")
    lines.append(
        f"default prompt method: {get_prompt_method(DEFAULT_PROMPT_METHOD_ID).label}"
    )
    return "\n".join(lines)


def resolve_benchmark_ids(
    benchmarks: tuple[str, ...], preset
) -> tuple[str, ...]:
    if preset is None:
        return benchmarks
    if list(benchmarks) == list(DEFAULT_BENCHMARK_IDS):
        return preset.benchmark_ids
    return benchmarks


def resolve_case_limits(benchmark_ids: tuple[str, ...], preset) -> dict[str, int]:
    if preset is None:
        return {}
    case_limits = preset.benchmark_case_limits
    return {
        benchmark_id: case_limits[benchmark_id]
        for benchmark_id in benchmark_ids
        if benchmark_id in case_limits
    }


def resolve_preset_value(current_value, default_value, preset_value):
    if preset_value is None:
        return current_value
    if current_value == default_value:
        return preset_value
    return current_value
