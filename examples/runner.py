from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import os
from pathlib import Path
from statistics import mean
import time

from themis import RuntimeConfig
from themis.adapters import openai, vllm
from themis.catalog import load
from themis.core.config import StorageConfig
from themis.core.events import RunEvent
from themis.core.models import Dataset

from .prompting import resolve_instructions
from .tokens import estimate_text_tokens, normalize_prompt_text

DEFAULT_MODEL_ID = "google/gemma-4-26b-a4b"
DEFAULT_BASE_URL = "http://127.0.0.1:1234/v1"
DEFAULT_API_MODE = "responses"
DEFAULT_API_KEY = "EMPTY"
DEFAULT_STORE_PATH = Path("runs/themis.sqlite3")
DEFAULT_MAX_CONCURRENT_TASKS = 4
DEFAULT_PROGRESS_LOG_EVERY = 1
DEFAULT_COMPLETION_TOKENS_PER_CASE = 32

API_MODES = ("responses", "chat_completions")
RUN_STAGES = ("generate", "reduce", "parse", "score", "judge")
EXISTING_RUN_POLICIES = ("auto", "error", "rerun")


@dataclass(frozen=True, slots=True)
class SharedOptions:
    benchmark_ids: tuple[str, ...]
    model_id: str
    base_url: str
    api_key: str
    api_mode: str
    store_path: str
    prompt_method_id: str
    instructions_override: str | None = None
    benchmark_case_limits: dict[str, int] = field(default_factory=dict)
    sandbox_fusion_url: str | None = None

    @property
    def instructions(self) -> str | None:
        return resolve_instructions(self.prompt_method_id, self.instructions_override)

    @property
    def provider_label(self) -> str:
        return f"{self.base_url} [{self.api_mode}]"


@dataclass(frozen=True, slots=True)
class RunOptions(SharedOptions):
    limit: int | None = None
    max_concurrent_tasks: int = DEFAULT_MAX_CONCURRENT_TASKS
    provider_concurrency: int | None = None
    existing_run_policy: str = "auto"
    until_stage: str = "judge"
    progress_log_every: int = DEFAULT_PROGRESS_LOG_EVERY


@dataclass(frozen=True, slots=True)
class EstimateOptions(SharedOptions):
    limit: int | None = None
    completion_tokens_per_case: int = DEFAULT_COMPLETION_TOKENS_PER_CASE


@dataclass(frozen=True, slots=True)
class ProgressUpdate:
    benchmark_id: str
    message: str
    kind: str = "info"
    finished_cases: int | None = None
    total_cases: int | None = None
    completed_cases: int | None = None
    failed_cases: int | None = None


@dataclass(frozen=True, slots=True)
class CompileSummary:
    benchmark_id: str
    catalog_id: str
    run_id: str
    dataset_id: str
    split: str
    parser_ids: tuple[str, ...]
    metric_ids: tuple[str, ...]
    provider_label: str


@dataclass(frozen=True, slots=True)
class RunSummary:
    benchmark_id: str
    catalog_id: str
    run_id: str
    status: str
    dataset_id: str
    total_cases: int
    completed_cases: int
    failed_cases: int
    metric_means: dict[str, float]


@dataclass(frozen=True, slots=True)
class RunSessionSummary:
    benchmarks: tuple[RunSummary, ...]
    store_path: Path


@dataclass(frozen=True, slots=True)
class EstimateSummary:
    benchmark_id: str
    catalog_id: str
    dataset_id: str
    total_cases: int
    candidates_per_case: int
    system_prompt_tokens: int
    prompt_tokens_per_case_mean: float
    total_prompt_tokens: int
    estimated_completion_tokens: int
    estimated_total_tokens: int


@dataclass(frozen=True, slots=True)
class EstimateSessionSummary:
    benchmarks: tuple[EstimateSummary, ...]
    completion_tokens_per_case: int
    tokenizer_name: str


ProgressCallback = Callable[[ProgressUpdate], None]


def build_generator(options: SharedOptions):
    if options.api_mode == "responses":
        return openai(
            options.model_id,
            base_url=options.base_url,
            api_key=options.api_key,
            instructions=options.instructions,
        )

    return vllm(
        options.model_id,
        base_url=options.base_url,
        api_key=options.api_key,
        api_mode=options.api_mode,
    )


def build_storage(path: str) -> StorageConfig:
    store_path = Path(path)
    store_path.parent.mkdir(parents=True, exist_ok=True)
    return StorageConfig(store="sqlite", parameters={"path": str(store_path)})


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class ProgressSubscriber:
    def __init__(
        self,
        *,
        benchmark_id: str,
        total_cases: int,
        until_stage: str,
        metric_ids: tuple[str, ...],
        expected_candidates_per_case: int,
        log_every: int,
        emit: ProgressCallback | None,
    ) -> None:
        self.benchmark_id = benchmark_id
        self.total_cases = total_cases
        self.until_stage = until_stage
        self.metric_ids = metric_ids
        self.expected_candidates_per_case = max(1, expected_candidates_per_case)
        self.log_every = max(1, log_every)
        self.emit = emit
        self.started_at = time.monotonic()
        self.case_started_at: dict[str, float] = {}
        self.generation_counts: dict[str, int] = {}
        self.metric_counts: dict[str, set[str]] = {}
        self.completed_cases: set[str] = set()
        self.failed_cases: set[str] = set()
        self.launched_cases: set[str] = set()
        self.active_generation_requests = 0
        self.last_logged_finished_cases = 0

    def before_generate(self, case, ctx) -> None:
        del ctx
        if case.case_id not in self.case_started_at:
            self.case_started_at[case.case_id] = time.monotonic()
        self.active_generation_requests += 1
        if case.case_id not in self.launched_cases:
            self.launched_cases.add(case.case_id)
            self._emit(
                (
                    f"launch: case {case.case_id} | "
                    f"launched {len(self.launched_cases)}/{self.total_cases} | "
                    f"in flight {self.active_generation_requests}"
                )
            )

    def after_generate(self, result, ctx) -> None:
        del result
        del ctx
        self.active_generation_requests = max(0, self.active_generation_requests - 1)

    def on_event(self, event: RunEvent) -> None:
        case_id = getattr(event, "case_id", None)
        event_type = event.event_type

        if event_type == "generation_failed":
            self.active_generation_requests = max(
                0, self.active_generation_requests - 1
            )
            self._mark_case_failed(case_id, f"generation failed: {event.error_message}")
            return

        if event_type == "reduction_failed":
            self._mark_case_failed(case_id, f"reduction failed: {event.error_message}")
            return

        if event_type == "parse_failed":
            self._mark_case_failed(case_id, f"parse failed: {event.error_message}")
            return

        if event_type == "score_failed":
            self._mark_case_failed(case_id, f"score failed for {event.metric_id}")
            return

        if event_type == "evaluation_failed":
            self._mark_case_failed(case_id, f"evaluation failed for {event.metric_id}")
            return

        if event_type == "generation_completed":
            self.generation_counts[case_id] = self.generation_counts.get(case_id, 0) + 1
            cache_label = "cache" if event.cache_hit else "live"
            self._emit(
                (
                    f"generated: case {case_id} [{cache_label}] | "
                    f"in flight {self.active_generation_requests}"
                )
            )
            if self.until_stage == "generate" and (
                self.generation_counts[case_id] >= self.expected_candidates_per_case
            ):
                self._mark_case_completed(case_id, "generation complete")
            return

        if event_type == "reduction_completed" and self.until_stage == "reduce":
            self._mark_case_completed(case_id, "reduction complete")
            return

        if event_type == "parse_completed" and self.until_stage == "parse":
            self._mark_case_completed(case_id, "parse complete")
            return

        if event_type in {"score_completed", "evaluation_completed"}:
            metric_id = getattr(event, "metric_id", None)
            if case_id not in self.metric_counts:
                self.metric_counts[case_id] = set()
            if metric_id is not None:
                self.metric_counts[case_id].add(metric_id)
            metric_target = max(1, len(self.metric_ids))
            if len(self.metric_counts[case_id]) >= metric_target:
                detail = self._format_metric_detail(event)
                self._mark_case_completed(case_id, detail)
            return

        if event_type == "run_failed":
            self._emit(
                f"run failed after {format_duration(self._elapsed())}: {event.error_message}",
                kind="error",
            )

    def _format_metric_detail(self, event: RunEvent) -> str:
        metric_id = getattr(event, "metric_id", "metric")
        score_payload = getattr(event, "score", None)
        if isinstance(score_payload, dict) and "value" in score_payload:
            return f"{metric_id}={score_payload['value']}"
        return f"{metric_id} complete"

    def _elapsed(self) -> float:
        return time.monotonic() - self.started_at

    def _case_elapsed(self, case_id: str) -> float | None:
        started = self.case_started_at.get(case_id)
        if started is None:
            return None
        return time.monotonic() - started

    def _mark_case_completed(self, case_id: str | None, detail: str) -> None:
        if case_id is None:
            return
        if case_id in self.completed_cases or case_id in self.failed_cases:
            return
        self.completed_cases.add(case_id)
        self._log_progress(case_id, "completed", detail)

    def _mark_case_failed(self, case_id: str | None, detail: str) -> None:
        if case_id is None:
            return
        if case_id in self.completed_cases or case_id in self.failed_cases:
            return
        self.failed_cases.add(case_id)
        self._log_progress(case_id, "failed", detail, kind="error")

    def _log_progress(
        self, case_id: str, status: str, detail: str, kind: str = "info"
    ) -> None:
        finished_cases = len(self.completed_cases) + len(self.failed_cases)
        should_log = (
            finished_cases == self.total_cases
            or status == "failed"
            or finished_cases - self.last_logged_finished_cases >= self.log_every
        )
        if not should_log:
            return
        self.last_logged_finished_cases = finished_cases
        elapsed = self._elapsed()
        rate = finished_cases / elapsed if elapsed > 0 else 0.0
        remaining = self.total_cases - finished_cases
        eta = (remaining / rate) if rate > 0 else None
        self._emit(
            (
                f"progress: {finished_cases}/{self.total_cases} done | "
                f"{len(self.completed_cases)} completed | {len(self.failed_cases)} failed | "
                f"elapsed {format_duration(elapsed)} | eta {format_duration(eta)} | "
                f"case {case_id} {status} in {format_duration(self._case_elapsed(case_id))} | "
                f"{detail}"
            ),
            kind=kind,
            finished_cases=finished_cases,
            total_cases=self.total_cases,
            completed_cases=len(self.completed_cases),
            failed_cases=len(self.failed_cases),
        )

    def _emit(
        self,
        message: str,
        *,
        kind: str = "info",
        finished_cases: int | None = None,
        total_cases: int | None = None,
        completed_cases: int | None = None,
        failed_cases: int | None = None,
    ) -> None:
        if self.emit is None:
            return
        self.emit(
            ProgressUpdate(
                benchmark_id=self.benchmark_id,
                message=f"[{self.benchmark_id}] {message}",
                kind=kind,
                finished_cases=finished_cases,
                total_cases=total_cases,
                completed_cases=completed_cases,
                failed_cases=failed_cases,
            )
        )


def limit_dataset(dataset: Dataset, limit: int | None) -> Dataset:
    if limit is None or limit >= len(dataset.cases):
        return dataset
    metadata = dict(dataset.metadata)
    metadata["case_limit"] = str(limit)
    return dataset.model_copy(
        update={"cases": dataset.cases[:limit], "metadata": metadata}
    )


def configure_code_execution(options: SharedOptions) -> None:
    if options.sandbox_fusion_url:
        os.environ["THEMIS_CODE_SANDBOX_FUSION_URL"] = options.sandbox_fusion_url


def resolve_benchmark_limit(
    options: SharedOptions, benchmark_id: str, default_limit: int | None = None
) -> int | None:
    return options.benchmark_case_limits.get(benchmark_id, default_limit)


def compile_benchmarks(
    options: SharedOptions, emit: ProgressCallback | None = None
) -> tuple[CompileSummary, ...]:
    configure_code_execution(options)
    generator = build_generator(options)
    storage = build_storage(options.store_path)
    summaries: list[CompileSummary] = []

    for benchmark_id in options.benchmark_ids:
        _emit_info(
            emit, benchmark_id, f"compiling benchmark against {options.provider_label}"
        )
        definition = load(benchmark_id)
        experiment = definition.build_experiment(model=generator, storage=storage)
        snapshot = experiment.compile()
        summaries.append(
            CompileSummary(
                benchmark_id=benchmark_id,
                catalog_id=benchmark_id,
                run_id=snapshot.run_id,
                dataset_id=definition.dataset_id,
                split=definition.split,
                parser_ids=tuple(definition.parser_ids),
                metric_ids=tuple(definition.metric_ids),
                provider_label=options.provider_label,
            )
        )
        _emit_info(emit, benchmark_id, f"compiled run_id {snapshot.run_id}")

    return tuple(summaries)


def estimate_benchmarks(
    options: EstimateOptions, emit: ProgressCallback | None = None
) -> EstimateSessionSummary:
    configure_code_execution(options)
    summaries: list[EstimateSummary] = []
    system_prompt_tokens = estimate_text_tokens(options.instructions or "")

    for benchmark_id in options.benchmark_ids:
        definition = load(benchmark_id)
        _emit_info(emit, benchmark_id, "materializing dataset for token estimate")
        dataset = limit_dataset(
            definition.materialize_dataset(),
            resolve_benchmark_limit(options, benchmark_id, options.limit),
        )
        candidates_per_case = int(definition.candidate_policy.get("num_samples", 1))
        prompt_tokens_by_case = [
            system_prompt_tokens
            + estimate_text_tokens(normalize_prompt_text(case.input))
            for case in dataset.cases
        ]
        total_prompt_tokens = sum(prompt_tokens_by_case) * candidates_per_case
        estimated_completion_tokens = (
            len(dataset.cases)
            * candidates_per_case
            * max(0, options.completion_tokens_per_case)
        )
        summary = EstimateSummary(
            benchmark_id=benchmark_id,
            catalog_id=benchmark_id,
            dataset_id=definition.dataset_id,
            total_cases=len(dataset.cases),
            candidates_per_case=candidates_per_case,
            system_prompt_tokens=system_prompt_tokens,
            prompt_tokens_per_case_mean=(
                (sum(prompt_tokens_by_case) / len(prompt_tokens_by_case))
                if prompt_tokens_by_case
                else 0.0
            ),
            total_prompt_tokens=total_prompt_tokens,
            estimated_completion_tokens=estimated_completion_tokens,
            estimated_total_tokens=total_prompt_tokens + estimated_completion_tokens,
        )
        summaries.append(summary)
        _emit_info(
            emit,
            benchmark_id,
            (
                "estimated "
                f"{summary.estimated_total_tokens} total tokens "
                f"across {summary.total_cases} cases"
            ),
        )

    return EstimateSessionSummary(
        benchmarks=tuple(summaries),
        completion_tokens_per_case=max(0, options.completion_tokens_per_case),
        tokenizer_name="heuristic-wordpiece-v1",
    )


def run_benchmarks(
    options: RunOptions, emit: ProgressCallback | None = None
) -> RunSessionSummary:
    configure_code_execution(options)
    generator = build_generator(options)
    storage = build_storage(options.store_path)
    provider_key = getattr(generator, "provider_key", None)
    provider_concurrency = options.provider_concurrency or options.max_concurrent_tasks
    provider_concurrency_map = (
        {provider_key: provider_concurrency} if provider_key is not None else {}
    )
    runtime = RuntimeConfig(
        max_concurrent_tasks=options.max_concurrent_tasks,
        provider_concurrency=provider_concurrency_map,
        existing_run_policy=options.existing_run_policy,
    )

    summaries: list[RunSummary] = []

    for benchmark_id in options.benchmark_ids:
        definition = load(benchmark_id)
        dataset = limit_dataset(
            definition.materialize_dataset(),
            resolve_benchmark_limit(options, benchmark_id, options.limit),
        )
        experiment = definition.build_experiment(
            dataset=dataset,
            model=generator,
            storage=storage,
        )
        snapshot = experiment.compile()
        progress = ProgressSubscriber(
            benchmark_id=benchmark_id,
            total_cases=len(dataset.cases),
            until_stage=options.until_stage,
            metric_ids=tuple(definition.metric_ids),
            expected_candidates_per_case=int(
                definition.candidate_policy.get("num_samples", 1)
            ),
            log_every=options.progress_log_every,
            emit=emit,
        )
        _emit_info(emit, benchmark_id, "starting benchmark")
        _emit_info(emit, benchmark_id, f"run_id: {snapshot.run_id}")
        _emit_info(
            emit,
            benchmark_id,
            f"dataset: {definition.dataset_id} ({len(dataset.cases)} cases)",
        )
        _emit_info(emit, benchmark_id, f"provider: {options.provider_label}")
        _emit_info(
            emit,
            benchmark_id,
            (
                "concurrency: "
                f"max_tasks={options.max_concurrent_tasks}, provider={provider_concurrency}"
            ),
        )
        result = experiment.run(
            until_stage=options.until_stage,
            runtime=runtime,
            subscribers=[progress],
        )
        summaries.append(
            build_run_summary(
                benchmark_id=benchmark_id,
                catalog_id=benchmark_id,
                dataset_id=definition.dataset_id,
                dataset=dataset,
                result=result,
            )
        )
        _emit_info(emit, benchmark_id, f"finished with status {result.status.value}")

    return RunSessionSummary(
        benchmarks=tuple(summaries),
        store_path=Path(options.store_path).resolve(),
    )


def build_run_summary(
    benchmark_id: str, catalog_id: str, dataset_id: str, dataset: Dataset, result
) -> RunSummary:
    metric_values: dict[str, list[float]] = {}
    for case in result.cases:
        for score in case.scores:
            metric_values.setdefault(score.metric_id, []).append(score.value)

    metric_means = {
        metric_id: mean(values) for metric_id, values in sorted(metric_values.items())
    }
    return RunSummary(
        benchmark_id=benchmark_id,
        catalog_id=catalog_id,
        run_id=result.run_id,
        status=result.status.value,
        dataset_id=dataset_id,
        total_cases=len(dataset.cases),
        completed_cases=result.progress.completed_cases,
        failed_cases=result.progress.failed_cases,
        metric_means=metric_means,
    )


def render_compile_report(summaries: tuple[CompileSummary, ...]) -> str:
    blocks: list[str] = []
    for summary in summaries:
        block = [
            f"[{summary.benchmark_id}]",
            f"  run_id: {summary.run_id}",
            f"  dataset: {summary.dataset_id} ({summary.split})",
            f"  parser_ids: {', '.join(summary.parser_ids)}",
            f"  metric_ids: {', '.join(summary.metric_ids)}",
            f"  provider: {summary.provider_label}",
        ]
        if summary.catalog_id != summary.benchmark_id:
            block.insert(1, f"  catalog_id: {summary.catalog_id}")
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def render_run_report(session: RunSessionSummary) -> str:
    blocks: list[str] = []
    for summary in session.benchmarks:
        block = [
            f"[{summary.benchmark_id}]",
            f"  run_id: {summary.run_id}",
            f"  status: {summary.status}",
            f"  dataset: {summary.dataset_id} ({summary.total_cases} cases)",
            (
                "  progress: "
                f"{summary.completed_cases}/{summary.total_cases} completed, "
                f"{summary.failed_cases} failed"
            ),
        ]
        if summary.catalog_id != summary.benchmark_id:
            block.insert(1, f"  catalog_id: {summary.catalog_id}")
        for metric_id, metric_mean in summary.metric_means.items():
            block.append(f"  {metric_id}: mean={metric_mean:.4f}")
        blocks.append("\n".join(block))
    blocks.append(f"Stored runs in {session.store_path}")
    return "\n\n".join(blocks)


def render_estimate_report(session: EstimateSessionSummary) -> str:
    blocks: list[str] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0

    for summary in session.benchmarks:
        total_prompt_tokens += summary.total_prompt_tokens
        total_completion_tokens += summary.estimated_completion_tokens
        total_tokens += summary.estimated_total_tokens
        block = [
            f"[{summary.benchmark_id}]",
            f"  dataset: {summary.dataset_id} ({summary.total_cases} cases)",
            f"  candidates_per_case: {summary.candidates_per_case}",
            f"  system_prompt_tokens: {summary.system_prompt_tokens}",
            f"  mean_prompt_tokens_per_case: {summary.prompt_tokens_per_case_mean:.1f}",
            f"  total_prompt_tokens: {summary.total_prompt_tokens}",
            f"  estimated_completion_tokens: {summary.estimated_completion_tokens}",
            f"  estimated_total_tokens: {summary.estimated_total_tokens}",
        ]
        if summary.catalog_id != summary.benchmark_id:
            block.insert(1, f"  catalog_id: {summary.catalog_id}")
        blocks.append("\n".join(block))

    blocks.append(
        "\n".join(
            [
                "[total]",
                f"  tokenizer: {session.tokenizer_name}",
                f"  completion_tokens_per_case: {session.completion_tokens_per_case}",
                f"  total_prompt_tokens: {total_prompt_tokens}",
                f"  total_completion_tokens: {total_completion_tokens}",
                f"  estimated_total_tokens: {total_tokens}",
            ]
        )
    )
    return "\n\n".join(blocks)


def _emit_info(
    emit: ProgressCallback | None, benchmark_id: str, message: str, kind: str = "info"
) -> None:
    if emit is None:
        return
    emit(
        ProgressUpdate(
            benchmark_id=benchmark_id, message=f"[{benchmark_id}] {message}", kind=kind
        )
    )
