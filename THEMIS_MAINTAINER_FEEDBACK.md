# Historical Feedback For Themis Core Maintainer

This note is preserved as historical integration feedback against
`themis-eval==4.0.0`.

Several issues called out below have since been addressed in newer Themis
releases, including the `4.0.2` upgrade used by this repo.

This note summarizes the concrete issues I hit while integrating `themis-eval==4.0.0`
into a local benchmark runner for:

- RoleBench
- AIME 2025
- AIME 2026
- HMMT
- GPQA Diamond
- MMLU Pro
- HumanEval+
- LiveCodeBench v6

Environment used during integration:

- `themis-eval==4.0.0`
- `datasets==4.8.4`
- `huggingface_hub==1.9.0`

This is intentionally written as implementation feedback, not product feedback.
Everything below came from trying to use the shipped catalog recipes in a real
consumer application.

## Executive Summary

The biggest issue is that several shipped benchmark recipes compile cleanly but
do not actually materialize or run cleanly in a current Python environment.
That creates false confidence for downstream users:

- `rolebench` compiles, but benchmark materialization fails.
- `livecodebench` compiles, but benchmark materialization fails.
- `humaneval_plus` is marked as a code-execution benchmark, but the bundled
  parser/metric wiring does not match the dataset payload shape.

Separately, benchmark discoverability is weak. The public catalog API exposes
builtin component listing, but not benchmark listing, so downstream consumers
have to inspect manifests or guess ids.

## High-Impact Issues

### 1. Benchmark discovery is incomplete in the public catalog API

Observed behavior:

- `themis.catalog.list_component_ids()` returns builtin components.
- It does not expose the shipped benchmark ids.
- Downstream code ends up inspecting internal manifests or guessing names.

Why this matters:

- Benchmark ids are part of the public integration surface.
- Consumers cannot reliably build CLIs, validation layers, or UIs on top of the
  catalog without private implementation knowledge.
- Versioned and alias-style benchmark naming becomes especially confusing
  (`livecodebench` vs "v6", HMMT variants, RoleBench variants, etc.).

Suggested fix:

- Add a public benchmark listing API such as `themis.catalog.list_benchmark_ids()`.
- Alternatively, extend `list_component_ids(kind="benchmark")` so it actually
  returns benchmark ids.
- Also expose benchmark metadata in a structured form:
  `benchmark_id`, `dataset_id`, `split`, `requires_code_execution`, supported
  variants, and supported execution backends.

Minimal downstream expectation:

```python
from themis.catalog import list_benchmark_ids

print(list_benchmark_ids())
```

## 2. `rolebench` is not currently materializable with the shipped loader logic

Observed behavior:

- `load("rolebench").materialize_dataset()` fails.
- The current RoleBench materializer assumes the benchmark variant maps to a
  Hugging Face dataset config.
- In the live dataset, `ZenMoore/RoleBench` exposes only `default` as a config.
- The dataset also appears to have schema inconsistencies that break normal
  `datasets.load_dataset(...)` loading, even without variant config names.

Concrete symptoms observed:

- `BuilderConfig 'instruction_generalization_eng' not found. Available: ['default']`
- `DatasetGenerationError` caused by mismatched columns during JSON loading.

Why this matters:

- `rolebench` is shipped as a first-class catalog benchmark.
- A downstream application can compile it successfully, but cannot actually
  materialize or run it without custom fallback logic.
- That shifts maintenance burden from Themis to every consumer.

Suggested fix:

- Stop routing RoleBench through the generic Hugging Face row loader.
- Use a benchmark-specific raw file loader that reads the known JSONL files from
  the dataset repo directly.
- Keep the dataset-path-to-variant mapping inside Themis rather than forcing
  every downstream consumer to rediscover it.

Practical recommendation:

- Treat RoleBench as a benchmark with a custom source layout, not as a standard
  `load_dataset(dataset_id, config_name=variant)` benchmark.

## 3. `livecodebench` is wired to an invalid load path in current environments

Observed behavior:

- `load("livecodebench").materialize_dataset()` fails before a run can start.
- The shipped manifest sets `dataset_revision = "release_v6"`.
- The current materializer passes that value into the generic Hugging Face
  loader as `revision=...`.
- For this dataset, `release_v6` is not a repo revision; it is a dataset
  version concept implemented by the dataset script.
- In the current `datasets` environment, dataset scripts are not supported, so
  the fallback route also fails.

Concrete symptoms observed:

- `Revision 'release_v6' doesn't exist for dataset 'livecodebench/code_generation_lite' on the Hub.`
- `RuntimeError: Dataset scripts are no longer supported, but found code_generation_lite.py`

Why this matters:

- `livecodebench` is shipped as a supported benchmark recipe.
- The current recipe is not robust against normal `datasets` behavior in a
  modern environment.
- Downstream users have to reverse-engineer the raw data layout to recover the
  benchmark.

Suggested fix:

- Do not rely on the dataset script path for LiveCodeBench.
- Materialize directly from the raw `test*.jsonl` files in the dataset repo.
- If you want versioning, make Themis own the mapping from `release_vN` to the
  underlying file set.
- Consider exposing explicit benchmark ids like `livecodebench:v6`, but keep the
  translation logic internal to Themis.

## 4. `humaneval` and `humaneval_plus` are advertised as code-execution benchmarks, but the bundled metric/parser wiring does not match

Observed behavior:

- The shipped manifest marks both `humaneval` and `humaneval_plus` as
  `requires_code_execution = true`.
- The benchmark adapter path sets them up like code-generation benchmarks.
- However, the resolved benchmark definition still uses:
  - `parser_ids = ["builtin/json_identity"]`
  - `metric_ids = ["builtin/exact_match"]`
- The materializer produces an execution-oriented expected payload:
  language, execution mode, function name, official tests, plus-tests, and a
  score variant.

Why this matters:

- That wiring does not describe a real HumanEval-style evaluation.
- Exact-match on generated code is not the same as execution-based pass rate.
- A consumer looking at the manifest would reasonably assume this benchmark is
  "ready", but the resolved metric/parser bundle suggests otherwise.

Suggested fix:

- Either ship a proper HumanEval execution metric, or do not present these
  benchmarks as ready-made code-execution benchmarks.
- At minimum, make the benchmark definition resolve to a parser/metric pair that
  is semantically consistent with the dataset payload shape.
- If HumanEval support is intentionally incomplete, mark it explicitly in the
  catalog metadata.

## 5. There is a mismatch between "compile works" and "benchmark is actually usable"

Observed behavior:

- `BenchmarkDefinition.build_experiment(...).compile()` succeeds for benchmarks
  that later fail during dataset materialization.
- This is expected at the API level, but it is still a problem for shipped
  benchmark quality because compile success looks like benchmark readiness.

Why this matters:

- Downstream apps often use compile as a smoke test for a benchmark suite.
- Users then discover breakage only when materialization starts.
- The current failure mode is late and confusing.

Suggested fix:

- Add benchmark-level CI that materializes each shipped benchmark, not just
  compiles it.
- For code-execution benchmarks, also validate that at least one tiny case can
  be parsed and scored with the intended metric.
- Consider a public validation helper such as:

```python
from themis.catalog import validate_benchmark

validate_benchmark("livecodebench")
```

Even if compile remains compile-only, shipped benchmark QA should be stricter.

## 6. Benchmark versioning needs a more explicit public story

Observed behavior:

- Some benchmarks have obvious user-facing names that do not line up cleanly
  with the shipped ids:
  - users ask for "LiveCodeBench v6"
  - the shipped id is `livecodebench`
  - the actual v6 semantics are hidden in dataset-specific logic
- For HMMT, users naturally ask for a year-specific benchmark, but the shipped
  ids are edition-specific (`hmmt_feb_2025`, `hmmt_nov_2025`).

Why this matters:

- Consumers end up implementing their own alias layer.
- Different wrappers will make different choices, which weakens the catalog as a
  consistent integration surface.

Suggested fix:

- Keep Themis benchmark ids canonical and explicit.
- Do not add a broad user-facing alias layer to the core package unless there is
  a strong package-level reason. Wrapper apps can own friendly aliases without
  polluting the main package surface.
- What would help in Themis is better benchmark metadata and documentation around
  version semantics, so consumers know how to present those ids cleanly.
- If needed, expose richer canonical ids or structured metadata rather than
  informal aliases.

Examples:

- `livecodebench` with explicit metadata that it currently targets `release_v6`
- `rolebench:instruction_generalization_eng`
- `hmmt_nov_2025`

The important part is that downstream users should not need to inspect manifests
to understand what the canonical ids mean.

## Recommended Priorities

If I were prioritizing maintainer work, I would do it in this order:

1. Fix shipped benchmark materialization for `rolebench` and `livecodebench`.
1. Fix or explicitly downgrade `humaneval` and `humaneval_plus` until they have
   a real execution-based scoring path.
1. Add a public benchmark discovery API.
1. Add CI that materializes every shipped benchmark recipe.
1. Add explicit benchmark version metadata.

## What Helped

Some parts of the package were strong:

- The `BenchmarkDefinition` surface is easy to understand.
- Catalog manifests are straightforward to inspect.
- The code-execution abstraction around Sandbox Fusion is simple and usable.
- The separation between benchmark definitions, materializers, and adapters is
  clean enough that the issues above are fixable without a major redesign.

## Bottom Line

The main improvement opportunity is not the core experiment abstraction. It is
benchmark reliability. Themis already looks like it wants to be a dependable
catalog-backed evaluation layer. To get there, the shipped benchmark recipes
need to be treated as tested product surface, not just as illustrative examples.
