# Examples Benchmark Runner

This repo packages `examples` as a small CLI for catalog-backed local model
evaluation with Themis.

The curated defaults still target the catalog benchmarks `aime_2025` and
`aime_2026`, and the app still defaults to your local OpenAI-compatible
endpoint:

- model id: `google/gemma-4-26b-a4b`
- base URL: `http://127.0.0.1:1234/v1`
- API mode: `responses`

A curated preset is also available for the broader local Gemma suite requested
in this repo:

- preset id: `local_gemma_suite`
- endpoint: `http://127.0.0.1:1234/v1`
- model id: `google/gemma-4-26b-a4b`
- benchmarks: `rolebench`, `aime_2025`, `aime_2026`, `hmmt_nov_2025`,
  `gpqa_diamond`, `mmlu_pro`, `humaneval_plus`, `livecodebench`
- per-benchmark limits: `gpqa_diamond=500`, `mmlu_pro=500`

`responses` is the default because this local endpoint returns usable
`output_text` there, while `chat_completions` may emit reasoning separately and
leave `message.content` empty. If your server only supports chat completions,
pass `--api-mode chat_completions`.

## CLI Usage

Show the CLI help:

```bash
uv run python -m examples --help
```

All commands below use `uv run python -m examples ...` so they work directly from
the repo checkout.

## Discover Supported Presets

List curated benchmark shortcuts:

```bash
uv run python -m examples list benchmarks
```

List prompt methods:

```bash
uv run python -m examples list prompt-methods
```

List curated presets:

```bash
uv run python -m examples list presets
```

## Compile-Only Smoke Test

This checks the Themis wiring without downloading datasets or calling the model:

```bash
uv run python -m examples compile
```

## Estimate Token Volume

This materializes the selected datasets, estimates prompt tokens with a local
heuristic tokenizer, adds a configurable completion budget per case, and prints
per-benchmark plus total token counts:

```bash
uv run python -m examples estimate --limit 5
uv run python -m examples estimate --benchmarks aime_2025 --limit 10 --completion-tokens-per-case 24
```

## Run A Quick Evaluation

This materializes the catalog datasets, limits each benchmark to 5 cases, and
stores results in sqlite under `runs/themis.sqlite3`:

```bash
uv run python -m examples run --limit 5
```

Run a single benchmark:

```bash
uv run python -m examples run --benchmarks aime_2025 --limit 5
```

Run the full local Gemma suite in one command:

```bash
uv run python -m examples run --preset local_gemma_suite
```

Estimate the same suite before running it:

```bash
uv run python -m examples estimate --preset local_gemma_suite
```

Select a prompt preset or override it directly:

```bash
uv run python -m examples run --limit 5 --prompt-method boxed
uv run python -m examples run --limit 5 --instructions "Return only the final answer in \\boxed{...}."
```

Force chat completions or responses mode explicitly:

```bash
uv run python -m examples run --limit 5 --api-mode responses
uv run python -m examples run --limit 5 --api-mode chat_completions
```

Tune parallelism explicitly:

```bash
uv run python -m examples run --limit 5 --max-concurrent-tasks 6 --provider-concurrency 6
```

The CLI prints:

- benchmark start metadata and run id
- request launches, so you can see server parallelism
- per-case completion or failure progress with elapsed time and ETA
- per-benchmark summary metrics at the end

## Environment Variables

The CLI also reads these environment variables:

- `EXAMPLES_MODEL_ID`
- `EXAMPLES_BASE_URL`
- `EXAMPLES_API_KEY`
- `EXAMPLES_API_MODE`
- `EXAMPLES_PROMPT_METHOD`
- `EXAMPLES_INSTRUCTIONS`
- `EXAMPLES_MAX_CONCURRENT_TASKS`
- `EXAMPLES_PRESET`
- `EXAMPLES_SANDBOX_FUSION_URL`
- `THEMIS_CODE_SANDBOX_FUSION_URL`

## Notes

- The curated default catalog ids are `aime_2025` and `aime_2026`.
- These benchmarks use `builtin/math_answer` plus `builtin/math_equivalence`.
- The `local_gemma_suite` preset uses canonical shipped Themis benchmark ids.
- The shipped `livecodebench` recipe in Themis 4.0.2 targets dataset revision
  `release_v6`.
- Real runs require Hugging Face dataset access unless those datasets are already
  cached locally.
- Compile-only mode is the safest local smoke test when benchmark downloads are
  unavailable.
