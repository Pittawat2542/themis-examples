from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PromptMethod:
    method_id: str
    label: str
    description: str
    instructions: str | None


DEFAULT_PROMPT_METHOD_ID = "boxed"

PROMPT_METHODS: tuple[PromptMethod, ...] = (
    PromptMethod(
        method_id="boxed",
        label="Boxed Answer",
        description=(
            "Math-focused prompt that asks the model to return only a boxed final answer."
        ),
        instructions=(
            "Solve the problem carefully, but do not reveal your reasoning. "
            "Return only the final answer in \\\\boxed{...} with no explanation."
        ),
    ),
    PromptMethod(
        method_id="brief_boxed",
        label="Brief Boxed",
        description="Shorter math prompt that still enforces a boxed final answer.",
        instructions="Return only the final answer in \\\\boxed{...}.",
    ),
    PromptMethod(
        method_id="none",
        label="No System Prompt",
        description="Send no system instructions to the model.",
        instructions=None,
    ),
)

PROMPT_METHODS_BY_ID = {method.method_id: method for method in PROMPT_METHODS}


def iter_prompt_methods() -> tuple[PromptMethod, ...]:
    return PROMPT_METHODS


def get_prompt_method(method_id: str) -> PromptMethod:
    try:
        return PROMPT_METHODS_BY_ID[method_id]
    except KeyError as exc:
        raise ValueError(f"Unknown prompt method: {method_id}") from exc


def resolve_instructions(
    prompt_method_id: str, instructions_override: str | None
) -> str | None:
    if instructions_override is not None:
        stripped = instructions_override.strip()
        return stripped or None
    return get_prompt_method(prompt_method_id).instructions
