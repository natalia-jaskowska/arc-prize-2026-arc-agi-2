"""Core data structures and async inference client protocol shared across both harnesses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ..grids import Grid


@dataclass(frozen=True)
class ARCTask:
    """Single ARC-AGI-2 task loaded from Kaggle challenges JSON."""

    task_id: str
    train: list[dict[str, Grid]]
    test_inputs: list[Grid]

    @classmethod
    def from_kaggle_dict(cls, task_id: str, raw: dict[str, Any]) -> ARCTask:
        return cls(
            task_id=task_id,
            train=[{"input": p["input"], "output": p["output"]} for p in raw["train"]],
            test_inputs=[p["input"] for p in raw["test"]],
        )


@dataclass(frozen=True)
class ToolCall:
    """Normalized function tool invocation emitted by the reasoning model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ChatResponse:
    """Normalized response from either OpenAI-compatible vLLM or Task-Slots endpoints."""

    content: str
    reasoning: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatClient(Protocol):
    """Protocol implemented by OpenAI/vLLM clients and test doubles."""

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        reasoning_effort: str,
        max_tokens: int | None = None,
        thinking_token_budget: int | None = None,
    ) -> ChatResponse:
        ...
