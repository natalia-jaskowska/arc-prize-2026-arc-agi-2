"""Async OpenAI/vLLM `/v1/chat/completions` client supporting Qwen3 thinking & tool calls."""

from __future__ import annotations

import json
from typing import Any

import httpx

from .base import ChatResponse, ToolCall


class OpenAICompatibleClient:
    """Works with any vLLM server (including our REAP50 4x L4 server) or OpenAI-compatible API."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 600.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._http = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout_seconds, connect=30.0),
        )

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
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "chat_template_kwargs": {
                "enable_thinking": True,
                "preserve_thinking": True,
                "reasoning_effort": reasoning_effort,
            },
        }
        if top_k > 0:
            payload["top_k"] = top_k
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if thinking_token_budget is not None:
            payload["thinking_token_budget"] = thinking_token_budget

        response = await self._http.post("/v1/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        msg = choice["message"]
        usage = data.get("usage", {})

        parsed_calls: list[ToolCall] = []
        for raw_call in msg.get("tool_calls") or []:
            fn = raw_call.get("function", {})
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
            parsed_calls.append(
                ToolCall(
                    id=str(raw_call.get("id", f"call_{len(parsed_calls)}")),
                    name=str(fn.get("name", "")),
                    arguments=args if isinstance(args, dict) else {"_raw": args},
                )
            )

        return ChatResponse(
            content=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or msg.get("reasoning"),
            tool_calls=parsed_calls,
            finish_reason=str(choice.get("finish_reason") or "stop"),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
        )

    async def aclose(self) -> None:
        await self._http.aclose()
