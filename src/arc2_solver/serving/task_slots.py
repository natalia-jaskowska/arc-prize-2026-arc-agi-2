"""Async HTTP client for the custom vLLM `/slots/v1` retained-conversation & CPU KV offload API.

The competition vLLM overlay exposes stateful per-conversation slots (up to 240 slots, each
up to 262,144 tokens) with exact append-only token histories and dynamic CPU KV offloading
when conversations pause for Python tool execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import uuid

import httpx


@dataclass(frozen=True)
class SlotHandle:
    """Server-side reservation for one long-context ARC conversation."""

    slot_id: int
    generation: str


class TaskSlotClient:
    """Async client for `/slots/v1` endpoints with idempotent continuity headers."""

    def __init__(self, base_url: str, *, timeout_seconds: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_seconds, connect=15.0),
        )

    @staticmethod
    def _continuity_headers(request_id: str | None = None) -> dict[str, str]:
        return {"x-slot-request-id": request_id or uuid.uuid4().hex}

    async def allocate(self, metadata: dict[str, Any] | None = None) -> SlotHandle:
        resp = await self._http.post(
            "/slots/v1",
            json=metadata,
            headers=self._continuity_headers(),
        )
        resp.raise_for_status()
        data = resp.json()
        return SlotHandle(slot_id=int(data["slot_id"]), generation=str(data["generation"]))

    async def append(
        self,
        slot: SlotHandle,
        token_ids: list[int],
        *,
        images: list[dict[str, Any]] | None = None,
        sampling: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "token_ids": token_ids,
            "images": images or [],
            "sampling": sampling or {},
        }
        resp = await self._http.post(
            f"/slots/v1/{slot.slot_id}/append",
            params={"generation": slot.generation},
            json=body,
            headers=self._continuity_headers(),
        )
        resp.raise_for_status()
        return resp.json()

    async def generate(
        self,
        slot: SlotHandle,
        *,
        max_new_tokens: int,
        sampling: dict[str, Any] | None = None,
        ignore_eos: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "ignore_eos": ignore_eos,
            "sampling": sampling or {},
        }
        resp = await self._http.post(
            f"/slots/v1/{slot.slot_id}/generate",
            params={"generation": slot.generation},
            json=body,
            headers=self._continuity_headers(),
        )
        resp.raise_for_status()
        return resp.json()

    async def release(self, slot: SlotHandle) -> dict[str, Any]:
        resp = await self._http.delete(
            f"/slots/v1/{slot.slot_id}",
            params={"generation": slot.generation},
            headers=self._continuity_headers(),
        )
        resp.raise_for_status()
        return resp.json()

    async def configure_cpu_offload(self, cpu_budget_bytes_per_rank: int) -> dict[str, Any]:
        """Configure host RAM backing budget per GPU rank (~15.8 GiB/GPU on Kaggle 4x L4)."""
        resp = await self._http.post(
            "/slots/v1/offload-control",
            json={"transfer": {"cpu_budget": cpu_budget_bytes_per_rank}},
            headers=self._continuity_headers(),
        )
        resp.raise_for_status()
        return resp.json()

    async def telemetry(self) -> dict[str, Any]:
        resp = await self._http.get("/slots/v1/telemetry")
        resp.raise_for_status()
        return resp.json()

    async def aclose(self) -> None:
        await self._http.aclose()
