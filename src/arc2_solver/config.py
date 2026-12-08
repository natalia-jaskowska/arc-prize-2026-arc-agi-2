"""Typed configuration models for serving, dual-pass harnesses, admission, and voting."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


DEFAULT_CUDAGRAPH_SIZES: tuple[int, ...] = (
    4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 100,
    112, 128, 144, 150, 160, 176, 192, 208, 224, 239, 240, 256, 384, 512,
)


@dataclass(frozen=True)
class ServingConfig:
    """vLLM serving configuration tuned for 4x NVIDIA L4 (22 GiB usable each)."""

    served_model_name: str = "reap50-w3a16"
    host: str = "127.0.0.1"
    port: int = 8018
    tensor_parallel_size: int = 4
    pipeline_parallel_size: int = 1
    enable_expert_parallel: bool = True
    expert_placement_strategy: str = "round_robin"
    max_num_seqs: int = 240
    max_model_len: int = 262_144
    gpu_memory_utilization: float = 0.88
    kv_cache_memory_bytes: int = 8_647_401_472  # ~8.05 GiB per GPU (~4.7M tokens total)
    dtype: str = "bfloat16"
    quantization: str = "inc"
    moe_backend: str = "humming"
    kv_cache_dtype: str = "int4_qsa_affine_group64"
    indexer_kv_dtype: str = "int4_qsa_affine_group64"
    engram_cpu_offload: bool = True
    cpu_vision: bool = True
    enable_task_slots: bool = True
    enable_chunked_prefill: bool = True
    max_num_batched_tokens: int = 512
    cudagraph_mode: str = "FULL_AND_PIECEWISE"
    cudagraph_capture_sizes: tuple[int, ...] = DEFAULT_CUDAGRAPH_SIZES
    reasoning_parser: str = "qwen3"
    tool_call_parser: str = "qwen3_xml"
    max_images_per_prompt: int = 24
    image_pixels: int = 65_536  # Fixed 64 visual tokens per grid image

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


@dataclass(frozen=True)
class Pass1Config:
    """Pass 1 (C8): visual-prompt, multi-tool workspace with automatic train-pair checks."""

    reasoning_effort: str = "xhigh"
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    thinking_token_budget: int | None = 8_192
    total_tokens: int = 262_144
    max_turns: int | None = None
    tool_timeout_seconds: int = 60
    validation_timeout_seconds: int = 60
    tool_output_chars: int = 1_000
    show_remaining_tokens: bool = True
    include_png_observations: bool = True
    include_ascii_observations: bool = False
    seed: int = 314


@dataclass(frozen=True)
class Pass2Config:
    """Pass 2 (A): text-prompt (up to 4 train pairs), persistent Python sandbox only."""

    reasoning_effort: str = "medium"
    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = -1
    thinking_token_budget: int | None = None
    total_tokens: int = 262_144
    max_turns: int = 64
    prompt_train_pairs: int = 4
    tool_timeout_seconds: int = 30
    tool_output_chars: int = 32_000
    show_remaining_tokens: bool = False
    seed: int = 314


@dataclass(frozen=True)
class AdmissionConfig:
    """Wall-clock budget and concurrency limits (12h Kaggle limit, 11h new-work cutoff)."""

    wall_seconds: int = 43_200
    saving_margin_seconds: int = 60
    stop_new_tasks_before_deadline_seconds: int = 3_600
    initial_active_limit: int = 240
    steady_active_limit: int = 100
    shuffle_seed: int = 201


@dataclass(frozen=True)
class CompetitionConfig:
    """Top-level configuration aggregating serving, both harnesses, and admission."""

    serving: ServingConfig = field(default_factory=ServingConfig)
    pass1: Pass1Config = field(default_factory=Pass1Config)
    pass2: Pass2Config = field(default_factory=Pass2Config)
    admission: AdmissionConfig = field(default_factory=AdmissionConfig)

    @classmethod
    def from_json(cls, path: str | Path) -> CompetitionConfig:
        raw: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        srv = raw.get("serving", {})
        hrn = raw.get("harness", {})
        run = raw.get("run", {})
        mp = raw.get("multi_pass", {})
        comp = srv.get("compilation_config", {})

        serving = ServingConfig(
            served_model_name=srv.get("served_model_name", "reap50-w3a16"),
            host=srv.get("host", "127.0.0.1"),
            port=int(srv.get("port", 8018)),
            tensor_parallel_size=int(srv.get("tensor_parallel_size", 4)),
            pipeline_parallel_size=int(srv.get("pipeline_parallel_size", 1)),
            enable_expert_parallel=bool(srv.get("enable_expert_parallel", True)),
            expert_placement_strategy=srv.get("expert_placement_strategy", "round_robin"),
            max_num_seqs=int(srv.get("max_num_seqs", 240)),
            max_model_len=int(srv.get("max_model_len", 262_144)),
            gpu_memory_utilization=float(srv.get("gpu_memory_utilization", 0.88)),
            kv_cache_memory_bytes=int(srv.get("kv_cache_memory_bytes", 8_647_401_472)),
            dtype=srv.get("dtype", "bfloat16"),
            quantization=srv.get("quantization", "inc"),
            moe_backend=srv.get("moe_backend", "humming"),
            kv_cache_dtype=srv.get("kv_cache_dtype", "int4_qsa_affine_group64"),
            indexer_kv_dtype=srv.get("attention_config", {}).get(
                "indexer_kv_dtype", "int4_qsa_affine_group64"
            ),
            engram_cpu_offload=bool(srv.get("engram_config", {}).get("cpu_offload", True)),
            cpu_vision=bool(srv.get("cpu_vision", True)),
            enable_task_slots=bool(srv.get("enable_task_slots", True)),
            enable_chunked_prefill=bool(srv.get("enable_chunked_prefill", True)),
            max_num_batched_tokens=int(srv.get("max_num_batched_tokens", 512)),
            cudagraph_mode=comp.get("cudagraph_mode", "FULL_AND_PIECEWISE"),
            cudagraph_capture_sizes=tuple(
                comp.get("cudagraph_capture_sizes", DEFAULT_CUDAGRAPH_SIZES)
            ),
            reasoning_parser=srv.get("reasoning_parser", "qwen3"),
            tool_call_parser=srv.get("tool_call_parser", "qwen3_xml"),
            max_images_per_prompt=int(srv.get("limit_mm_per_prompt", {}).get("image", 24)),
            image_pixels=int(srv.get("mm_processor_kwargs", {}).get("max_pixels", 65_536)),
        )

        pass1 = Pass1Config(
            reasoning_effort=hrn.get("reasoning_effort", "xhigh"),
            temperature=float(hrn.get("temperature", 1.0)),
            top_p=float(hrn.get("top_p", 0.95)),
            top_k=int(hrn.get("top_k", 20)),
            thinking_token_budget=hrn.get("thinking_token_budget", 8_192),
            total_tokens=int(hrn.get("budget", {}).get("total_tokens", 262_144)),
            tool_timeout_seconds=int(hrn.get("tool_timeout_seconds", 60)),
            validation_timeout_seconds=int(hrn.get("validation_timeout_seconds", 60)),
            tool_output_chars=int(hrn.get("tool_output_chars", 1_000)),
            include_png_observations=bool(hrn.get("observations", {}).get("png", True)),
            include_ascii_observations=bool(hrn.get("observations", {}).get("ascii", False)),
            seed=int(hrn.get("seed", 314)),
        )

        admission = AdmissionConfig(
            wall_seconds=int(run.get("wall_seconds", 43_200)),
            saving_margin_seconds=int(run.get("saving_margin_seconds", 60)),
            stop_new_tasks_before_deadline_seconds=int(
                run.get("stop_new_tasks_before_deadline_seconds", 3_600)
            ),
            initial_active_limit=int(mp.get("initial_active_limit", 240)),
            steady_active_limit=int(mp.get("steady_active_limit", 100)),
        )
        return cls(serving=serving, pass1=pass1, pass2=Pass2Config(), admission=admission)
