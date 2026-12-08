"""Structured vLLM launch command builder for the 4x NVIDIA L4 REAP50 inference engine."""

from __future__ import annotations

import json
from pathlib import Path

from ..config import ServingConfig


def build_vllm_serve_command(
    model_path: str | Path,
    config: ServingConfig | None = None,
    *,
    python_executable: str = "python",
    chat_template: str | Path | None = None,
) -> list[str]:
    """Build the exact vLLM serve command matching the 9th-place 4x L4 deployment."""
    config = config or ServingConfig()
    cmd: list[str] = [
        python_executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(model_path),
        "--served-model-name",
        config.served_model_name,
        "--host",
        config.host,
        "--port",
        str(config.port),
        "--tensor-parallel-size",
        str(config.tensor_parallel_size),
        "--pipeline-parallel-size",
        str(config.pipeline_parallel_size),
        "--dtype",
        config.dtype,
        "--quantization",
        config.quantization,
        "--moe-backend",
        config.moe_backend,
        "--max-num-seqs",
        str(config.max_num_seqs),
        "--max-model-len",
        str(config.max_model_len),
        "--gpu-memory-utilization",
        str(config.gpu_memory_utilization),
        "--kv-cache-memory-bytes",
        str(config.kv_cache_memory_bytes),
        "--kv-cache-dtype",
        config.kv_cache_dtype,
        "--attention-config",
        json.dumps({"indexer_kv_dtype": config.indexer_kv_dtype}),
        "--max-num-batched-tokens",
        str(config.max_num_batched_tokens),
        "--compilation-config",
        json.dumps(
            {
                "cudagraph_mode": config.cudagraph_mode,
                "cudagraph_capture_sizes": list(config.cudagraph_capture_sizes),
                "max_cudagraph_capture_size": max(config.cudagraph_capture_sizes),
            }
        ),
        "--reasoning-parser",
        config.reasoning_parser,
        "--tool-call-parser",
        config.tool_call_parser,
        "--enable-auto-tool-choice",
        "--limit-mm-per-prompt",
        json.dumps({"image": config.max_images_per_prompt, "video": 0}),
        "--mm-processor-kwargs",
        json.dumps({"min_pixels": config.image_pixels, "max_pixels": config.image_pixels}),
    ]
    if config.enable_expert_parallel:
        cmd.append("--enable-expert-parallel")
    if config.enable_chunked_prefill:
        cmd.append("--enable-chunked-prefill")
    if chat_template is not None:
        cmd.extend(["--chat-template", str(chat_template)])
    return cmd
