# ARC Prize 2026 — ARC-AGI-2 (9th Place Gold Medal Solution)

[![Rank](https://img.shields.io/badge/Kaggle_Private_LB-9th_%2F_3%2C543_(Gold)-FFD700?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/leaderboard)
[![Private Score](https://img.shields.io/badge/Private_LB-82.50-brightgreen)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/leaderboard)
[![Public Score](https://img.shields.io/badge/Public_LB-77.36_(9th)-blue)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/9th-public-lb-place-writeup)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)

Open-source, modular Python implementation of our **9th Place Gold Medal** solution (**82.50 Private LB / 77.36 Public LB**, out of **3,543 teams**) in **[ARC Prize 2026 — ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2)** by Team **S & M & N & S & Y**.

> **Zero training. Pure test-time reasoning & inference systems engineering.**
> A single compressed reasoning MoE LLM (**Qwen3.8-Flash-Next**, REAP50-pruned, 3-bit routed experts, INT4 KV cache) acts as an autonomous coding agent across **262k-token** conversations on **4x NVIDIA L4 GPUs**, generating **25.97M tokens** at **~700 tok/s** over two independent agentic harnesses fused via answer-blind voting.

---

## Competition Results & Kaggle Artifacts

| Metric / Artifact | Details |
| :--- | :--- |
| **Private Leaderboard** | **9th / 3,543 teams** — **82.50** (Gold Medal, Top 0.25%, 0-place shakeup) |
| **Public Leaderboard** | **9th** — **77.36** |
| **Solution Writeup** | [9th Public LB Place Writeup (Kaggle)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/9th-public-lb-place-writeup) |
| **Primary Submission Notebook** | [`shiiin9/arc-agi-2-9th-77-36`](https://www.kaggle.com/code/shiiin9/arc-agi-2-9th-77-36) (82.50 Private / 77.36 Public) |
| **Second Submission Notebook** | [`yuritosci/reap50-w3-v304-tool-import-fix-30m-validation`](https://www.kaggle.com/code/yuritosci/reap50-w3-v304-tool-import-fix-30m-validation) (74.72 Public) |
| **Public Pruned Model Weights** | [`yuritosci/flash-next-reap50`](https://www.kaggle.com/models/yuritosci/flash-next-reap50) (REAP50 compact backbone + FP8 E4M3 n-gram embeddings) |
| **Runtime & CUDA Packages** | [`v1000-c8-a-v303-runtime-20261031`](https://www.kaggle.com/datasets/yuritosci/v1000-c8-a-v303-runtime-20261031) · [`cuda-compat595-private-20261029`](https://www.kaggle.com/datasets/yuritosci/cuda-compat595-private-20261029) |

---

## System Architecture

<p align="center">
  <img src="docs/architecture.png" alt="ARC Prize 2026 ARC-AGI-2 System Architecture" width="100%" />
</p>

---

## Key Engineering Contributions

### 1. High-Throughput 4x NVIDIA L4 Inference Engine
Serving a massive MoE reasoning model with **262,144-token** conversations on **4x NVIDIA L4 (~22 GiB usable VRAM each)** required stacking aggressive compression with memory-aware scheduling:

| Component | Configuration |
| :--- | :--- |
| **Model & Expert Pruning** | `Qwen3.8-Flash-Next` with **REAP50** (50% routed experts pruned: **256 of 512** experts kept per layer) |
| **Weight Quantization** | **3-bit** routed experts (patched Humming MoE kernels) · **FP8 (E4M3)** N-gram embeddings |
| **KV & Indexer Cache** | **INT4 (`int4_qsa_affine_group64`)** for both main KV and indexer caches — **8.05 GiB/GPU (~4.7M tokens total)** |
| **Parallelism & GPU Pairing** | **TP4 + EP4** (64 experts/GPU, round-robin) · PCIe-minimal GPU pairs **(0,1)** and **(2,3)** (`topology.py`) |
| **Retained Slots & CPU Offload** | Up to **240 retained slots** (262k ctx); idle tool-waiting conversations offload KV to host RAM (~15.8 GiB/GPU) |
| **Vision Pipeline** | Fixed **65,536-pixel** integer-scaled PNGs (**64 visual tokens** each, zero interpolation), decoded & encoded on CPU |
| **CUDA Graphs & Throughput** | `FULL_AND_PIECEWISE` CUDA graphs (32 capture sizes up to 512) · **~700 tok/s** · **25.97M tokens** in 12h |

See [`docs/inference_engine.md`](docs/inference_engine.md) for the complete systems breakdown.

### 2. Dual Independent Agentic Harnesses & Voting
Each ARC task is solved independently by two distinct harnesses without sharing answers between passes:

| Feature | Pass 1 (`C8` — Vision + Multi-Tool) | Pass 2 (`A` — Text + Python Only) |
| :--- | :--- | :--- |
| **Prompt Observations** | Train pairs + test inputs as 65,536px PNGs (~64 visual tokens); text grids in `task.json` | Up to 4 train pairs in compact digit text; remaining pairs & test inputs via Python |
| **Reasoning Effort** | `xhigh` (8,192-token thinking cap per turn) | `medium` (uncapped thinking) |
| **Sampling** | `T=1.0`, `top_p=0.95`, `top_k=20` | `T=0.7`, `top_p=1.0`, `top_k` off |
| **Limits** | 262,144 tokens, no turn cap (remaining budget shown) | 262,144 tokens, 64 turns (budget hidden) |
| **Tools** | Persistent `python` (60s), `read`, `write`, `edit`, `terminal` (1,000-char output cap) | Persistent `python` only (30s, 32,000-char output cap) |
| **Auto Verification** | Automatic fresh-process train-pair check on `transform1.py` / `transform2.py` | Manual self-verification in Python (`test_out[i]`) |
| **Candidates / Query** | Up to 2 (`attempt1/query{i}.txt`, `attempt2/query{i}.txt`) | 1 (`test_out[i]`) |

See [`docs/harness_and_voting.md`](docs/harness_and_voting.md) for exact voting tie-breakers and workspace mechanics.

---

## Repository Structure

```text
.
├── configs/
│   ├── competition_4xl4.json       # Exact 4x L4 serving, two-pass, voting, and admission config
│   ├── pass1_vision_c8.json        # Pass 1 (C8) harness configuration
│   ├── pass2_text_a.json           # Pass 2 (A) harness configuration
│   └── chat_template.jinja         # Thinking-preserving Qwen3.8 chat template
├── docs/
│   ├── architecture.png            # System architecture diagram (from official writeup)
│   ├── inference_engine.md         # Systems deep dive (REAP50, 3-bit MoE, INT4 KV, CPU offload, PCIe pairs)
│   └── harness_and_voting.md       # Dual-harness design, sandbox isolation, and answer-blind voting
├── prompts/
│   ├── pass1_c8_system.md          # Pass 1 (C8) system prompt
│   └── pass2_a_system.md           # Pass 2 (A) verbatim competition system prompt
├── scripts/
│   ├── kaggle_entrypoint.py        # Refactored 4x L4 Kaggle entrypoint with SubmissionGuard
│   └── verify_submission.py        # Standalone submission validator & scorer
├── src/arc2_solver/
│   ├── config.py                   # Typed serving, harness, and admission dataclasses
│   ├── grids.py                    # ARC palette, strict validation, ASCII/numeric & 90-deg rotations
│   ├── images.py                   # Fixed 65,536px (64 visual token) integer-scaled PNG renderer
│   ├── voting.py                   # Multi-pass answer-blind voting & incremental VoteStore
│   ├── submission.py               # Atomic fsync JSON writer, schema validator, SubmissionGuard
│   ├── scheduler.py                # Shuffled FIFO pass-1 -> pass-2 scheduler & 11h admission cutoff
│   ├── cli.py                      # Unified CLI (`arc2-solver`)
│   ├── sandbox/
│   │   ├── python_session.py       # Persistent isolated Python worker with timeouts & output capping
│   │   ├── workspace.py            # Pass 1 file/terminal tools + automatic transform train-pair checker
│   │   └── seccomp.py              # Optional Linux seccomp-bpf syscall restriction policy
│   ├── harnesses/
│   │   ├── base.py                 # Shared Task / ChatClient protocol
│   │   ├── openai_client.py        # Drop-in OpenAI / vLLM async client
│   │   ├── pass1_vision.py         # Pass 1 (C8) agentic loop
│   │   └── pass2_text.py           # Pass 2 (A) agentic loop
│   └── serving/
│       ├── topology.py             # UUID-mapped PCIe GPU pairing for 4x L4
│       ├── task_slots.py           # Custom `/slots/v1` retained-slot & CPU KV offload HTTP client
│       └── vllm_launch.py          # 4x L4 vLLM command builder
└── tests/                          # Unit & end-to-end test suite
```

---

## Quickstart

### 1. Installation
```bash
git clone https://github.com/natalia-jaskowska/arc-prize-2026-arc-agi-2.git
cd arc-prize-2026-arc-agi-2
pip install -e ".[dev]"
```

### 2. Run the Test Suite
```bash
pytest -v
# Or using Python's built-in test runner without extra dependencies:
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 3. Solve ARC-AGI-2 Tasks Against Any vLLM / OpenAI-Compatible Endpoint
```bash
arc2-solver solve \
  --challenges path/to/arc-agi_evaluation_challenges.json \
  --endpoint http://127.0.0.1:8018 \
  --model reap50-w3a16 \
  --config configs/competition_4xl4.json \
  --pass2-prompt prompts/pass2_a_system.md \
  --concurrency 8 \
  --output outputs/eval_run
```

### 4. Validate, Vote, or Score a Submission
```bash
# Validate schema, compute coverage, and score against ground-truth solutions
arc2-solver verify \
  --challenges path/to/arc-agi_evaluation_challenges.json \
  --submission outputs/eval_run/submission.json \
  --solutions path/to/arc-agi_evaluation_solutions.json

# Print the exact 4x L4 vLLM server launch command
arc2-solver serve-cmd --model-path /path/to/flash-next-reap50 --config configs/competition_4xl4.json

# Inspect the 65,536px integer-scaled PNG renderings for any task
arc2-solver render --challenges path/to/challenges.json --task-id 00576224 --output outputs/pngs
```

---

## Reproducing the Exact 4x L4 Kaggle Run

Because model weights (~GBs) and custom compiled L4 (`sm89`) CUDA 13 wheels are hosted on Kaggle rather than Git, the exact 9th-place submission can be reproduced directly on Kaggle using the public artifacts:

1. Attach the public pruned weights [`yuritosci/flash-next-reap50`](https://www.kaggle.com/models/yuritosci/flash-next-reap50) (`nvfp4-core` + `fp8-ngram` variations).
2. Attach the public runtime & CUDA 13 compatibility datasets:
   - [`yuritosci/v1000-c8-a-v303-runtime-20261031`](https://www.kaggle.com/datasets/yuritosci/v1000-c8-a-v303-runtime-20261031)
   - [`yuritosci/cuda-compat595-private-20261029`](https://www.kaggle.com/datasets/yuritosci/cuda-compat595-private-20261029)
3. Reference the submitted notebook [`shiiin9/arc-agi-2-9th-77-36`](https://www.kaggle.com/code/shiiin9/arc-agi-2-9th-77-36) (4x NVIDIA L4, 12-hour budget).

---

## Authors & Acknowledgments

- **Team S & M & N & S & Y**: [Maciej Sypetkowski](https://www.kaggle.com/maciejsypetkowski), [Natalia Jaśkowska](https://www.kaggle.com/nataliajakowska), [shiiin9](https://www.kaggle.com/shiiin9), [Sergey Bryansky](https://www.kaggle.com/sggpls), and [Dillon Lue](https://www.kaggle.com/yuritosci).
- **Upstream Dependencies**: Built on [vLLM](https://github.com/vllm-project/vllm) (Apache 2.0) and `Qwen3.8-Flash-Next` (Qwen Community License 1.0). All code in this repository is released under the **MIT License**.

## Citation

```bibtex
@misc{arc2_2026_9th_place,
  title  = {ARC Prize 2026 - ARC-AGI-2: 9th Place Solution (REAP50 3-bit MoE, INT4 KV Cache, and Dual Coding-Agent Harnesses)},
  author = {Sypetkowski, Maciej and Ja{\'s}kowska, Natalia and shiiin9 and Bryansky, Sergey and Lue, Dillon},
  year   = {2026},
  url    = {https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/9th-public-lb-place-writeup}
}
```
