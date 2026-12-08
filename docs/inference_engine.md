# Inference Engine Architecture (4x NVIDIA L4)

Our core finding on ARC-AGI-2 was that **Qwen3.8-Flash-Next** solves difficult ARC tasks reliably when given long test-time reasoning budgets (up to **262,144 tokens** per conversation). Under Kaggle's strict **4x NVIDIA L4 (~22 GiB usable VRAM each) / 12-hour** compute envelope, accuracy is directly governed by **concurrent decoding throughput** without degrading reasoning fidelity.

## Memory & Compute Budget Breakdown

1. **REAP50 Expert Pruning (50% Reduction)**
   - Pruned routed MoE experts from **512 to 256 per layer** using REAP, packaged as a pinned, SHA-256-verified checkpoint ([`yuritosci/flash-next-reap50`](https://www.kaggle.com/models/yuritosci/flash-next-reap50)).
   - Combined with **TP4 + EP4** (64 experts per GPU, round-robin placement).
2. **Mixed Low-Bit Weights**
   - **3-bit routed experts** accelerated with patched **Humming MoE** CUDA kernels compiled for Ada Lovelace (`sm89`).
   - **FP8 (E4M3)** preconverted N-gram embeddings with CPU offloading (`engram_config.cpu_offload = true`).
3. **INT4 KV & Indexer Caches (~4.7M Tokens Capacity)**
   - Both main attention KV cache and indexer KV cache use **INT4 affine per-group-64 quantization** (`int4_qsa_affine_group64`).
   - Allocates **8.05 GiB per GPU** (`8,647,401,472` bytes), supporting **~4.7M concurrent KV tokens** across the 4 GPUs.
4. **PCIe-Minimal GPU Pair Sharding (`arc2_solver.serving.topology`)**
   - Logical GPUs are grouped into pairs **(0, 1)** and **(2, 3)** by minimizing the worst-case PCIe path class (`PIX < PXB < PHB < NODE < SYS`) parsed from `nvidia-smi topo -m`.
   - Each conversation is owned by one GPU: its attention KV is sharded across its GPU pair, its indexer cache stays on the owner GPU, and linear-attention states live across all 4 GPUs — avoiding cross-pair KV/indexer copies.
5. **Retained Task Slots & Host-RAM KV Offloading (`arc2_solver.serving.task_slots`)**
   - Up to **240 stateful conversation slots**, each supporting **262,144 tokens** of exact append-only history (no prefix re-tokenization between turns).
   - Under VRAM pressure, slots currently blocked on Python tool calls are offloaded to host RAM first (**~15.8 GiB/GPU**), followed by the smallest slot that frees enough blocks.
   - Restoration prioritizes earlier-pass conversations, then the longest ready conversation that fits in VRAM.
6. **CPU-Offloaded Vision Pipeline (`arc2_solver.images`)**
   - Every ARC grid (1x1 up to 30x30) is rendered into an exact **65,536-pixel** factor-32-aligned canvas (`64` visual tokens) using integer cell enlargement and white padding (zero interpolation).
   - PNG decoding and vision encoding execute on the CPU to preserve GPU VRAM and compute exclusively for autoregressive decoding.
7. **CUDA Graphs & Measured Performance**
   - `FULL_AND_PIECEWISE` CUDA graphs across 32 capture sizes up to 512 tokens.
   - **Startup + model loading**: ~16 minutes.
   - **Sustained decode throughput**: **~700 generated tokens/sec** over the full 12-hour run (**25.97M total generated tokens**).
