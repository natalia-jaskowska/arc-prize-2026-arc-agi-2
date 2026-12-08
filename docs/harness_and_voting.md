# Dual-Harness Agentic Strategy & Answer-Blind Voting

## Why Two Independently Developed Harnesses?

Rather than spending the entire 12-hour budget on homogeneous samples from one prompt/tool setup, each ARC-AGI-2 task runs **two independent passes** (`Pass 1: C8`, then `Pass 2: A`) that share the same model, server, and thinking-preserving chat template while differing fundamentally in observation modality, toolset, reasoning effort, and verification style:

1. **Pass 1 (`C8` — Visual + Multi-Tool Workspace)**
   - **Visual-first induction**: Prompt presents training pairs and test inputs strictly as **65,536px PNG images** (~64 visual tokens each), allowing the multimodal encoder to perceive symmetries, connected components, and spatial alignments directly while keeping exact ASCII grids available in `task.json`.
   - **Full software engineering loop**: Persistent Python session (60s), `read`, `write`, `edit`, and `terminal` tools with a compact 1,000-character output cap.
   - **Automatic demonstration checking**: Writing or editing `transform1.py` / `transform2.py` automatically runs `transform(source)` in a clean subprocess on every train pair and writes cell-level mismatch diffs to `test_results{k}.json`.
   - **Controlled thinking**: `xhigh` effort with an **8,192-token thinking cap per turn**, explicit remaining-budget display, and up to **2 candidate grids** per query.

2. **Pass 2 (`A` — Text-First + Persistent Python Only)**
   - **Minimalist code loop**: Up to 4 training pairs shown as compact digit text; remaining training pairs and test inputs live in preloaded Python arrays (`train_in`, `train_out`, `test_in`).
   - **Generous tool feedback**: Single persistent Python tool (30s timeout, **32,000-character** output cap), `medium` effort, uncapped thinking per turn, 64-turn budget, and 1 candidate grid saved via `test_out[i]`.
   - **Strictly independent**: Pass 2 starts with a completely fresh context and never reads Pass 1's workspace or answers.

## Scheduling & Safety Guarantees

- **Shuffled FIFO Queue**: Tasks are deterministically shuffled (`seed=201`). All Pass 1 jobs enter the initial queue; a task's Pass 2 is unlocked immediately upon Pass 1 termination (`same_task_pass_overlap = False`).
- **11-Hour Admission Cutoff**: New conversations stop being admitted 1 hour before the 12-hour Kaggle limit (`39,600s`), allowing active deep-reasoning trajectories to finish cleanly.
- **Incremental Atomic Persistence**: Every completed tool turn triggers an answer-blind vote checkpoint and `fsync` + atomic rename of `submission.json`, ensuring partial progress is never lost on timeout or interruption.

## Answer-Blind Voting Rules (`arc2_solver.voting`)

For each `(task_id, test_index)`:
1. Collect all valid rectangular 1..30 x 1..30 grids (colors `0..9`) across Pass 1 (`attempt_1`, `attempt_2`) and Pass 2 (`attempt_1`).
2. **One vote per distinct grid per pass**: Duplicate identical grids within the same pass count once.
3. **Deterministic ranking key**:
   - `distinct_pass_support` (descending) — consensus grids agreed upon by both harnesses always rank first.
   - `attempt_1_support` (descending) — grids placed in `attempt_1` outrank secondary `attempt_2` fallbacks.
   - `(pass_number, slot_number)` (ascending) — reproducible tie-breaking.
4. Emit the top 2 distinct grids as `attempt_1` and `attempt_2` (duplicating if only one candidate exists to satisfy Kaggle's schema).
