"""UUID-mapped PCIe topology pairing for 4x NVIDIA L4 KV-sharded conversation ownership.

In our 4x L4 inference engine, GPUs are grouped into two pairs: logical ranks (0, 1) and
(2, 3). Each conversation is owned by one GPU, with its attention KV split across its pair.
This module parses `nvidia-smi topo -m` and reorders `CUDA_VISIBLE_DEVICES` by GPU UUID so
each pair has the lowest possible PCIe hop class (PIX < PXB < PHB < NODE < SYS).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

PCI_DISTANCE_RANK: dict[str, int] = {
    "PIX": 0,   # Single PCIe bridge
    "PXB": 1,   # Multiple PCIe bridges (no host bridge)
    "PHB": 2,   # PCIe Host Bridge
    "NODE": 3,  # Same NUMA node
    "SYS": 4,   # Cross-NUMA / QPI / UPI
}

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def select_topology_pairs(
    topo_matrix_text: str,
    indices: list[int],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Choose the two disjoint GPU pairs minimizing worst PCIe path class, then sum."""
    if len(indices) != 4 or len(set(indices)) != 4:
        raise ValueError("Expected exactly four distinct GPU indices")
    labels = [f"GPU{i}" for i in indices]
    lines = [
        line.split()
        for line in _ANSI_RE.sub("", topo_matrix_text).splitlines()
        if line.strip()
    ]
    header = next(row for row in lines if all(label in row for label in labels))
    rows = {row[0]: row[1:] for row in lines if row[0] in labels}

    def distance(a: int, b: int) -> int:
        fwd = rows[f"GPU{a}"][header.index(f"GPU{b}")]
        rev = rows[f"GPU{b}"][header.index(f"GPU{a}")]
        if fwd != rev:
            raise ValueError(f"Asymmetric topology matrix between GPU{a} and GPU{b}: {fwd} vs {rev}")
        if fwd not in PCI_DISTANCE_RANK:
            raise ValueError(f"Unrecognized PCIe topology class: {fwd!r}")
        return PCI_DISTANCE_RANK[fwd]

    a, b, c, d = indices
    pairings = [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))]

    def score(pairs: tuple[tuple[int, int], tuple[int, int]]) -> tuple[int, int]:
        costs = [distance(*pair) for pair in pairs]
        return max(costs), sum(costs)

    return min(pairings, key=score)


def configure_gpu_pairs(receipt_path: str | Path | None = None) -> dict[str, Any]:
    """Inspect host 4x GPU topology and reorder `CUDA_VISIBLE_DEVICES` into optimal pairs."""
    report: dict[str, Any] = {
        "policy": "Existing logical device order fallback",
        "original_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "pairing": "Logical ranks (0,1) and (2,3) minimizing worst PCIe hop class",
    }
    try:
        devices = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id", "--format=csv,noheader"],
            text=True,
            timeout=20,
        )
        topology = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True, timeout=20)
        probe = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import json, torch; print('VISIBLE_UUIDS ' + json.dumps([str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())]))",
            ],
            text=True,
            timeout=60,
        )
        visible = json.loads(
            next(
                line.removeprefix("VISIBLE_UUIDS ")
                for line in probe.splitlines()
                if line.startswith("VISIBLE_UUIDS ")
            )
        )
        if len(visible) != 4 or len(set(visible)) != 4:
            raise ValueError("Expected four unique visible CUDA UUIDs")
        rows = [line.split(",") for line in devices.splitlines() if line.strip()]
        by_uuid = {row[1].strip(): int(row[0].strip()) for row in rows}
        indices = [by_uuid[uuid] for uuid in visible]
        pairs = select_topology_pairs(topology, indices)
        uuid_for = dict(zip(indices, visible, strict=True))
        order = [uuid_for[idx] for pair in pairs for idx in pair]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(order)
        report.update(
            policy="Minimum worst PCIe path class, then total; stable ties",
            physical_pairs=[list(p) for p in pairs],
            logical_rank_uuids=order,
            effective_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
        )
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, StopIteration) as exc:
        report["fallback_reason"] = f"{type(exc).__name__}: {exc}"

    if receipt_path is not None:
        target = Path(receipt_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
