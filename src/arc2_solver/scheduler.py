"""FIFO shuffled task scheduler with two-pass ordering and 11h/12h admission cutoff."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
import time

from .config import AdmissionConfig
from .voting import split_job_id


@dataclass(frozen=True)
class ScheduledJob:
    """Single task pass scheduled on the shared inference pool."""

    job_id: str
    task_id: str
    pass_number: int


class TaskAdmission:
    """Enforces the new-work cutoff before the wall-clock deadline (default 11h of 12h)."""

    def __init__(self, started_at: float, config: AdmissionConfig) -> None:
        self.started_at = started_at
        self.config = config
        self.cutoff_epoch = (
            started_at + config.wall_seconds - config.stop_new_tasks_before_deadline_seconds
        )
        self.deadline_epoch = started_at + config.wall_seconds - config.saving_margin_seconds

    def can_admit(self, now: float | None = None) -> bool:
        current = time.time() if now is None else now
        return current < self.cutoff_epoch

    def remaining_seconds(self, now: float | None = None) -> float:
        current = time.time() if now is None else now
        return max(0.0, self.deadline_epoch - current)


class TwoPassScheduler:
    """Schedules shuffled Pass 1 jobs first, unlocking each task's Pass 2 upon Pass 1 completion.

    Guarantees `same_task_pass_overlap = False`: a task's Pass 2 never runs concurrently with
    its own Pass 1, while Pass 2 begins immediately as soon as Pass 1 terminates (regardless
    of Pass 1's output).
    """

    def __init__(self, task_ids: list[str], *, shuffle_seed: int = 201) -> None:
        ordered = sorted(task_ids)
        random.Random(shuffle_seed).shuffle(ordered)
        self._pass1_queue: deque[ScheduledJob] = deque(
            ScheduledJob(job_id=f"{tid}__pass1", task_id=tid, pass_number=1) for tid in ordered
        )
        self._pass2_queue: deque[ScheduledJob] = deque()
        self._active_tasks: set[str] = set()
        self._completed_jobs: set[str] = set()
        self._planned_count = 2 * len(ordered)

    @property
    def planned_jobs(self) -> int:
        return self._planned_count

    @property
    def completed_jobs(self) -> int:
        return len(self._completed_jobs)

    @property
    def pending_count(self) -> int:
        return len(self._pass1_queue) + len(self._pass2_queue)

    def next_job(self) -> ScheduledJob | None:
        """Pop the next admissible job (Pass 1 priority, then Pass 2 in Pass 1 completion order)."""
        for queue in (self._pass1_queue, self._pass2_queue):
            for _ in range(len(queue)):
                candidate = queue.popleft()
                if candidate.task_id not in self._active_tasks:
                    self._active_tasks.add(candidate.task_id)
                    return candidate
                queue.append(candidate)
        return None

    def mark_complete(self, job_id: str) -> None:
        """Record completion of `job_id`; if it was Pass 1, enqueue the task's Pass 2."""
        task_id, pass_number = split_job_id(job_id)
        self._active_tasks.discard(task_id)
        self._completed_jobs.add(job_id)
        if pass_number == 1:
            self._pass2_queue.append(
                ScheduledJob(job_id=f"{task_id}__pass2", task_id=task_id, pass_number=2)
            )
