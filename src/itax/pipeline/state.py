"""Local, append-only-ish record of every remote resource the pipeline created.

Each step reads this file first and skips work that is already done, so `itax run` is safe
to re-run after a crash, a Ctrl-C, or a timeout on a 2-hour alignment job.

Several `itax` processes may run at once (e.g. deploying one model while aligning another),
so `save` takes an exclusive file lock and merges with what is on disk instead of
overwriting it: a long-lived process never clobbers ids written by a shorter one.
"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field


class AlignmentRecord(BaseModel):
    alignment_id: str
    base_model_id: str
    benchmark_id: str | None = None
    model_id: str | None = None
    status: str = "QUEUED"
    evaluations: dict[str, str] = Field(default_factory=dict)  # benchmark tag -> evaluation_id


class PipelineState(BaseModel):
    documents: dict[str, str] = Field(default_factory=dict)  # file name -> document_id
    documents_ready: bool = False
    benchmarks: dict[str, str] = Field(default_factory=dict)  # tag -> benchmark_id
    alignments: dict[str, AlignmentRecord] = Field(default_factory=dict)  # tag -> record
    failed_alignments: list[AlignmentRecord] = Field(default_factory=list)  # audit trail

    @classmethod
    def load(cls, path: Path) -> PipelineState:
        return cls.model_validate_json(path.read_text()) if path.exists() else cls()

    def merge(self, disk: PipelineState) -> PipelineState:
        """Combine on-disk state with ours; ours wins, but nothing known on disk is lost."""
        failed = {r.alignment_id: r for r in [*disk.failed_alignments, *self.failed_alignments]}
        alignments = {t: r for t, r in disk.alignments.items() if r.alignment_id not in failed}
        for tag, rec in self.alignments.items():
            old = disk.alignments.get(tag)
            if old and old.alignment_id == rec.alignment_id:
                rec = rec.model_copy(
                    update={
                        "model_id": rec.model_id or old.model_id,
                        "evaluations": {**old.evaluations, **rec.evaluations},
                    }
                )
            alignments[tag] = rec
        return PipelineState(
            documents={**disk.documents, **self.documents},
            documents_ready=self.documents_ready,
            benchmarks={**disk.benchmarks, **self.benchmarks},
            alignments=alignments,
            failed_alignments=list(failed.values()),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with (path.parent / ".pipeline.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            merged = self.merge(PipelineState.load(path))
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".pipeline-")
            with os.fdopen(fd, "w") as fh:
                json.dump(merged.model_dump(), fh, indent=2)
            os.replace(tmp, path)  # atomic: never leave a half-written state file
        # Adopt other processes' updates in place (callers hold references to our records).
        self.documents, self.benchmarks = merged.documents, merged.benchmarks
        self.failed_alignments = merged.failed_alignments
        for tag, rec in merged.alignments.items():
            mine = self.alignments.get(tag)
            if mine is not None and mine.alignment_id == rec.alignment_id:
                mine.model_id, mine.evaluations = rec.model_id, rec.evaluations
            else:
                self.alignments[tag] = rec
