"""Local, append-only-ish record of every remote resource the pipeline created.

Each step reads this file first and skips work that is already done, so `itax run` is safe
to re-run after a crash, a Ctrl-C, or a timeout on a 2-hour alignment job.
"""

from __future__ import annotations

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

    @classmethod
    def load(cls, path: Path) -> PipelineState:
        return cls.model_validate_json(path.read_text()) if path.exists() else cls()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".pipeline-")
        with os.fdopen(fd, "w") as fh:
            json.dump(self.model_dump(), fh, indent=2)
        os.replace(tmp, path)  # atomic: never leave a half-written state file
