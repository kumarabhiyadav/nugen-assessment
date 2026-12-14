"""Typed views over the Nugen v3 API responses we depend on.

Models allow extra fields so an additive server change never breaks the client;
only the fields our pipeline branches on are declared.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class _Model(BaseModel):
    model_config = ConfigDict(extra="allow", protected_namespaces=())


class ResourceStatus(StrEnum):
    CREATED = "CREATED"
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    READY = "READY"
    FAILED = "FAILED"
    STOPPED = "STOPPED"


class DeploymentStatus(StrEnum):
    UNDEPLOYED = "UNDEPLOYED"
    DEPLOYING = "DEPLOYING"
    DEPLOYED = "DEPLOYED"
    UNDEPLOYING = "UNDEPLOYING"


class BaseModelInfo(_Model):
    model_id: str
    parameters: str | None = None
    alignment_ready: bool = False
    inference_ready: bool = False
    type: str | None = None


class Duplicate(_Model):
    filename: str
    document_id: str
    message: str | None = None


class KnowledgeUploadResponse(_Model):
    document_ids: list[str]
    duplicates: list[Duplicate] = []


class StatusResponse(_Model):
    """Shared shape of knowledge / benchmark / alignment / evaluation status endpoints."""

    status: ResourceStatus
    eta_seconds: float | None = None
    queue_position: int | None = None
    pending_before: int | None = None


class BenchmarkCreateResponse(_Model):
    benchmark_id: str
    benchmark_name: str
    status: ResourceStatus = ResourceStatus.QUEUED


class AlignmentCreateResponse(_Model):
    alignment_id: str
    status: ResourceStatus = ResourceStatus.QUEUED
    message: str | None = None


class AlignmentProject(_Model):
    alignment_id: str
    alignment_name: str
    base_model_id: str
    status: ResourceStatus
    model_id: str | None = None
    error: str | None = None
    early_deployable: bool = False
    performance_metrics: dict[str, float | None] | None = None
    evaluation_id: str | None = None


class AlignedModel(_Model):
    model_id: str
    model_name: str
    deployment_status: DeploymentStatus
    base_model_id: str
    alignment_id: str | None = None


class DeploymentStatusResponse(_Model):
    model_id: str
    status: DeploymentStatus
    error: str | None = None


class EvaluationCreateResponse(_Model):
    evaluation_id: str
    status: ResourceStatus
    model_id: str
    benchmark_id: str


class ChatMessage(_Model):
    role: str
    content: str | None = None


class ChatChoice(_Model):
    index: int
    message: ChatMessage
    finish_reason: str | None = None


class Usage(_Model):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletion(_Model):
    id: str
    model: str
    choices: list[ChatChoice]
    usage: Usage | None = None
    confidence_score: float | None = None

    @property
    def text(self) -> str:
        return self.choices[0].message.content or "" if self.choices else ""


class RerankResult(_Model):
    index: int
    relevance_score: float


class RerankResponse(_Model):
    results: list[RerankResult]
