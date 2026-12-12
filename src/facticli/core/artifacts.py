from __future__ import annotations

from pydantic import BaseModel, Field

from .constraints import ResearchConstraints
from .contracts import AspectFinding, FactCheckReport, SourceEvidence, VerdictSynthesis
from .images import ClaimImage
from .retrieval import RetrievalRecord, RetrievalSummary
from .usage import StageUsageEvent, UsageSummary


class GatherArtifact(BaseModel):
    """Debug artifact for the gather stage, including attempts, errors, and retrieval receipts."""
    attempts: int = 0
    errors: list[str] = Field(default_factory=list)
    error_kinds: list[str] = Field(
        default_factory=list,
        description="ErrorKind value per failed attempt, aligned with `errors`.",
    )
    findings: list[AspectFinding] = Field(default_factory=list)
    removed_sources: list[SourceEvidence] = Field(default_factory=list)
    retrieval: list[RetrievalRecord] = Field(
        default_factory=list,
        description="Receipts for every search run or refused during gathering, across attempts (no retrieved text).",
    )


class RunArtifacts(BaseModel):
    """Aggregated per-run artifacts used for inspection and auditing."""
    claim: str
    normalized_claim: str
    claim_id: str | None = None
    images: list[ClaimImage] = Field(
        default_factory=list,
        description="The claim's images (id, source, type, size, hash, public URL); the image bytes are not stored.",
    )
    constraints: ResearchConstraints | None = None
    gather: GatherArtifact = Field(default_factory=GatherArtifact)
    verdict_raw: VerdictSynthesis | None = None
    report_final: FactCheckReport | None = None
    started_at: str | None = None
    duration_seconds: float | None = None
    usage_events: list[StageUsageEvent] = Field(default_factory=list)
    usage_summary: UsageSummary | None = None
    stage_models: dict[str, str] = Field(
        default_factory=dict,
        description="Resolved model per stage.",
    )
    stage_efforts: dict[str, str] = Field(
        default_factory=dict,
        description="Reasoning effort requested per stage; the provider decides whether it is honoured.",
    )
    retrieval_summary: RetrievalSummary | None = Field(
        default=None,
        description="Tool-call counts over the whole run (searches, pages opened, cache hits, refusals).",
    )
    unresolved_citations: list[int] = Field(
        default_factory=list,
        description="[S#] numbers cited in the judge's prose that point at no row of the source table.",
    )
