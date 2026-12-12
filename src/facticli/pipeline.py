"""Fact-check pipeline (gather -> unanchored full-context judge) and claim extraction.

Each stage is one ``StageRunner`` call. Everything around the calls is
deterministic harness code: bounded evidence gathering with retries and a
timeout, provenance (grounding) and authority tiers on sources, the leakage
filter, full retrieved passages passed from the retrieval journal to the
unanchored judge, and the run artifacts.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from facticli.config import SEARCH_CAP_FACTOR, ClaimExtractionRuntimeConfig, FactCheckRuntimeConfig
from facticli.core.artifacts import GatherArtifact, RunArtifacts
from facticli.core.constraints import (
    FACT_CHECK_DOMAINS,
    ResearchConstraints,
    activate_constraints,
    deactivate_constraints,
    get_constraints,
    is_blocked_url,
    normalize_claim_date,
    violates_date_cutoff,
)
from facticli.core.contracts import (
    AspectFinding,
    ClaimExtractionResult,
    EvidenceSignal,
    FactCheckReport,
    FindingStatus,
    GatheredEvidence,
    SourceEvidence,
    SourceGrounding,
    StopReason,
    VerdictSynthesis,
)
from facticli.core.errors import ErrorKind, classify_exception, describe_exception, is_fatal
from facticli.core.grounding import ground_finding, ground_sources, unresolved_citation_ids
from facticli.core.images import ClaimImage, activate_images, deactivate_images, get_images
from facticli.core.normalize import normalize_source_url, normalize_text_list
from facticli.core.retrieval import RetrievalJournal, activate_journal, deactivate_journal, get_journal, summarize_retrieval
from facticli.core.search_cache import SearchCache
from facticli.core.source_quality import assign_source_tiers
from facticli.core.usage import activate_usage_log, deactivate_usage_log, summarize_usage
from facticli.llm import StageRunner, build_search_tools, configure_client, resolve_endpoint
from facticli.payloads import (
    dated,
    extraction_payload,
    gather_payload,
    images_payload,
    judge_payload,
    with_images,
)

# Error kinds that re-running the same request cannot fix; the gather stage
# fails without further attempts. Fatal kinds (auth, quota, not found) abort
# the run instead of handing the judge a claim with no evidence.
_NO_RETRY_KINDS: frozenset[ErrorKind] = frozenset(
    {ErrorKind.FORBIDDEN, ErrorKind.BAD_REQUEST, ErrorKind.CONTEXT_OVERFLOW, ErrorKind.REFUSAL}
)

Progress = Callable[[str], None]


class Stage(Protocol):
    """What the pipeline needs from a model stage (``StageRunner`` or a test fake)."""

    async def run(self, payload: dict[str, Any], images: Sequence[ClaimImage] = ()) -> tuple[Any, bool]: ...


@dataclass
class FactCheckRun:
    """Everything one fact-check run produced."""
    claim: str
    findings: list[AspectFinding]
    report: FactCheckReport
    artifacts: RunArtifacts


# --- deterministic helpers ---------------------------------------------------


def failed_finding(claim: str, *, reason: str, attempts: int) -> AspectFinding:
    """Placeholder finding when evidence gathering could not complete: a missing observation."""
    return AspectFinding(
        aspect_id="gather_failed",
        question=f"Is this claim accurate: {claim}",
        signal=EvidenceSignal.INSUFFICIENT,
        summary=f"Evidence gathering failed after {attempts} attempt(s): {reason}",
        confidence=0.0,
        sources=[],
        caveats=["Evidence gathering failed; this is a missing observation, not evidence of absence."],
        status=FindingStatus.FAILED,
        failure_reason=reason,
    )


def filter_sources(sources: list[SourceEvidence]) -> tuple[list[SourceEvidence], list[SourceEvidence]]:
    """Split sources into (kept, removed) under the active domain blocklist and date cutoff."""
    constraints = get_constraints()
    if constraints is None or (not constraints.blocked_domains and not constraints.claim_date):
        return sources, []
    kept: list[SourceEvidence] = []
    removed: list[SourceEvidence] = []
    for source in sources:
        if is_blocked_url(source.url, constraints.blocked_domains) or violates_date_cutoff(
            source.published_at, constraints.claim_date
        ):
            removed.append(source)
        else:
            kept.append(source)
    return kept, removed


def apply_source_constraints(finding: AspectFinding, artifact: GatherArtifact) -> AspectFinding:
    """Drop sources from blocked domains or after the claim date; record them in the artifact."""
    kept, removed = filter_sources(finding.sources)
    if not removed:
        return finding
    artifact.removed_sources.extend(removed)
    caveat = (
        f"{len(removed)} source(s) removed by retrieval constraints "
        "(fact-checking domain blocklist or evidence date cutoff)."
    )
    return finding.model_copy(update={"sources": kept, "caveats": [*finding.caveats, caveat]})


def merge_sources(top_sources: list[SourceEvidence], findings: list[AspectFinding]) -> list[SourceEvidence]:
    """Deduplicate sources by normalized URL, preferring a traced and tiered copy.

    Top-level sources come first, then any additional finding sources, so
    position ``n`` in the result is source id ``S{n}`` of the judge's table.
    """
    combined: list[SourceEvidence] = []
    seen: dict[str, int] = {}

    def add(source: SourceEvidence) -> None:
        normalized = normalize_source_url(source.url)
        if not normalized:
            return
        if normalized in seen:
            existing = combined[seen[normalized]]
            traced = existing.grounding == SourceGrounding.UNMATCHED and source.grounding not in (
                None,
                SourceGrounding.UNMATCHED,
            )
            if traced or (existing.tier is None and source.tier is not None):
                combined[seen[normalized]] = source
            return
        seen[normalized] = len(combined)
        combined.append(source)

    for source in top_sources:
        add(source)
    for finding in findings:
        for source in finding.sources:
            add(source)
    return combined


def resolve_blocked_domains(config: FactCheckRuntimeConfig) -> tuple[str, ...]:
    """Fact-checker blocklist (when enabled) plus extra domains, lowercased and deduplicated."""
    domains = [*(FACT_CHECK_DOMAINS if config.block_fact_checkers else ()), *config.blocked_domains]
    unique: dict[str, None] = {}
    for domain in domains:
        normalized = domain.strip().lower()
        if normalized:
            unique.setdefault(normalized)
    return tuple(unique)


def save_artifacts(artifacts: RunArtifacts, output_dir: str) -> Path:
    """Write one run's artifacts as ``run_<utc stamp>_<claim id or hash>_<random>.json``."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    claim_key = (
        str(artifacts.claim_id)
        if artifacts.claim_id is not None
        else hashlib.sha1(artifacts.normalized_claim.encode("utf-8")).hexdigest()[:10]
    )
    path = directory / f"run_{stamp}_{claim_key}_{uuid.uuid4().hex[:6]}.json"
    path.write_text(artifacts.model_dump_json(indent=2), encoding="utf-8")
    return path


def _truncate(value: str, max_length: int = 140) -> str:
    normalized = " ".join(value.split())
    return normalized if len(normalized) <= max_length else normalized[: max_length - 3] + "..."


# --- fact-check pipeline -----------------------------------------------------


class FactChecker:
    """Two-stage fact-checker: massive-context gather -> unanchored full-context judge."""

    def __init__(
        self,
        config: FactCheckRuntimeConfig,
        *,
        gatherer: Stage,
        judge: Stage,
        stage_models: dict[str, str] | None = None,
        artifacts_dir: str | None = None,
    ) -> None:
        self.config = config
        self.gatherer = gatherer
        self.judge = judge
        self.stage_models = dict(stage_models or {})
        self.artifacts_dir = artifacts_dir
        self.blocked_domains = resolve_blocked_domains(config)
        # Hard search cap, above the budget the gatherer is told to plan for.
        self.search_cap = SEARCH_CAP_FACTOR * config.tool_call_budget

    async def check_claim(
        self,
        claim: str,
        progress: Progress | None = None,
        *,
        claim_id: str | int | None = None,
        claim_date: str | None = None,
        images: Sequence[ClaimImage] = (),
    ) -> FactCheckRun:
        """Run gather -> judge on one claim.

        ``claim_date`` (YYYY-MM-DD or D-M-YYYY) is the evidence cutoff; a value
        that does not parse raises instead of running without the cutoff.
        ``images`` are part of the claim; both stages see them (``facticli.core.images``).
        """
        say = progress or (lambda _line: None)
        normalized_claim = claim.strip()
        if not normalized_claim:
            raise ValueError("Claim is empty.")
        started = datetime.now(timezone.utc)
        normalized_date = normalize_claim_date(claim_date)
        if claim_date is not None and str(claim_date).strip() and normalized_date is None:
            raise ValueError(
                f"Unparseable claim date {claim_date!r}: expected YYYY-MM-DD or D-M-YYYY. "
                "The evidence cutoff cannot be applied."
            )
        constraints = ResearchConstraints(
            claim_id=str(claim_id) if claim_id is not None else None,
            claim_date=normalized_date,
            blocked_domains=list(self.blocked_domains),
            reference_date=normalized_date or started.date().isoformat(),
        )
        artifacts = RunArtifacts(
            claim=claim,
            normalized_claim=normalized_claim,
            claim_id=constraints.claim_id,
            images=list(images),
            constraints=constraints,
            started_at=started.isoformat(),
            stage_models=self.stage_models,
            stage_efforts=dict(self.config.stage_efforts),
        )

        usage_log, usage_token = activate_usage_log()
        constraints_token = activate_constraints(constraints)
        images_token = activate_images(images)
        start = time.monotonic()
        try:
            say(f"[progress] Starting fact-check: {normalized_claim}")
            findings, sources, retrieved_texts, gather_gaps, stop_reason, failure = await self._gather(
                normalized_claim, artifacts, say
            )
            report = await self._judge(
                normalized_claim,
                findings,
                sources,
                retrieved_texts,
                gather_gaps,
                stop_reason,
                failure,
                artifacts,
                say,
            )
        finally:
            deactivate_images(images_token)
            deactivate_constraints(constraints_token)
            deactivate_usage_log(usage_token)
            artifacts.duration_seconds = time.monotonic() - start
            artifacts.usage_events = usage_log.events
            artifacts.usage_summary = summarize_usage(usage_log.events)
            if artifacts.gather.retrieval:
                artifacts.retrieval_summary = summarize_retrieval(artifacts.gather.retrieval)

        if self.artifacts_dir:
            save_artifacts(artifacts, self.artifacts_dir)
        say("[progress] Fact-check run completed.")
        return FactCheckRun(claim=normalized_claim, findings=findings, report=report, artifacts=artifacts)

    async def _gather(
        self, claim: str, artifacts: RunArtifacts, say: Progress
    ) -> tuple[list[AspectFinding], list[SourceEvidence], list[str], list[str], StopReason | None, str | None]:
        """Gather neutral evidence in one context with retries; fatal errors abort the run."""
        say("[progress] Gathering evidence...")
        artifact = artifacts.gather
        timeout = self.config.research_timeout_seconds or None
        last_error: Exception | None = None

        for _attempt in range(1 + max(0, self.config.research_retry_attempts)):
            artifact.attempts += 1
            journal = RetrievalJournal(search_cap=self.search_cap)
            journal_token = activate_journal(journal)
            try:
                task = self._gather_once(claim)
                raw, stop = await (asyncio.wait_for(task, timeout=timeout) if timeout else task)

                # Provenance and authority tiers first, on the sources exactly as returned.
                raw_findings: list[AspectFinding] = []
                filtered_findings: list[AspectFinding] = []
                for finding in raw.findings[: max(1, self.config.max_checks)]:
                    grounded = ground_finding(finding, journal)
                    tiered = grounded.model_copy(
                        update={"sources": assign_source_tiers(grounded.sources), "stop_reason": stop}
                    )
                    raw_findings.append(tiered)
                    filtered_findings.append(apply_source_constraints(tiered, artifact))
                artifact.findings = raw_findings  # unfiltered, for leakage audits

                top_sources = assign_source_tiers(ground_sources(raw.sources, journal))
                kept_top, removed_top = filter_sources(top_sources)
                artifact.removed_sources.extend(removed_top)

                merged_sources = merge_sources(kept_top, filtered_findings)
                max_chars = self.config.max_judge_source_chars
                retrieved_texts = [
                    "\n---\n".join(dict.fromkeys(text for text in journal.sightings(source.url) if text))[:max_chars]
                    for source in merged_sources
                ]
                gaps = normalize_text_list(raw.evidence_gaps, max_items=12)

                cut = f" | cut short: {stop.value}" if stop else ""
                say(f"[progress] Gathered {len(merged_sources)} source(s) across {len(filtered_findings)} aspect(s){cut}")
                for finding in filtered_findings:
                    say(f"  - [{finding.aspect_id}] {finding.signal.value} | {_truncate(finding.summary)}")
                return filtered_findings, merged_sources, retrieved_texts, gaps, stop, None
            except Exception as exc:
                last_error = exc
                kind = classify_exception(exc)
                artifact.errors.append(f"{type(exc).__name__}: {exc}")
                artifact.error_kinds.append(kind.value)
                if is_fatal(kind):
                    raise
                if kind in _NO_RETRY_KINDS:
                    break
            finally:
                deactivate_journal(journal_token)
                artifact.retrieval.extend(journal.records)

        assert last_error is not None
        reason = describe_exception(last_error)
        failed = failed_finding(claim, reason=reason, attempts=artifact.attempts)
        artifact.findings = [failed]
        say(f"[progress] Evidence gathering failed: {reason}")
        return [failed], [], [], [], None, reason

    async def _gather_once(self, claim: str) -> tuple[GatheredEvidence, StopReason | None]:
        constraints = get_constraints()
        payload = gather_payload(
            claim=claim,
            max_aspects=self.config.max_checks,
            search_provider=self.config.search_provider,
            constraints=constraints,
            tool_call_budget=self.config.tool_call_budget,
        )
        images = get_images()
        if images:
            searchable = (
                [image.image_id for image in images if image.public_url] if self.config.reverse_image_search else None
            )
            payload = with_images(
                payload, images_payload("gather", [image.image_id for image in images], searchable_ids=searchable)
            )
        gathered, wrapped_up = await self.gatherer.run(dated(payload, constraints), images=images)
        gathered = gathered.without_harness_fields()
        journal = get_journal()
        if wrapped_up:
            stop: StopReason | None = StopReason.TURN_LIMIT
        elif journal is not None and journal.refusals:
            stop = StopReason.SEARCH_CAP
        else:
            stop = None
        return gathered, stop

    async def _judge(
        self,
        claim: str,
        findings: list[AspectFinding],
        sources: list[SourceEvidence],
        retrieved_texts: list[str],
        gather_gaps: list[str],
        stop_reason: StopReason | None,
        gather_failed: str | None,
        artifacts: RunArtifacts,
        say: Progress,
    ) -> FactCheckReport:
        """Unanchored compact judge over full retrieved passages; harness attaches findings and sources."""
        say("[progress] Synthesizing final verdict...")
        images = get_images()
        payload = with_images(
            judge_payload(
                claim=claim,
                sources=sources,
                retrieved_texts=retrieved_texts,
                investigation_gaps=gather_gaps,
                gather_failed=gather_failed,
                cut_short=stop_reason.value if stop_reason else None,
            ),
            images_payload("judge", [image.image_id for image in images]) if images else None,
        )
        synthesis, _ = await self.judge.run(dated(payload, get_constraints()), images=images)
        artifacts.verdict_raw = synthesis

        report = FactCheckReport(
            claim=claim,
            verdict=synthesis.verdict,
            verdict_confidence=synthesis.verdict_confidence,
            justification=synthesis.justification,
            key_points=normalize_text_list(synthesis.key_points, max_items=12),
            counter_argument=synthesis.counter_argument,
            evidence_gaps=normalize_text_list(synthesis.evidence_gaps, max_items=12),
            findings=findings,
            sources=sources,
        )
        artifacts.report_final = report
        artifacts.unresolved_citations = unresolved_citation_ids(
            [report.justification, *report.key_points, report.counter_argument],
            source_count=len(report.sources),
        )
        say(f"[progress] Verdict: {report.verdict.value} (confidence {report.verdict_confidence:.2f})")
        return report


def build_fact_checker(config: FactCheckRuntimeConfig, *, artifacts_dir: str | None = None) -> FactChecker:
    """Wire the two stages (gather -> judge) to the configured endpoint, models, and search tool."""
    if config.search_cache_dir and config.search_provider not in ("brave", "exa"):
        raise ValueError(
            "--search-cache-dir records Brave or Exa responses and needs --search-provider brave or exa: "
            "hosted OpenAI search runs inside the provider."
        )
    endpoint = resolve_endpoint(requested_model=config.model, base_url=config.base_url)
    configure_client(endpoint, max_retries=config.model_retry_attempts)
    models = {stage: config.model_for(stage, endpoint.model) for stage in ("gather", "judge")}
    tools = build_search_tools(
        search_provider=config.search_provider,
        search_context_size=config.search_context_size,
        max_chars_per_field=config.max_chars_per_result_field,
        max_total_chars=config.max_tool_output_chars,
        search_results_per_query=config.search_results_per_query,
        cache=SearchCache(config.search_cache_dir) if config.search_cache_dir else None,
        reverse_image_search=config.reverse_image_search,
    )

    def runner(name: str, stage: str, output_type: type[Any], stage_tools: list[Any] | None = None) -> StageRunner:
        return StageRunner(
            name=name,
            stage=stage,
            output_type=output_type,
            model=models[stage],
            max_turns=config.max_turns,
            reasoning_effort=config.effort_for(stage),
            tools=stage_tools or (),
            service_tier=config.service_tier,
        )

    return FactChecker(
        config,
        gatherer=runner("evidence_gatherer", "gather", GatheredEvidence, tools),
        judge=runner("veracity_judge", "judge", VerdictSynthesis),
        stage_models=models,
        artifacts_dir=artifacts_dir,
    )


# --- claim extraction ----------------------------------------------------------


class ClaimExtractor:
    """Extracts check-worthy, decontextualized claims from free text."""

    def __init__(self, stage: Stage, *, max_claims: int) -> None:
        self.stage = stage
        self.max_claims = max_claims

    async def extract_claims(self, input_text: str, images: Sequence[ClaimImage] = ()) -> ClaimExtractionResult:
        """Extract claims from the text and, when given, the images that come with it."""
        normalized_text = input_text.strip()
        if not normalized_text and not images:
            raise ValueError("Input text is empty.")
        payload = with_images(
            extraction_payload(input_text=normalized_text, max_claims=self.max_claims),
            images_payload("extract_claims", [image.image_id for image in images]) if images else None,
        )
        extraction, _ = await self.stage.run(payload, images=images)
        extraction.input_text = normalized_text
        extraction.detected_language = extraction.detected_language.strip().lower()
        extraction.claims = extraction.claims[: self.max_claims]
        seen_ids: set[str] = set()
        for index, claim in enumerate(extraction.claims, start=1):
            if not claim.claim_id.strip():
                claim.claim_id = f"claim_{index}"
            if claim.claim_id in seen_ids:
                claim.claim_id = f"{claim.claim_id}_{index}"
            seen_ids.add(claim.claim_id)
        return extraction


def build_claim_extractor(config: ClaimExtractionRuntimeConfig) -> ClaimExtractor:
    endpoint = resolve_endpoint(requested_model=config.model, base_url=config.base_url)
    configure_client(endpoint, max_retries=config.model_retry_attempts)
    stage = StageRunner(
        name="checkworthy_claim_extractor",
        stage="extract_claims",
        output_type=ClaimExtractionResult,
        model=config.model_for("extract_claims", endpoint.model),
        max_turns=config.max_turns,
        reasoning_effort=config.effort_for("extract_claims"),
        service_tier=config.service_tier,
    )
    return ClaimExtractor(stage, max_claims=config.max_claims)
