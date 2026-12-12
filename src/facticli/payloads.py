from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from facticli.core.constraints import ResearchConstraints
from facticli.core.contracts import SourceEvidence, SourceGrounding

# Stage inputs are built here as plain dicts so they can be unit-tested and
# diffed without a model call. The two-stage gather -> judge shape avoids
# blind sub-check decomposition and anchoring bias: the gatherer searches
# freely in one context without picking a verdict, and the judge weighs the
# full raw retrieved passages directly from the retrieval journal.

GATHER_FAILED_NOTICE = (
    "Evidence gathering did not run to completion (tool or model failure, or timeout). "
    "This is a missing observation, not evidence of absence. "
    "Return Not Enough Evidence and record the failure in evidence_gaps."
)

# Images travel as separate message parts after the JSON payload (see
# ``llm.stage_input``). The payload names them and says, per stage, how they
# may be used. The block exists only when the claim has images, so text-only
# inputs are unchanged.
IMAGE_NOTICES: dict[str, str] = {
    "gather": (
        "The claim's images are attached after this message, each after a line with its id. What you see in an "
        "image tells you what is being claimed; it is not evidence. When the claim rests on an image, investigate "
        "where and when the image appeared before the claim and whether it shows what the claim says. Evidence "
        "about an image must come from sources your tools returned, cited by URL."
    ),
    "judge": (
        "The claim's images are attached after this message, each after a line with its id, so you can see what "
        "the claim presents. Base the verdict on the retrieved sources, not on your own reading of the images."
    ),
    "extract_claims": (
        "The input also includes the images attached after this message, each after a line with its id. Extract "
        "check-worthy claims stated in them (text in the image) and claims the input makes about them (what an "
        "image is presented as showing). For such a claim, source_fragment quotes the text in the image or the "
        "passage of input_text that presents the image."
    ),
}
REVERSE_IMAGE_SEARCH_NOTICE = (
    "reverse_image_search(image_id) lists pages that show the same or a similar image, with publication dates. "
    "Use it to find where and when an image appeared before the claim and what it was said to show there."
)


def images_payload(stage: str, image_ids: list[str], *, searchable_ids: list[str] | None = None) -> dict[str, Any]:
    """The ``images`` block of a stage payload; ``searchable_ids`` lists images reverse image search can take."""
    block: dict[str, Any] = {"ids": list(image_ids), "instruction": IMAGE_NOTICES[stage]}
    if searchable_ids is not None:
        block["reverse_image_search"] = {"image_ids": list(searchable_ids), "instruction": REVERSE_IMAGE_SEARCH_NOTICE}
    return block


def with_images(payload: dict[str, Any], images: dict[str, Any] | None) -> dict[str, Any]:
    """Insert an ``images`` block right after the claim or input text; unchanged when there is none."""
    if not images:
        return payload
    result: dict[str, Any] = {}
    for key, value in payload.items():
        result[key] = value
        if key in ("claim", "input_text"):
            result["images"] = images
    if "images" not in result:
        result["images"] = images
    return result


def constraints_payload(constraints: ResearchConstraints | None) -> dict[str, Any] | None:
    """Render active retrieval constraints for the gather prompt."""
    if constraints is None or not (constraints.claim_date or constraints.blocked_domains):
        return None
    return {
        "evidence_cutoff_date": constraints.claim_date,
        "blocked_domains": list(constraints.blocked_domains),
        "instruction": (
            "Only use evidence published on or before the cutoff date (if set). "
            "Never cite or rely on sources from the blocked domains; these are "
            "fact-checking sites excluded to keep the verdict independent."
        ),
    }


def dated(payload: dict[str, Any], constraints: ResearchConstraints | None) -> dict[str, Any]:
    """Put the date the claim is evaluated as of in front of a stage payload."""
    if constraints is None or not constraints.reference_date:
        return payload
    return {"reference_date": constraints.reference_date, **payload}


def _unmatched_marker(source: SourceEvidence) -> dict[str, str]:
    """Flag a cited URL that was not in the search results."""
    return {"grounding": SourceGrounding.UNMATCHED.value} if source.grounding == SourceGrounding.UNMATCHED else {}


def gather_payload(
    *,
    claim: str,
    max_aspects: int,
    search_provider: str,
    constraints: ResearchConstraints | None,
    tool_call_budget: int,
) -> dict[str, Any]:
    """Input for the single massive-context evidence gatherer."""
    payload: dict[str, Any] = {
        "claim": claim,
        "requirements": {
            "max_aspects": max_aspects,
            "must_use_search_tool": True,
            "tool_call_budget": tool_call_budget,
            "preferred_provider": search_provider,
            "snippets_verbatim": True,
        },
    }
    constraints_block = constraints_payload(constraints)
    if constraints_block:
        payload["constraints"] = constraints_block
    return payload


def judge_payload(
    *,
    claim: str,
    sources: Sequence[SourceEvidence],
    retrieved_texts: Sequence[str],
    investigation_gaps: Sequence[str] = (),
    gather_failed: str | None = None,
    cut_short: str | None = None,
) -> dict[str, Any]:
    """Unanchored full-context judge input: raw retrieved passages per source, no draft verdict."""
    source_table: list[dict[str, Any]] = []
    for index, source in enumerate(sources, start=1):
        raw_text = retrieved_texts[index - 1] if index - 1 < len(retrieved_texts) else ""
        row: dict[str, Any] = {
            "id": f"S{index}",
            "title": source.title,
            "url": source.url,
            "publisher": source.publisher,
            "published_at": source.published_at,
            "tier": source.tier.value if source.tier else None,
            "snippet": source.snippet,
            "retrieved_text": raw_text or source.snippet,
            **_unmatched_marker(source),
        }
        source_table.append(row)

    payload: dict[str, Any] = {
        "claim": claim,
        "retrieved_sources": source_table,
        "citation_rule": (
            "Reference sources in justification and key_points by their id in square brackets, "
            "e.g. [S2]. Sentences without a source id must be explicitly marked as inference."
        ),
    }
    if investigation_gaps:
        payload["investigation_gaps"] = list(investigation_gaps)
    if cut_short:
        payload["gather_stop_reason"] = cut_short
    if gather_failed:
        payload["gather_failed_reason"] = gather_failed
        payload["gather_failed_notice"] = GATHER_FAILED_NOTICE
    return payload


def extraction_payload(*, input_text: str, max_claims: int) -> dict[str, Any]:
    return {
        "input_text": input_text,
        "requirements": {
            "max_claims": max_claims,
            "decontextualized": True,
            "atomic_claims": True,
            "maximize_checkworthy_coverage": True,
            "only_directly_mentioned_facts": True,
            "detect_and_report_language": True,
            "write_output_in_input_language": True,
            "preserve_original_diacritics": True,
        },
    }
