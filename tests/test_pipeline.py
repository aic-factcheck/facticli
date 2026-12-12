from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai

from facticli.config import ClaimExtractionRuntimeConfig, FactCheckRuntimeConfig
from facticli.core.artifacts import GatherArtifact, RunArtifacts
from facticli.core.constraints import (
    ResearchConstraints,
    activate_constraints,
    deactivate_constraints,
    is_blocked_url,
    normalize_claim_date,
    parse_date_loose,
    unwrap_archive_url,
    url_domain,
    violates_date_cutoff,
)
from facticli.core.contracts import (
    AspectFinding,
    CheckworthyClaim,
    ClaimExtractionResult,
    EvidenceSignal,
    FindingStatus,
    GatheredEvidence,
    SourceEvidence,
    SourceGrounding,
    SourceTier,
    VeracityVerdict,
    VerdictSynthesis,
)
from facticli.core.retrieval import RetrievalRecord, get_journal
from facticli.core.usage import activate_usage_log, apply_usage, deactivate_usage_log, summarize_usage, track_usage
from facticli.llm import Endpoint
from facticli.pipeline import (
    ClaimExtractor,
    FactChecker,
    apply_source_constraints,
    build_claim_extractor,
    build_fact_checker,
    merge_sources,
    save_artifacts,
)


def _finding(aspect_id: str, urls: list[str] | None = None, signal: EvidenceSignal = EvidenceSignal.SUPPORTS) -> AspectFinding:
    return AspectFinding(
        aspect_id=aspect_id,
        question=f"Q {aspect_id}",
        signal=signal,
        summary=f"summary {aspect_id}",
        confidence=0.8,
        sources=[SourceEvidence(title=url, url=url, snippet="snip") for url in (urls or [])],
    )


def _gathered(urls: list[str] | None = None, gaps: list[str] | None = None) -> GatheredEvidence:
    urls = urls if urls is not None else ["https://www.reuters.com/world/x", "https://x.com/u/1"]
    finding = _finding("aspect_1", urls)
    return GatheredEvidence(findings=[finding], sources=finding.sources, evidence_gaps=gaps or [])


def _synthesis(**overrides) -> VerdictSynthesis:
    fields = dict(verdict=VeracityVerdict.SUPPORTED, verdict_confidence=0.8, justification="j [S1]", counter_argument="c")
    return VerdictSynthesis(**{**fields, **overrides})


class _Stage:
    """Fake model stage: ``respond(payload)`` returns the output or raises."""

    def __init__(self, respond) -> None:
        self.respond = respond
        self.payloads: list[dict] = []
        self.images: list[tuple] = []

    async def run(self, payload: dict, images=()):
        self.payloads.append(payload)
        self.images.append(tuple(images))
        result = self.respond(payload)
        if asyncio.iscoroutine(result):
            result = await result
        return result, False


def _checker(*, gatherer=None, judge=None, retries: int = 1, **config) -> FactChecker:
    return FactChecker(
        FactCheckRuntimeConfig(research_timeout_seconds=0, research_retry_attempts=retries, **config),
        gatherer=gatherer or _Stage(lambda payload: _gathered()),
        judge=judge or _Stage(lambda payload: _synthesis()),
    )


class PipelineRunTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_run_gathers_judges_and_reports_progress(self):
        gatherer = _Stage(lambda payload: _gathered(gaps=["missing archive"]))
        judge = _Stage(lambda payload: _synthesis(key_points=["Point [S1]"]))
        lines: list[str] = []
        checker = _checker(gatherer=gatherer, judge=judge, max_checks=3)
        run = await checker.check_claim("  Eiffel claim  ", progress=lines.append, claim_date="25-8-2020")

        self.assertEqual(gatherer.payloads[0]["requirements"]["max_aspects"], 3)
        self.assertEqual(gatherer.payloads[0]["reference_date"], "2020-08-25")
        self.assertEqual(judge.payloads[0]["reference_date"], "2020-08-25")
        self.assertEqual(judge.payloads[0]["investigation_gaps"], ["missing archive"])
        self.assertEqual(run.claim, "Eiffel claim")
        self.assertEqual(run.report.claim, "Eiffel claim")
        self.assertEqual([s.tier for s in run.report.sources], [SourceTier.NEWS, SourceTier.USER_GENERATED])
        self.assertEqual(lines[0], "[progress] Starting fact-check: Eiffel claim")
        self.assertIn("[progress] Gathering evidence...", lines)
        self.assertEqual(lines[-1], "[progress] Fact-check run completed.")
        self.assertIsNotNone(run.artifacts.usage_summary)
        self.assertIsNone(get_journal())

    async def test_the_claim_is_evaluated_as_of_its_date_or_else_today(self):
        checker = _checker()
        dated = (await checker.check_claim("The claim.", claim_date="25-8-2020")).artifacts.constraints
        self.assertEqual((dated.claim_date, dated.reference_date), ("2020-08-25", "2020-08-25"))
        undated = (await checker.check_claim("The claim.", claim_date="  ")).artifacts.constraints
        self.assertIsNone(undated.claim_date)
        self.assertRegex(undated.reference_date, r"^\d{4}-\d{2}-\d{2}$")

    async def test_unparseable_claim_date_stops_the_run_instead_of_dropping_the_cutoff(self):
        checker = _checker()
        for bad in ("8-25-2020", "25.8.2020", "last week"):
            with self.assertRaisesRegex(ValueError, "Unparseable claim date"):
                await checker.check_claim("The claim.", claim_date=bad)

    async def test_blocked_domains_reach_the_constraints_and_artifacts_are_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            checker = _checker(block_fact_checkers=True, blocked_domains=("Example.org", "politifact.com"), stage_efforts={"judge": "high"})
            checker.artifacts_dir = tmp
            run = await checker.check_claim("The claim.", claim_id=7)
            files = list(Path(tmp).glob("run_*_7_*.json"))
            self.assertEqual(len(files), 1)
        blocked = run.artifacts.constraints.blocked_domains
        self.assertIn("example.org", blocked)
        self.assertEqual(blocked.count("politifact.com"), 1)
        self.assertEqual(run.artifacts.stage_efforts, {"judge": "high"})


class GatherTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_gather_retries_and_notifies_judge(self):
        calls = 0

        def fail(_payload):
            nonlocal calls
            calls += 1
            raise RuntimeError("boom")

        judge = _Stage(lambda payload: _synthesis(verdict=VeracityVerdict.NOT_ENOUGH_EVIDENCE))
        run = await _checker(gatherer=_Stage(fail), judge=judge, retries=1).check_claim("c")
        self.assertEqual(calls, 2)
        self.assertEqual(run.findings[0].status, FindingStatus.FAILED)
        self.assertEqual(run.artifacts.gather.error_kinds, ["unknown", "unknown"])
        self.assertIn("gather_failed_notice", judge.payloads[0])

    async def test_non_retryable_errors_stop_retrying(self):
        response = httpx.Response(400, request=httpx.Request("GET", "https://api"))
        calls = 0

        def bad(_payload):
            nonlocal calls
            calls += 1
            raise openai.BadRequestError("unsupported value", response=response, body=None)

        run = await _checker(gatherer=_Stage(bad), retries=3).check_claim("c")
        self.assertEqual(calls, 1)
        self.assertEqual(run.artifacts.gather.error_kinds, ["bad_request"])

    async def test_a_fatal_error_aborts_the_run(self):
        response = httpx.Response(401, request=httpx.Request("GET", "https://api"))
        calls = 0

        def dead_key(_payload):
            nonlocal calls
            calls += 1
            raise openai.AuthenticationError("denied", response=response, body=None)

        with self.assertRaises(openai.AuthenticationError):
            await _checker(gatherer=_Stage(dead_key), retries=3).check_claim("c")
        self.assertEqual(calls, 1)

    async def test_a_slow_gather_times_out_into_a_failed_finding(self):
        async def slow(_payload):
            await asyncio.sleep(5)

        checker = _checker(gatherer=_Stage(slow), retries=0)
        checker.config = FactCheckRuntimeConfig(research_timeout_seconds=0.05, research_retry_attempts=0)
        run = await checker.check_claim("c")
        self.assertEqual(run.findings[0].status, FindingStatus.FAILED)
        self.assertEqual(run.artifacts.gather.error_kinds, ["timeout"])

    async def test_journaled_results_ground_citations_and_pass_full_text_to_judge(self):
        quote = "The council approved the budget on Monday evening."
        full_text = quote + " Additional context about the 2020 fiscal year."
        caps: list[int | None] = []

        def journaling(_payload: dict) -> GatheredEvidence:
            journal = get_journal()
            journal.complete = True
            caps.append(journal.search_cap)
            journal.add(RetrievalRecord(provider="brave", query="q", urls=["https://www.bbc.com/news/1"]), [full_text])
            sources = [
                SourceEvidence(title="bbc", url="https://www.bbc.com/news/1", snippet=quote),
                SourceEvidence(title="made up", url="https://example.com/nope", snippet=quote),
            ]
            finding = _finding("aspect_1")
            finding.sources = sources
            return GatheredEvidence(findings=[finding], sources=sources)

        judge = _Stage(lambda payload: _synthesis())
        checker = _checker(gatherer=_Stage(journaling), judge=judge, tool_call_budget=5)
        run = await checker.check_claim("c")
        self.assertEqual(caps, [10])
        self.assertEqual([s.grounding for s in run.report.sources], [SourceGrounding.QUOTE_MATCHED, SourceGrounding.UNMATCHED])
        self.assertEqual(judge.payloads[0]["retrieved_sources"][0]["retrieved_text"], full_text)
        self.assertEqual(judge.payloads[0]["retrieved_sources"][1].get("grounding"), "unmatched")
        self.assertEqual(len(run.artifacts.gather.retrieval), 1)

    async def test_default_research_timeout_accommodates_slow_models(self):
        self.assertEqual(FactCheckRuntimeConfig().research_timeout_seconds, 600.0)


class JudgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_cited_source_ids_must_exist_in_the_source_table(self):
        judge = _Stage(
            lambda payload: _synthesis(
                justification="Confirmed [S1][S2]. Also [S5].",
                key_points=["Point [S2]"],
                counter_argument="None [S9].",
            )
        )
        run = await _checker(
            gatherer=_Stage(lambda payload: _gathered(["https://www.reuters.com/x", "https://www.bbc.com/y"])),
            judge=judge,
        ).check_claim("c")
        self.assertEqual(run.artifacts.unresolved_citations, [5, 9])

    def test_merge_sources_prefers_traced_and_tiered_copy(self):
        url = "https://en.wikipedia.org/wiki/X"
        unmatched = SourceEvidence(title="t", url=url, snippet="s", grounding=SourceGrounding.UNMATCHED)
        traced = SourceEvidence(title="t", url=url + "/", snippet="s", grounding=SourceGrounding.QUOTE_MATCHED, tier=SourceTier.REFERENCE)
        finding = AspectFinding(aspect_id="a", question="q", signal=EvidenceSignal.SUPPORTS, summary="s", confidence=0.5, sources=[traced])
        merged = merge_sources([unmatched], [finding])
        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].grounding, merged[0].tier), (SourceGrounding.QUOTE_MATCHED, SourceTier.REFERENCE))


class ClaimExtractionTests(unittest.IsolatedAsyncioTestCase):
    async def test_extraction_output_is_normalized(self):
        result = ClaimExtractionResult(
            input_text="ignored",
            detected_language=" CS ",
            claims=[
                CheckworthyClaim(claim_id="", claim_text="A", source_fragment="a", checkworthy_reason="r"),
                CheckworthyClaim(claim_id="claim_1", claim_text="B", source_fragment="b", checkworthy_reason="r"),
                CheckworthyClaim(claim_id="x", claim_text="C", source_fragment="c", checkworthy_reason="r"),
            ],
        )
        stage = _Stage(lambda payload: result)
        extracted = await ClaimExtractor(stage, max_claims=2).extract_claims("  Transcript text  ")
        self.assertEqual(extracted.input_text, "Transcript text")
        self.assertEqual(extracted.detected_language, "cs")
        self.assertEqual([claim.claim_id for claim in extracted.claims], ["claim_1", "claim_1_2"])
        self.assertEqual(stage.payloads[0]["requirements"]["max_claims"], 2)

    async def test_empty_input_is_refused(self):
        with self.assertRaises(ValueError):
            await ClaimExtractor(_Stage(lambda payload: None), max_claims=2).extract_claims("   ")


class BuildTests(unittest.TestCase):
    ENDPOINT = Endpoint(api_key="key", model="default-model", base_url=None, api_mode="responses")

    def _build(self, config: FactCheckRuntimeConfig, endpoint: Endpoint | None = None):
        with (
            patch("facticli.pipeline.resolve_endpoint", return_value=endpoint or self.ENDPOINT) as resolve,
            patch("facticli.pipeline.configure_client") as configure,
        ):
            checker = build_fact_checker(config)
        return checker, resolve, configure

    def test_stage_routing_tools_and_client_retries(self):
        checker, resolve, configure = self._build(
            FactCheckRuntimeConfig(
                model="m", search_provider="exa", stage_models={"judge": "big"}, model_retry_attempts=5, service_tier="flex"
            )
        )
        resolve.assert_called_once_with(requested_model="m", base_url=None)
        configure.assert_called_once_with(self.ENDPOINT, max_retries=5)
        self.assertEqual(checker.stage_models, {"gather": "default-model", "judge": "big"})
        self.assertEqual(checker.judge.model_label, "big")
        gather_agent = checker.gatherer._agent
        self.assertEqual([tool.name for tool in gather_agent.tools], ["exa_web_search"])
        self.assertEqual(gather_agent.model_settings.extra_args, {"service_tier": "flex"})
        self.assertEqual(checker.judge._agent.tools, [])

    def test_gatherer_plans_for_the_budget_and_the_tools_stop_at_twice_that(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("facticli.pipeline.build_search_tools", wraps=__import__("facticli.llm").llm.build_search_tools) as tools:
                checker, _, _ = self._build(
                    FactCheckRuntimeConfig(search_provider="brave", tool_call_budget=5, search_results_per_query=9, search_cache_dir=tmp)
                )
        self.assertEqual((checker.config.tool_call_budget, checker.search_cap), (5, 10))
        self.assertEqual(tools.call_args.kwargs["search_results_per_query"], 9)
        self.assertEqual(str(tools.call_args.kwargs["cache"].directory), tmp)

    def test_search_cache_needs_a_provider_it_can_record(self):
        with self.assertRaisesRegex(ValueError, "--search-provider brave"):
            self._build(FactCheckRuntimeConfig(search_provider="openai", search_cache_dir="cache"))

    def test_claim_extractor_uses_the_same_endpoint_resolution(self):
        with (
            patch("facticli.pipeline.resolve_endpoint", return_value=self.ENDPOINT) as resolve,
            patch("facticli.pipeline.configure_client") as configure,
        ):
            extractor = build_claim_extractor(ClaimExtractionRuntimeConfig(model="m", max_claims=4))
        resolve.assert_called_once_with(requested_model="m", base_url=None)
        configure.assert_called_once_with(self.ENDPOINT, max_retries=3)
        self.assertEqual((extractor.stage.model_label, extractor.max_claims), ("default-model", 4))


class ConstraintTests(unittest.TestCase):
    def test_parse_date_loose_supports_iso_and_averitec_formats(self):
        self.assertEqual(parse_date_loose("2020-10-31").isoformat(), "2020-10-31")
        self.assertEqual(parse_date_loose("31-10-2020").isoformat(), "2020-10-31")
        self.assertIsNone(parse_date_loose("October 2020"))
        self.assertIsNone(parse_date_loose(None))
        self.assertIsNone(parse_date_loose("25-8-20"))

    def test_normalize_claim_date(self):
        self.assertEqual(normalize_claim_date("25-8-2020"), "2020-08-25")
        self.assertIsNone(normalize_claim_date("unknown"))

    def test_is_blocked_url_matches_domains_subdomains_and_paths(self):
        blocked = ["politifact.com", "reuters.com/fact-check"]
        self.assertTrue(is_blocked_url("https://www.politifact.com/article/1", blocked))
        self.assertTrue(is_blocked_url("https://sub.politifact.com/x", blocked))
        self.assertTrue(is_blocked_url("https://www.reuters.com/fact-check/some-claim", blocked))
        self.assertFalse(is_blocked_url("https://www.reuters.com/world/some-news", blocked))
        self.assertFalse(is_blocked_url("https://notpolitifact.com/x", blocked))

    def test_blocklist_sees_through_ports_dots_and_archive_wrappers(self):
        blocked = ["snopes.com", "reuters.com/fact-check"]
        for url in (
            "https://www.snopes.com:443/fact-check/x",
            "https://snopes.com./fact-check/x",
            "https://web.archive.org/web/20200101000000/https://www.snopes.com/fact-check/x",
            "https://web.archive.org/web/20200101id_/http://reuters.com/fact-check/abc",
            "https://web.archive.org/web/https://snopes.com/x",
            "https://web.archive.org:443/web/2/https%3A%2F%2Fsnopes.com%2Fx",
            "https://web.archive.org/web/2020/https://web.archive.org/web/2019/https://snopes.com/x",
        ):
            self.assertTrue(is_blocked_url(url, blocked), url)
        self.assertFalse(is_blocked_url("https://web.archive.org/web/20200101000000/https://www.reuters.com/world/x", blocked))
        self.assertEqual(url_domain("https://User@WWW.Example.org:8443/x"), "example.org")
        self.assertEqual(unwrap_archive_url("https://web.archive.org/web/2020/https:/example.org/a"), "https://example.org/a")
        self.assertEqual(unwrap_archive_url("https://example.org/a"), "https://example.org/a")

    def test_violates_date_cutoff(self):
        self.assertTrue(violates_date_cutoff("2021-01-05", "2020-10-31"))
        self.assertFalse(violates_date_cutoff("2020-10-30", "2020-10-31"))
        self.assertFalse(violates_date_cutoff(None, "2020-10-31"))
        self.assertFalse(violates_date_cutoff("2021-01-05", None))


class SourceFilterTests(unittest.TestCase):
    def _finding(self, urls_and_dates: list[tuple[str, str | None]]) -> AspectFinding:
        finding = _finding("check_1")
        finding.sources = [SourceEvidence(title=url, url=url, snippet="snippet", published_at=date) for url, date in urls_and_dates]
        return finding

    def test_filter_removes_blocked_and_late_sources_and_records_them(self):
        token = activate_constraints(ResearchConstraints(claim_date="2020-10-31", blocked_domains=["politifact.com"]))
        try:
            artifact = GatherArtifact()
            finding = self._finding(
                [
                    ("https://example.com/a", "2020-01-01"),
                    ("https://politifact.com/b", "2020-01-01"),
                    ("https://example.com/c", "2021-06-01"),
                ]
            )
            filtered = apply_source_constraints(finding, artifact)
        finally:
            deactivate_constraints(token)
        self.assertEqual([source.url for source in filtered.sources], ["https://example.com/a"])
        self.assertEqual(len(artifact.removed_sources), 2)
        self.assertTrue(any("removed by retrieval constraints" in c for c in filtered.caveats))
        self.assertEqual(len(finding.sources), 3)

    def test_filter_is_noop_without_active_constraints(self):
        artifact = GatherArtifact()
        filtered = apply_source_constraints(self._finding([("https://politifact.com/b", None)]), artifact)
        self.assertEqual(len(filtered.sources), 1)
        self.assertEqual(artifact.removed_sources, [])


class UsageAndArtifactTests(unittest.TestCase):
    def test_record_and_summarize_usage(self):
        log, token = activate_usage_log()
        try:
            with track_usage(stage="gather", model="m") as event:
                apply_usage(event, SimpleNamespace(requests=1, input_tokens=100, output_tokens=20, total_tokens=120))
            with track_usage(stage="judge", model="m") as event:
                apply_usage(event, SimpleNamespace(requests=2, input_tokens=300, output_tokens=50, total_tokens=350))
        finally:
            deactivate_usage_log(token)
        summary = summarize_usage(log.events)
        self.assertEqual((summary.requests, summary.total_tokens), (3, 470))
        self.assertEqual(summary.per_stage["gather"]["calls"], 1)
        self.assertEqual(summary.per_stage["judge"]["input_tokens"], 300)

    def test_tracking_outside_an_active_log_is_a_noop(self):
        with track_usage(stage="gather", model="m") as event:
            self.assertIsNone(event)

    def test_save_writes_one_json_file_per_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = save_artifacts(RunArtifacts(claim="C", normalized_claim="C", claim_id="7"), tmp)
            self.assertEqual(list(Path(tmp).glob("run_*_7_*.json")), [path])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["claim_id"], "7")


if __name__ == "__main__":
    unittest.main()
