from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agents import MaxTurnsExceeded, ModelBehaviorError, set_tracing_disabled
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call
from agents.usage import Usage
from openai.types.responses import ResponseFunctionWebSearch
from openai.types.responses.response_function_web_search import ActionOpenPage, ActionSearch, ActionSearchSource

import facticli.brave_search as brave
from facticli.config import FactCheckRuntimeConfig
from facticli.core.artifacts import RunArtifacts
from facticli.core.constraints import ResearchConstraints, activate_constraints, deactivate_constraints
from facticli.core.contracts import (
    ClaimExtractionResult,
    FindingStatus,
    GatheredEvidence,
    SourceGrounding,
    StopReason,
    VerdictSynthesis,
)
from facticli.core.errors import ErrorKind, SearchAuthError, classify_exception
from facticli.core.retrieval import RetrievalJournal, activate_journal, deactivate_journal, summarize_retrieval
from facticli.core.usage import activate_usage_log, deactivate_usage_log, summarize_usage
from facticli.llm import HOSTED_SEARCH_INCLUDE, StageRunner, build_search_tools, record_hosted_search_calls
from facticli.payloads import judge_payload
from facticli.pipeline import ClaimExtractor, FactChecker

# The real stage runners driven through ``Runner.run`` by a scripted model: what the
# harness does around a model call, without a network.

set_tracing_disabled(True)

PER_CALL = Usage(requests=1, input_tokens=100, output_tokens=10, total_tokens=110)
FINDING = {
    "aspect_id": "height_1",
    "question": "How tall?",
    "signal": "supports",
    "summary": "It is 330 metres tall.",
    "confidence": 0.7,
    "sources": [
        {
            "title": "Operator",
            "url": "https://www.example.org/height/",
            "snippet": "The tower is 330 metres tall according to the operator.",
            "publisher": None,
            "published_at": "2026-01-02",
        },
        {
            "title": "Invented",
            "url": "https://invented.example.com/x",
            "snippet": "A passage that no tool call ever returned to the model.",
            "publisher": None,
            "published_at": None,
        },
    ],
    "caveats": [],
}
GATHERED = {
    "findings": [FINDING],
    "sources": FINDING["sources"],
    "evidence_gaps": [],
}
SYNTHESIS = {
    "verdict": "Supported",
    "verdict_confidence": 0.8,
    "justification": "Backed by the operator [S1].",
    "key_points": [],
    "counter_argument": "none",
    "evidence_gaps": [],
}
SEARCH_TOOLING = dict(search_context_size="low", max_chars_per_field=4000, max_total_chars=24000, search_results_per_query=6)


async def _fake_brave(params, api_key):
    return [
        {
            "title": "Operator",
            "url": "https://example.org/height",
            "tier": "other",
            "description": "The tower is 330 metres tall according to the operator.",
            "age": None,
            "page_age": "2026-01-02T00:00:00",
            "extra_snippets": [],
        }
    ]


def _search(index: int):
    return [
        function_call(
            "brave_web_search",
            {"query": f"query {index}", "count": None, "country": "us", "search_lang": "en"},
            call_id=f"call_{index}",
        )
    ]


def _final(payload: dict | str = GATHERED):
    return [assistant_message(payload if isinstance(payload, str) else json.dumps(payload))]


def _stage_payload(model: ScriptedModel) -> dict:
    """The JSON payload a stage sent as its first user message."""
    return json.loads(model.calls[0].input[0]["content"])


def _runner(stage: str, output_type: type, model, *, max_turns: int = 2, tools=()) -> StageRunner:
    return StageRunner(name=stage, stage=stage, output_type=output_type, model=model, max_turns=max_turns, tools=tools)


def _checker(*, provider: str = "brave", gatherer=None, judge=None, retries: int = 0, search_cap: int | None = 4):
    config = FactCheckRuntimeConfig(
        search_provider=provider,
        tool_call_budget=8,
        research_timeout_seconds=0,
        research_retry_attempts=retries,
    )
    checker = FactChecker(config, gatherer=gatherer, judge=judge)
    checker.search_cap = search_cap
    return checker


def _gatherer(steps, *, max_turns: int = 5, provider: str = "brave"):
    model = ScriptedModel(steps, default_usage=PER_CALL)
    runner = _runner("gather", GatheredEvidence, model, max_turns=max_turns, tools=build_search_tools(search_provider=provider, **SEARCH_TOOLING))
    return model, _checker(provider=provider, gatherer=runner)


def _stage(checker: FactChecker, *, retries: int = 0, search_cap: int | None = 4) -> FactChecker:
    checker.config = FactCheckRuntimeConfig(
        search_provider=checker.config.search_provider,
        tool_call_budget=8,
        research_timeout_seconds=0,
        research_retry_attempts=retries,
    )
    checker.search_cap = search_cap
    return checker


class _Harness(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        for item in (
            patch.dict("os.environ", {"BRAVE_SEARCH_API_KEY": "test-key"}, clear=False),
            patch.object(brave, "_request_brave", _fake_brave),
        ):
            item.start()
            self.addCleanup(item.stop)

    async def _gather_once(self, checker, *, search_cap: int | None = None):
        """Run one gather call under a ledger and a journal; return (gathered, stop, log, journal, error)."""
        log, usage_token = activate_usage_log()
        journal = RetrievalJournal(search_cap=search_cap)
        journal_token = activate_journal(journal)
        try:
            gathered, stop = await checker._gather_once("claim")
            return gathered, stop, log, journal, None
        except Exception as exc:
            return None, None, log, journal, exc
        finally:
            deactivate_journal(journal_token)
            deactivate_usage_log(usage_token)


class UsageAccountingTests(_Harness):
    async def test_a_failed_run_still_pays_into_the_ledger(self):
        _, adapter = _gatherer([_search(1), _final("not json")])
        _, _, log, _, error = await self._gather_once(adapter)
        self.assertIsInstance(error, ModelBehaviorError)
        (event,) = log.events
        self.assertEqual((event.completed, event.requests, event.total_tokens), (False, 2, 220))
        self.assertEqual(log.tokens_used, 220)
        summary = summarize_usage(log.events)
        self.assertEqual((summary.failed_attempts, summary.failed_attempt_tokens), (1, 220))
        self.assertEqual(summary.per_stage["gather"]["failed_attempt_tokens"], 220)

    async def test_a_run_cancelled_by_a_timeout_is_billed_for_what_it_spent(self):
        async def slow(_call):
            await asyncio.sleep(5)
            return _final()

        _, adapter = _gatherer([_search(1), ModelStep.respond(slow)])
        log, usage_token = activate_usage_log()
        try:
            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(adapter._gather_once("claim"), timeout=0.2)
        finally:
            deactivate_usage_log(usage_token)
        (event,) = log.events
        self.assertEqual((event.completed, event.total_tokens), (False, 110))
        self.assertGreater(event.duration_seconds, 0.1)

    async def test_cache_write_tokens_are_recorded(self):
        usage = Usage(
            requests=1,
            input_tokens=1000,
            output_tokens=20,
            total_tokens=1020,
            input_tokens_details={"cached_tokens": 300, "cache_write_tokens": 600},
        )
        judge = _runner("judge", VerdictSynthesis, ScriptedModel([_final(SYNTHESIS)], default_usage=usage), max_turns=3)
        log, usage_token = activate_usage_log()
        try:
            await judge.run(judge_payload(claim="c", sources=[], retrieved_texts=[]))
        finally:
            deactivate_usage_log(usage_token)
        summary = summarize_usage(log.events)
        self.assertEqual((summary.cached_input_tokens, summary.cache_write_tokens, summary.cache_hit_rate), (300, 600, 0.3))
        self.assertEqual((summary.failed_attempts, summary.wrap_up_calls), (0, 0))


class WrapUpTests(_Harness):
    async def test_turn_limit_becomes_a_marked_finding(self):
        model, adapter = _gatherer([_search(1), _search(2), _final()], max_turns=2)
        gathered, stop, log, journal, error = await self._gather_once(adapter)
        self.assertIsNone(error)
        self.assertEqual((gathered.findings[0].status, stop), (FindingStatus.COMPLETED, StopReason.TURN_LIMIT))

        wrap_up_call = model.calls[-1]
        self.assertEqual(wrap_up_call.model_settings.tool_choice, "none")
        self.assertIn("turn limit", wrap_up_call.input[-1]["content"])
        self.assertIn("Do not fill gaps from memory", wrap_up_call.input[-1]["content"])
        self.assertTrue(any(item.get("type") == "function_call_output" for item in wrap_up_call.input if isinstance(item, dict)))
        self.assertEqual([tool.name for tool in wrap_up_call.tools], ["brave_web_search"])

        self.assertEqual([(event.wrap_up, event.completed) for event in log.events], [(False, True), (True, True)])
        summary = summarize_usage(log.events)
        self.assertEqual((summary.wrap_up_calls, summary.total_tokens), (1, 330))
        self.assertAlmostEqual(summary.llm_seconds, log.events[0].duration_seconds)
        self.assertEqual(len(journal.records), 2)

    async def test_a_failed_wrap_up_surfaces_the_turn_limit_error(self):
        _, adapter = _gatherer([_search(1), _search(2), _final("garbage")], max_turns=2)
        _, _, log, _, error = await self._gather_once(adapter)
        self.assertIsInstance(error, MaxTurnsExceeded)
        self.assertEqual([(event.wrap_up, event.completed) for event in log.events], [(False, False), (True, False)])
        self.assertEqual(log.tokens_used, 330)

    async def test_search_cap_refusal_marks_the_stop_reason(self):
        model, adapter = _gatherer([_search(1), _search(2), _search(3), _final()], max_turns=6)
        _, stop, _, journal, error = await self._gather_once(adapter, search_cap=2)
        self.assertIsNone(error)
        self.assertEqual(stop, StopReason.SEARCH_CAP)
        self.assertEqual([record.refused for record in journal.records], [False, False, True])
        self.assertEqual(json.loads(model.calls[-1].input[-1]["output"])["error"], "search_limit_reached")

    async def test_a_malformed_tool_call_is_answered_not_fatal(self):
        malformed = [function_call("brave_web_search", {"query": "second", "count": "ten"}, call_id="call_bad")]
        model, adapter = _gatherer([_search(1), malformed, _final()])
        gathered, _, _, journal, error = await self._gather_once(adapter)
        self.assertIsNone(error)
        self.assertEqual(gathered.findings[0].signal.value, "supports")
        self.assertIn("An error occurred while running the tool", model.calls[-1].input[-1]["output"])
        self.assertEqual(len(journal.records), 1)


class StageInputTests(_Harness):
    async def test_gather_and_judge_payloads_lead_with_the_reference_date(self):
        gather_model, gatherer = _gatherer([_final()])
        judge_model = ScriptedModel([_final(SYNTHESIS)])
        constraints_token = activate_constraints(ResearchConstraints(reference_date="2020-10-31"))
        try:
            checker = _checker(gatherer=gatherer.gatherer, judge=_runner("judge", VerdictSynthesis, judge_model))
            artifacts = RunArtifacts(claim="c", normalized_claim="c")
            await self._gather_once(gatherer)
            await checker._judge("c", [], [], [], [], None, None, artifacts, lambda _line: None)
        finally:
            deactivate_constraints(constraints_token)
        for model in (gather_model, judge_model):
            self.assertEqual(next(iter(_stage_payload(model).items())), ("reference_date", "2020-10-31"))

    async def test_claim_extraction_sends_what_it_always_sent(self):
        result = {"input_text": "t", "detected_language": "en", "claims": [], "coverage_notes": [], "excluded_nonfactual": []}
        model = ScriptedModel([_final(result)])
        extractor = ClaimExtractor(_runner("extract_claims", ClaimExtractionResult, model, max_turns=4), max_claims=7)
        extracted = await extractor.extract_claims("Some text.")
        self.assertEqual(extracted.detected_language, "en")
        (call,) = model.calls
        payload = _stage_payload(model)
        self.assertEqual(list(payload), ["input_text", "requirements"])
        self.assertEqual((payload["input_text"], payload["requirements"]["max_claims"]), ("Some text.", 7))
        self.assertEqual(call.tools, [])
        self.assertIsNone(call.model_settings.response_include)

    async def test_hosted_search_asks_for_the_consulted_sources(self):
        hosted_model, hosted = _gatherer([_final()], provider="openai")
        local_model, local = _gatherer([_final()])
        await self._gather_once(hosted)
        await self._gather_once(local)
        self.assertEqual(hosted_model.calls[0].model_settings.response_include, [HOSTED_SEARCH_INCLUDE])
        self.assertIsNone(local_model.calls[0].model_settings.response_include)


class HostedSearchRunTests(_Harness):
    @staticmethod
    def _hosted_search(*actions):
        return [
            ResponseFunctionWebSearch(id=f"ws_{index}", status="completed", type="web_search_call", action=action)
            for index, action in enumerate(actions)
        ]

    async def test_consulted_urls_are_journaled_as_responses_arrive(self):
        searched = ActionSearch(
            type="search",
            query="eiffel height",
            sources=[ActionSearchSource(type="url", url="https://example.org/height?utm_source=openai")],
        )
        opened = ActionOpenPage(type="open_page", url="https://example.org/history")
        _, adapter = _gatherer([[*self._hosted_search(searched, opened), *_final()]], provider="openai")
        findings, _, _, _, _, _, artifact = await GatherStageTests._execute(self, _stage(adapter))
        self.assertEqual([source.grounding for source in findings[0].sources], [SourceGrounding.URL_MATCHED, SourceGrounding.UNMATCHED])
        self.assertEqual(
            [(record.provider, record.kind, record.urls) for record in artifact.retrieval],
            [("openai", "search", ["https://example.org/height?utm_source=openai"]), ("openai", "open_page", ["https://example.org/history"])],
        )

    async def test_a_failed_attempt_still_leaves_its_hosted_receipts(self):
        searched = ActionSearch(type="search", query="q", sources=[ActionSearchSource(type="url", url="https://example.org/height")])
        _, adapter = _gatherer([[*self._hosted_search(searched), *_final("not json")]], provider="openai")
        findings, _, _, _, _, _, artifact = await GatherStageTests._execute(self, _stage(adapter))
        self.assertEqual(findings[0].status, FindingStatus.FAILED)
        self.assertEqual([record.urls for record in artifact.retrieval], [["https://example.org/height"]])


class HostedSearchJournalTests(unittest.TestCase):
    @staticmethod
    def _response(*actions):
        items = [SimpleNamespace(type="web_search_call", status="completed", action=action) for action in actions]
        return SimpleNamespace(output=[*items, SimpleNamespace(type="message")])

    def test_reported_sources_are_url_provenance(self):
        journal = RetrievalJournal()
        journal.complete = True
        sources = [SimpleNamespace(url="https://a.org/1"), SimpleNamespace(url="https://b.org/2")]
        record_hosted_search_calls(
            self._response(
                SimpleNamespace(type="search", queries=["eiffel height", "tour eiffel"], query=None, sources=sources),
                SimpleNamespace(type="open_page", url="https://c.org/3"),
            ),
            journal,
        )
        self.assertTrue(journal.complete)
        self.assertEqual([(record.provider, record.query) for record in journal.records], [("openai", "eiffel height | tour eiffel"), ("openai", None)])
        self.assertEqual(journal.sightings("https://a.org/1?utm_source=openai"), [""])
        self.assertEqual(journal.sightings("https://c.org/3"), [""])
        summary = summarize_retrieval(journal.records)
        self.assertEqual((summary.searches, summary.pages_opened), (1, 1))

    def test_a_search_without_a_source_list_leaves_the_journal_incomplete(self):
        journal = RetrievalJournal()
        journal.complete = True
        record_hosted_search_calls(self._response(SimpleNamespace(type="search", queries=None, query="q", sources=None)), journal)
        self.assertFalse(journal.complete)
        self.assertEqual(journal.records[0].query, "q")


class GatherStageTests(_Harness):
    async def _execute(self, checker: FactChecker):
        artifacts = RunArtifacts(claim="c", normalized_claim="c")
        findings, sources, texts, gaps, stop, failure = await checker._gather("c", artifacts, lambda _line: None)
        return findings, sources, texts, gaps, stop, failure, artifacts.gather

    async def test_sources_are_grounded_receipts_kept_and_retrieved_text_forwarded(self):
        _, adapter = _gatherer([_search(1), _final()])
        findings, sources, texts, _, _, _, artifact = await self._execute(_stage(adapter))
        self.assertEqual([source.grounding for source in findings[0].sources], [SourceGrounding.QUOTE_MATCHED, SourceGrounding.UNMATCHED])
        self.assertIsNotNone(sources[0].tier)
        self.assertIn("330 metres tall", texts[0])
        self.assertEqual(
            [record.model_dump(exclude_defaults=True) for record in artifact.retrieval],
            [{"provider": "brave", "query": "query 1", "urls": ["https://example.org/height"]}],
        )

    async def test_citations_without_any_search_are_unmatched_and_model_labels_are_dropped(self):
        claimed = json.loads(json.dumps(GATHERED))
        claimed["findings"][0]["sources"][0]["grounding"] = "quote_matched"
        claimed["findings"][0]["status"] = "failed"
        _, adapter = _gatherer([_final(claimed)])
        findings, _, _, _, _, _, _ = await self._execute(_stage(adapter))
        self.assertEqual(findings[0].status, FindingStatus.COMPLETED)
        self.assertEqual([source.grounding for source in findings[0].sources], [SourceGrounding.UNMATCHED, SourceGrounding.UNMATCHED])

    async def test_each_attempt_gets_a_fresh_cap_and_all_receipts_are_kept(self):
        _, adapter = _gatherer([_search(1), _final("not json"), _search(2), _final()])
        findings, _, _, _, stop, _, artifact = await self._execute(_stage(adapter, retries=1, search_cap=1))
        self.assertEqual((findings[0].status, stop), (FindingStatus.COMPLETED, None))
        self.assertEqual((artifact.attempts, artifact.error_kinds), (2, ["schema"]))
        self.assertEqual([(record.query, record.refused) for record in artifact.retrieval], [("query 1", False), ("query 2", False)])

    async def test_a_rejected_search_key_aborts_the_run(self):
        async def rejected(params, api_key):
            raise SearchAuthError("Brave Search rejected the API key (HTTP 422).")

        _, adapter = _gatherer([_search(1), _final()])
        artifacts = RunArtifacts(claim="c", normalized_claim="c")
        with patch.object(brave, "_request_brave", rejected):
            with self.assertRaises(Exception) as raised:
                await _stage(adapter, retries=2)._gather("c", artifacts, lambda _line: None)
        self.assertEqual(classify_exception(raised.exception), ErrorKind.AUTH)
        self.assertEqual(artifacts.gather.attempts, 1)


if __name__ == "__main__":
    unittest.main()
