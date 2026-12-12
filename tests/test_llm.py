from __future__ import annotations

import unittest
from unittest.mock import patch

from facticli.config import REASONING_EFFORTS, parse_stage_assignments
from facticli.core.constraints import ResearchConstraints
from facticli.core.contracts import SourceEvidence, SourceGrounding, SourceTier
from facticli.llm import Endpoint, build_model_settings, configure_client, infer_api_mode, resolve_endpoint
from facticli.payloads import GATHER_FAILED_NOTICE, dated, extraction_payload, gather_payload, judge_payload


def _source(url: str, tier: SourceTier | None = None, grounding: SourceGrounding | None = None) -> SourceEvidence:
    return SourceEvidence(
        title=url, url=url, snippet=f"snippet from {url}", published_at="2020-01-01", tier=tier, grounding=grounding
    )


class PayloadTests(unittest.TestCase):
    def test_judge_payload_carries_full_retrieved_texts_and_unmatched_markers(self):
        sources = [
            _source("https://www.bbc.com/news/1", SourceTier.NEWS, SourceGrounding.QUOTE_MATCHED),
            _source("https://data.gov/x", SourceTier.PRIMARY, SourceGrounding.URL_MATCHED),
            _source("https://x.com/u/1", SourceTier.USER_GENERATED, SourceGrounding.UNMATCHED),
        ]
        payload = judge_payload(
            claim="c",
            sources=sources,
            retrieved_texts=["full BBC article passage", "", ""],
            investigation_gaps=["no 2019 registry"],
            cut_short="turn_limit",
        )
        self.assertEqual([row["id"] for row in payload["retrieved_sources"]], ["S1", "S2", "S3"])
        self.assertEqual(payload["retrieved_sources"][0]["retrieved_text"], "full BBC article passage")
        # Falls back to snippet when no raw text was stored (e.g. hosted OpenAI search).
        self.assertEqual(payload["retrieved_sources"][1]["retrieved_text"], "snippet from https://data.gov/x")
        self.assertEqual([row.get("grounding") for row in payload["retrieved_sources"]], [None, None, "unmatched"])
        self.assertEqual(payload["investigation_gaps"], ["no 2019 registry"])
        self.assertEqual(payload["gather_stop_reason"], "turn_limit")
        self.assertNotIn("gather_failed_notice", payload)
        self.assertIn("[S2]", payload["citation_rule"])

    def test_judge_payload_marks_failed_gather(self):
        payload = judge_payload(claim="c", sources=[], retrieved_texts=[], gather_failed="timeout: TimeoutError")
        self.assertEqual(payload["gather_failed_reason"], "timeout: TimeoutError")
        self.assertEqual(payload["gather_failed_notice"], GATHER_FAILED_NOTICE)

    def test_gather_payload_carries_constraints_and_search_budget(self):
        constraints = ResearchConstraints(claim_date="2020-10-31", blocked_domains=["politifact.com"])
        payload = gather_payload(
            claim="c", max_aspects=4, search_provider="exa", constraints=constraints, tool_call_budget=6
        )
        self.assertEqual(list(payload), ["claim", "requirements", "constraints"])
        self.assertEqual(payload["constraints"]["evidence_cutoff_date"], "2020-10-31")
        self.assertEqual(payload["requirements"]["tool_call_budget"], 6)
        self.assertEqual(payload["requirements"]["max_aspects"], 4)

        bare = gather_payload(claim="c", max_aspects=4, search_provider="openai", constraints=None, tool_call_budget=8)
        self.assertNotIn("constraints", bare)

    def test_extraction_payload_unchanged(self):
        extraction = extraction_payload(input_text="t", max_claims=7)
        self.assertEqual(list(extraction), ["input_text", "requirements"])
        self.assertTrue(extraction["requirements"]["preserve_original_diacritics"])

    def test_reference_date_leads_the_payload_when_the_run_has_one(self):
        payload = {"claim": "c"}
        self.assertIs(dated(payload, None), payload)
        self.assertIs(dated(payload, ResearchConstraints()), payload)
        self.assertEqual(
            list(dated(payload, ResearchConstraints(reference_date="2020-10-31")).items()),
            [("reference_date", "2020-10-31"), ("claim", "c")],
        )


class ModelSettingsTests(unittest.TestCase):
    def test_effort_vocabulary_covers_current_reasoning_models(self):
        parsed = parse_stage_assignments(["judge=XHIGH", "gather=none"], allowed_values=REASONING_EFFORTS, option_name="--stage-effort")
        self.assertEqual(parsed, {"judge": "xhigh", "gather": "none"})
        with self.assertRaises(ValueError):
            parse_stage_assignments(["judge=ultra"], allowed_values=REASONING_EFFORTS, option_name="--stage-effort")

    def test_build_model_settings(self):
        settings = build_model_settings(parallel_tool_calls=True, reasoning_effort="low", service_tier="flex")
        self.assertTrue(settings.parallel_tool_calls)
        self.assertEqual(settings.reasoning.effort, "low")
        self.assertEqual(settings.extra_args, {"service_tier": "flex"})
        self.assertIsNone(settings.temperature)
        self.assertIsNone(settings.retry)

        plain = build_model_settings(parallel_tool_calls=False)
        self.assertIsNone(plain.reasoning)
        self.assertIsNone(plain.extra_args)


class EndpointTests(unittest.TestCase):
    def test_resolve_endpoint_uses_openai_compatible_env(self):
        with patch.dict(
            "os.environ",
            {
                "OPENAI_API_KEY": "test-key",
                "OPENAI_API_MODEL": "gpt-5.4",
                "OPENAI_API_BASE_URL": "https://api.openai.com/v1",
            },
            clear=True,
        ):
            config = resolve_endpoint(requested_model=None, base_url=None)
        self.assertEqual(config.api_key, "test-key")
        self.assertEqual(config.model, "gpt-5.4")
        self.assertEqual(config.base_url, "https://api.openai.com/v1")
        self.assertEqual(config.api_mode, "responses")

    def test_requested_model_overrides_env_model(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "key", "OPENAI_API_MODEL": "env-model"}, clear=True):
            config = resolve_endpoint(requested_model="custom-model", base_url=None)
        self.assertEqual(config.model, "custom-model")

    def test_base_url_override_via_cli_arg(self):
        with patch.dict(
            "os.environ",
            {"OPENAI_API_KEY": "key", "OPENAI_API_MODEL": "model", "OPENAI_API_BASE_URL": "https://env.url/v1"},
            clear=True,
        ):
            config = resolve_endpoint(requested_model=None, base_url="https://cli.override/v1")
        self.assertEqual(config.base_url, "https://cli.override/v1")

    def test_missing_api_key_raises_runtime_error(self):
        with patch.dict("os.environ", {"OPENAI_API_MODEL": "model"}, clear=True), self.assertRaises(RuntimeError):
            resolve_endpoint(requested_model=None, base_url=None)

    def test_missing_model_raises_runtime_error(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "key"}, clear=True), self.assertRaises(RuntimeError):
            resolve_endpoint(requested_model=None, base_url=None)

    def test_infer_api_mode_prefers_responses_for_openai_endpoint(self):
        self.assertEqual(infer_api_mode(None), "responses")
        self.assertEqual(infer_api_mode("https://api.openai.com/v1"), "responses")

    def test_infer_api_mode_uses_chat_completions_for_compatible_endpoints(self):
        self.assertEqual(infer_api_mode("https://generativelanguage.googleapis.com/v1beta/openai/"), "chat_completions")
        self.assertEqual(infer_api_mode("https://llm.ai.e-infra.cz/v1"), "chat_completions")

    def test_configure_client_creates_async_openai_client(self):
        endpoint = Endpoint(api_key="test-key", model="test-model", base_url=None, api_mode="responses")
        with (
            patch("facticli.llm.AsyncOpenAI") as async_openai,
            patch("facticli.llm.set_default_openai_client") as set_client,
            patch("facticli.llm.set_default_openai_api") as set_api_mode,
            patch("facticli.llm.set_tracing_disabled"),
        ):
            configure_client(endpoint, max_retries=5)

        async_openai.assert_called_once_with(api_key="test-key", base_url=None, max_retries=5)
        set_client.assert_called_once()
        set_api_mode.assert_called_once_with("responses")


if __name__ == "__main__":
    unittest.main()
