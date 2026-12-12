"""Golden test: everything the model sees in one full run matches the measured gather -> judge harness.

``fixtures/model_inputs.json`` pins every stage's user message (byte for byte),
instructions (by hash), output schema, tool schemas, model settings, and turn
limit so a refactor cannot silently move verdicts. If a change to a prompt or
payload is intended, regenerate the fixture and note the measurement.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import agents
from agents.agent_output import AgentOutputSchema

from facticli.config import ClaimExtractionRuntimeConfig, FactCheckRuntimeConfig
from facticli.core.contracts import ClaimExtractionResult, GatheredEvidence, VerdictSynthesis
from facticli.pipeline import build_claim_extractor, build_fact_checker

FIXTURE = Path(__file__).parent / "fixtures" / "model_inputs.json"

GATHERED = {
    "findings": [
        {
            "aspect_id": "a1",
            "question": "Q1?",
            "signal": "refutes",
            "summary": "sum a1",
            "confidence": 0.6,
            "caveats": ["cv"],
            "sources": [
                {"title": "Gov", "url": "https://www.census.gov/x", "snippet": "snip one", "publisher": None, "published_at": "2019-01-01"},
                {"title": "News", "url": "https://www.reuters.com/a1", "snippet": "snip two", "publisher": "Reuters", "published_at": "2019-02-01"},
                {"title": "FC", "url": "https://www.politifact.com/y", "snippet": "blocked", "publisher": None, "published_at": None},
            ],
        }
    ],
    "sources": [
        {"title": "Gov", "url": "https://www.census.gov/x", "snippet": "snip one", "publisher": None, "published_at": "2019-01-01"},
        {"title": "News", "url": "https://www.reuters.com/a1", "snippet": "snip two", "publisher": "Reuters", "published_at": "2019-02-01"},
        {"title": "FC", "url": "https://www.politifact.com/y", "snippet": "blocked", "publisher": None, "published_at": None},
    ],
    "evidence_gaps": ["no primary transcript"],
}
SYNTHESIS = {
    "verdict": "Refuted",
    "verdict_confidence": 0.7,
    "justification": "j [S1] [S9]",
    "key_points": ["k [S2]"],
    "counter_argument": "ca",
    "evidence_gaps": ["g"],
}
EXTRACT = {
    "input_text": "t",
    "detected_language": "EN ",
    "coverage_notes": [],
    "excluded_nonfactual": [],
    "claims": [{"claim_id": "", "claim_text": "c", "source_fragment": "f", "checkworthy_reason": "r"}],
}


def _normalize_settings(model_settings: agents.ModelSettings) -> dict:
    """Drop unset (None) fields and dump nested Pydantic models so SDK version bumps don't break pinning."""
    raw = dataclasses.asdict(model_settings)
    raw.pop("retry", None)

    def _clean(value):
        if hasattr(value, "model_dump"):
            value = value.model_dump(exclude_none=True)
        if isinstance(value, dict):
            return {k: _clean(v) for k, v in value.items() if v is not None}
        if isinstance(value, list):
            return [_clean(v) for v in value]
        return value

    return _clean(raw)


class ModelInputTests(unittest.TestCase):
    def test_model_inputs_match_the_measured_code(self):
        captures: list[dict] = []

        async def fake_run(agent, input, **kwargs):
            settings = _normalize_settings(agent.model_settings)
            captures.append(
                {
                    "agent": agent.name,
                    "raw": input,
                    "instructions_sha256": hashlib.sha256(agent.instructions.encode()).hexdigest(),
                    "output_schema": AgentOutputSchema(agent.output_type).json_schema(),
                    "tools": [
                        {
                            "name": getattr(tool, "name", type(tool).__name__),
                            "schema": getattr(tool, "params_json_schema", None),
                            "desc": getattr(tool, "description", None),
                        }
                        for tool in agent.tools
                    ],
                    "settings": settings,
                    "max_turns": kwargs.get("max_turns"),
                    "model": agent.model,
                }
            )
            if agent.output_type is GatheredEvidence:
                output = GatheredEvidence.model_validate(GATHERED)
            elif agent.output_type is VerdictSynthesis:
                output = VerdictSynthesis.model_validate(SYNTHESIS)
            else:
                output = ClaimExtractionResult.model_validate(EXTRACT)
            return SimpleNamespace(final_output_as=lambda cls, raise_if_incorrect_type=False: output)

        async def run_both():
            checker = build_fact_checker(
                FactCheckRuntimeConfig(
                    search_provider="exa", block_fact_checkers=True, max_checks=4, service_tier="flex", stage_efforts={"judge": "high"}
                )
            )
            run = await checker.check_claim("  The claim text.  ", claim_id=7, claim_date="30-10-2020")
            extraction = await build_claim_extractor(ClaimExtractionRuntimeConfig(max_claims=5)).extract_claims("  some text  ")
            return run, extraction

        env = {"OPENAI_API_KEY": "sk-dummy", "OPENAI_API_MODEL": "gold-model", "EXA_API_KEY": "e", "OPENAI_API_BASE_URL": ""}
        with patch.dict("os.environ", env), patch.object(agents.Runner, "run", fake_run):
            run, extraction = asyncio.run(run_both())

        captures = json.loads(json.dumps(captures, default=str))
        captures.sort(key=lambda capture: (capture["agent"], capture["raw"]))
        if os.getenv("UPDATE_MODEL_INPUTS_FIXTURE") == "1":
            FIXTURE.write_text(json.dumps(captures, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

        expected = sorted(json.loads(FIXTURE.read_text(encoding="utf-8")), key=lambda capture: (capture["agent"], capture["raw"]))
        self.assertEqual(len(captures), len(expected))
        for got, want in zip(captures, expected):
            for key in want:
                self.assertEqual(got[key], want[key], f"{want['agent']}: {key} differs from the measured code")

        self.assertEqual(run.artifacts.unresolved_citations, [9])
        self.assertTrue(all("politifact" not in source.url for source in run.report.sources))
        self.assertEqual((extraction.detected_language, extraction.claims[0].claim_id), ("en", "claim_1"))


if __name__ == "__main__":
    unittest.main()
