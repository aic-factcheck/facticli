# AGENTS.md

This file is the project operating manual for AI coding agents working in `facticli`.

## 1) Project Purpose

`facticli` is an agentic fact-checking Python CLI. It verifies a natural-language claim in two
deliberately lean stages:

1. **Gather** (`gather` skill): a single web-grounded evidence gatherer with broad, dense context
   (`highlights` up to 4,000 chars per result, inline authority tiers) collects evidence across all
   relevant aspects of the claim without emitting a verdict,
2. **Unanchored Judge** (`judge` skill): a tools-off verdict pass reads the full retrieved passages
   (`retrieved_text` per `S1..Sn` from the `RetrievalJournal`), deterministic authority tiers, and
   provenance labels without seeing any draft verdict, and outputs a compact `VerdictSynthesis`.

The design is empirically motivated (see `experiments/README.md` and `TODO.md`): collapsing the
original 3-stage `plan -> parallel research -> judge` pipeline into a single gatherer plus an
unanchored full-context judge beat both the 3-stage pipeline and the plain single-agent RAG
baseline on 40 AVeriTeC dev claims (`gpt-6.2-sol` + Exa: 72.5% accuracy / 0.665 macro-F1 vs 67.5%
/ 0.495 RAG baseline).

## 2) Current Scope

Implemented:
- pip-installable package (`pyproject.toml`),
- CLI with `facticli check`, `facticli extract-claims`, and `facticli skills [--show NAME]`,
- modular prompt "skills" (`gather`, `judge`, `extract_claims`) as markdown lane contracts
  with SKILL.md-style frontmatter,
- a lean 2-stage pipeline (`pipeline.py`): neutral `gather` -> unanchored full-context `judge`,
- typed output contracts for gathered evidence (`GatheredEvidence`, `AspectFinding`), compact judge
  synthesis (`VerdictSynthesis`), final reports (`FactCheckReport`), and sources (`SourceEvidence`),
  including harness-assigned fields (finding `status`, `stop_reason`, source `tier`, `grounding`)
  kept out of the model-facing schema,
- error taxonomy; transient errors retried by the OpenAI client; fatal kinds abort the run,
- usage ledger that counts every attempt (failed, cancelled, wrap-up) with cached, cache-write, and
  reasoning tokens,
- deterministic source authority tiering (including bare-domain primary suffixes like `gov.uk` /
  `gov.cz` / `europa.eu`), inline `tier` tags on every search result, and untrusted-content /
  truncation controls on tool output,
- dense Exa retrieval (`highlights.maxCharacters = 4000`, `6` results/query default, `24,000`-char
  tool payload budget),
- retrieval journal per gather attempt: tool-call receipts in artifacts, full retrieved text handed
  directly to the judge, a tool-enforced hard search cap, and a deterministic provenance label on
  every cited source (`grounding`),
- one tools-off wrap-up call when the gather run reaches its turn limit,
- record/replay cache for Brave, Exa, and reverse image search responses (`--search-cache-dir`),
- per-stage model and reasoning-effort routing (`--stage-model`, `--stage-effort`),
- AVeriTeC batch runner, scorer (label metrics, Ev2R, pass^k consistency), artifact audit CLI
  (leakage, provenance and cut-short stats, evidence-dependence ablation),
- claim images (`--image`): sent to every stage as tagged image parts after the JSON payload, with a
  per-stage notice in the payload; text-only requests stay byte-identical,
- reverse image search (on by default when a claim image has a public URL;
  `--no-reverse-image-search` turns it off): Google Lens via Serper, pages dated through Exa, with the
  same blocklist / cutoff / journal / cap / cache controls as the text search tools (measured on
  20 AVerImaTeC dev claims, see `TODO.md`),
- deterministic unit tests for all of the above (no network, no model calls).

Not yet implemented (see `TODO.md`):
- recency/duplication-aware source ranking beyond tiers,
- contradiction-specific follow-up search pass when sources conflict,
- page fetching with Wayback-first snapshots (built and measured in 2026-11, not adopted; see `TODO.md`),
- debate-style judging (deliberately deferred; see "Considered and not adopted" in `TODO.md`),
- video claims (frames plus transcript, or video-native models) and images returned to the model by
  tools (the Agents SDK drops tool-output images on Chat Completions); see `TODO.md`.

Removed in the 2026-11 and 2026-12 simplifications (pre-2026-11 code at git tag `pre-simplify`;
3-stage planner/parallel-research code at git tag `v0.2.0`; reasons in `TODO.md` and
`experiments/README.md`): the review loop, the single-agent baseline, token and retry budgets with
the SDK retry policy, the citation URL health pass, TOML config profiles, the
core/application/adapters layering, and the 3-stage planner / parallel-research split.

## 3) Tech Stack

- Language: Python 3.11+
- Packaging: `pyproject.toml` (Hatchling backend)
- Runtime dependencies:
  - `openai-agents` (Agents SDK)
  - `pydantic` (typed schemas/contracts)
  - `httpx` (Brave Search HTTP client)
- Model/tool runtime:
  - OpenAI-compatible models via Agents SDK
  - hosted `WebSearchTool` for open web retrieval
  - Brave Search API for custom retrieval
  - Exa search API (`exa_search.py`): blocklist and claim-date cutoff applied by the engine
    (`excludeDomains`, `endPublishedDate`); undated results are dropped under a cutoff because
    Exa lets them through its date filter. Requests `highlights: {"maxCharacters": 4000}` per
    result (same per-search pricing as short snippets, ~2x denser context) and tags each result
    with its deterministic authority `tier`.
  - Serper Google Lens API (`reverse_image_search.py`) for reverse image search; it needs a public
    image URL and returns no dates, so matches are dated through Exa's contents endpoint

## 4) Repository Layout

- `pyproject.toml`: packaging metadata and console entrypoint
- `README.md`: user-facing setup and usage docs
- `TODO.md`: project-level TODO checklist
- `src/facticli/__init__.py`: package metadata
- `src/facticli/__main__.py`: `python -m facticli` runner
- `src/facticli/pipeline.py`: `FactChecker` (`gather -> judge`), `ClaimExtractor`,
  the deterministic steps between model calls, artifact saving, and the two `build_*` factories
- `src/facticli/llm.py`: the only Agents SDK code: endpoint resolution and client setup (client-side
  retries), model settings, search tool construction, hosted-search receipts, and `StageRunner`
  (agent, usage hooks, wrap-up call)
- `src/facticli/payloads.py`: pure stage-input builders (`gather`, unanchored full-context `judge`,
  `extract_claims`)
- `src/facticli/config.py`: runtime config dataclasses, stage names (`gather`, `judge`,
  `extract_claims`), `parse_stage_assignments`
- `src/facticli/core/*`: domain contracts, normalization, run artifacts, error taxonomy
  (`errors.py`), usage ledger (`usage.py`), source tiers (`source_quality.py`),
  tool-output cleaning and truncation (`truncation.py`), retrieval constraints (`constraints.py`),
  retrieval journal (`retrieval.py`), provenance check (`grounding.py`), record/replay cache
  (`search_cache.py`), claim images (`images.py`: `ClaimImage`, loading, per-run ContextVar)
- `src/facticli/cli.py`: CLI parser and command handlers
- `src/facticli/check_options.py`: fact-check flags, argument validators, environment checks, and
  runtime config shared by `facticli check` and the AVeriTeC runner (add a run flag there once, not
  to each runner)
- `src/facticli/averitec_submission.py`: AVeriTeC submission generation entrypoint
- `src/facticli/averitec_eval.py`, `src/facticli/eval/*`: scorer (label metrics, Ev2R, consistency)
- `src/facticli/artifacts_audit.py`: leakage / robustness / evidence-ablation audit over run artifacts
- `src/facticli/brave_search.py`, `src/facticli/exa_search.py`: search tools (bounded output,
  journaled, capped; responses optionally recorded and replayed)
- `src/facticli/reverse_image_search.py`: reverse image search tool (Lens via Serper, Exa dating)
- `src/facticli/skills.py`: skill registry + frontmatter-aware prompt loading
- `src/facticli/render.py`: human-readable output formatter
- `src/facticli/web/*`: optional FastAPI GUI + JSON API for claim extraction
  (`python -m facticli.web`); the GUI is served at `/extract` and `/` redirects
  to it; all credit-spending endpoints are gated by a shared
  key (`FACTICLI_API_KEY`, fails closed when unset) with per-client rate limiting.
  Model and provider base URL are server-side only and never client-controllable.
- `src/facticli/web/static/*`: branded CEDMO single-page frontend (HTML/CSS/JS + logo)
- `src/facticli/prompts/*.md`: reusable prompt instructions per skill
- `pages/*`: a single self-contained HTML page deployed to GitHub Pages via
  `.github/workflows/pages.yml`, redirecting the historical demo address to the
  hosted service at `https://facticli.dyn.cloud.e-infra.cz/extract`. It ships no
  credential and runs no extraction.

## 5) Core Architecture

### 5.1 Pipeline

The runtime is deliberately flat:

- `core/`: typed contracts and the deterministic helpers (constraints, tiers, provenance, journal,
  usage, errors, truncation, cache); no model calls.
- `payloads.py`: what each stage sends to the model, as pure functions.
- `llm.py`: the only module that imports the Agents SDK. A stage is a `StageRunner`; the pipeline
  only needs `async run(payload) -> (output, wrapped_up)`, so tests pass fakes with that method.
- `pipeline.py`: the run (`FactChecker.check_claim`) and claim extraction (`ClaimExtractor`).

`tests/test_model_inputs.py` pins every model-facing input (instructions, payload messages, output
and tool schemas, model settings, turn limits) to a fixture recorded from the code that produced the
measured results. A refactor must keep it passing; a deliberate prompt or payload change updates the
fixture in the same commit and needs a measurement (see `TODO.md`).

Fact-check pipeline stages (diagrams, simplified and full: README "How the pipeline works"; update
them when a stage, a limit, or a failure path changes):

1. Gather stage (`gather` skill)
   - Input: claim text, `reference_date`, `max_checks` (aspect cap), `search_budget`
     (`tool_call_budget`), and any claim-date / reverse-image-search notices
   - Tooling: web search (dense 4,000-char highlights/excerpts, inline `tier` tags, bounded
     24,000-char output, untrusted-content notice). The Brave tool retries HTTP 429 twice, reports
     other failures to the model as a tool result, and raises on a rejected API key
   - Each attempt runs under its own `RetrievalJournal` (ContextVar): the tools record receipts and
     returned text and refuse calls beyond the hard search cap (`SEARCH_CAP_FACTOR * budget`)
   - Output: `GatheredEvidence` containing neutral `AspectFinding` entries (no draft verdict),
     tiered sources, and `evidence_gaps`; harness sets finding `status` (`completed` / `failed`),
     `failure_reason`, `stop_reason` (`turn_limit` / `search_cap`), and each source's `grounding`
2. Unanchored Judge stage (`judge` skill)
   - Input: `reference_date`, findings grouped by signal (no draft verdict), shared source table
     `S1..Sn` with snippets, tiers, provenance warnings, and the full `retrieved_text` recorded in
     the `RetrievalJournal` (capped at `max_judge_source_chars`, default 6,000 chars/source), plus
     any `evidence_gaps` or failed-gather notice
   - Output: compact `VerdictSynthesis` (`verdict`, `confidence`, `[S#]`-cited `justification`,
     `counter_argument`, `evidence_gaps`) — the judge does not echo findings or sources; the
     harness assembles `FactCheckReport` from the authoritative gathered findings/sources and the
     judge's synthesis. Cited `[S#]` ids that point at no row of the report's source list go to
     `artifacts.unresolved_citations`

Source provenance (`core/retrieval.py`, `core/grounding.py`): after the gather run, each cited
source is compared with the journal by string matching, no model call. `quote_matched`: a tool
returned the URL and the snippet occurs verbatim in the text returned for it. `url_matched`: the
URL was returned, but the wording was not found, the snippet is too short to check, or there was
no text to compare. `unmatched`: the URL was not in the tool output of the gather attempt that
cites it. `None`: not assessed, because the journal is not known to be complete
(`journal.complete`, set by the adapter that runs the tools). Hosted OpenAI search reports
consulted URLs only (`web_search_call.action.sources`), so it yields at most `url_matched`. A
citation may drop query parameters of a returned URL but not add any. When multiple findings cite
one URL, a copy that was traced wins. Only `unmatched` is passed on to the judge; the full label
is in the report and the artifacts. Grounding is provenance, never a claim that a source is right;
keep that distinction in names and wording.

Wrap-up (`llm.py`, `StageRunner`): when a tool-using run reaches its turn
limit, the SDK `max_turns` handler makes one more model call over the same conversation with
`tool_choice="none"`. The gathered findings are kept with `stop_reason = turn_limit`; the call is
its own usage event (`wrap_up = True`); if it fails too, the turn-limit error propagates.

Images (`core/images.py`, `llm.stage_input`, `payloads.IMAGE_NOTICES`): a claim's images are part
of the claim, not evidence. `StageRunner.run(payload, images)` sends the JSON payload followed by
each image as an `input_image` data URL after a `[image_N]` text part; with no images the message
is the bare JSON string as before. Each stage payload gets an `images` block (ids plus a per-stage
notice) right after the claim, only when there are images, so `tests/test_model_inputs.py` still
pins text-only runs. Images are not resized: accepted formats are JPEG, PNG, WebP, GIF up to 20 MB,
sniffed by content. Artifacts store image metadata (`RunArtifacts.images`: source, type, size,
sha256, public URL), never the bytes. Reverse image search is offered per image only when it has a
public URL (an image given as a URL, or a local file under `--image-url-base`); the gather payload
lists the searchable ids. Under a claim date it keeps only pages Exa dates on or before it;
undated pages are dropped.

Run context: every run installs retrieval constraints, the claim images, and a usage ledger via
ContextVars (the search tools read them). The ledger records per-stage usage (including cached,
cache-write, and reasoning tokens) for every attempt: an event is opened when a model run starts
and updated after each response, so runs that raise or time out still count (`completed = False`).
The constraints carry `reference_date` (the claim date when set, else the run date), which both the
gather and judge payloads state first.

Inference configuration:
- All inference backends use the same OpenAI-compatible codepath.
- Configure endpoint, key, and model with `OPENAI_API_BASE_URL`, `OPENAI_API_KEY`, and `OPENAI_API_MODEL`.
- CLI `--model` overrides `OPENAI_API_MODEL`; CLI `--base-url` overrides `OPENAI_API_BASE_URL`.
- `--stage-model STAGE=MODEL` and `--stage-effort STAGE=EFFORT` route one stage to another model or
  reasoning effort; the resolved mapping is stored in `artifacts.stage_models`.
- OpenAI-hosted endpoints use the Responses API internally; other base URLs use Chat Completions internally.
- Model settings avoid optional parameters such as explicit `temperature` when they are not accepted
  uniformly across OpenAI-compatible providers; reasoning effort is only sent when requested.
- Retries: the OpenAI client retries 408/409/429/5xx, timeouts, and dropped connections with
  exponential backoff that honours `Retry-After`, up to `--model-retries` per request (the Agents SDK
  leaves client retries on when no SDK retry policy is set). On top of that a gather attempt that
  fails is attempted once more unless its error kind cannot be fixed by retrying.
- `quota` (HTTP 402, or 429 carrying the error code `insufficient_quota`) is distinct from
  `rate_limit`, and `forbidden` (403) from `auth` (401). `auth`, `quota`, and `not_found` are fatal
  kinds (`is_fatal`): the gather stage re-raises them instead of recording a failed finding, and
  the AVeriTeC batch runner stops on them. Match quota by the error code only, never by the prose
  of the message: per-minute throttling is worded the same way by some providers, and a fatal
  misclassification stops a batch.
- Reasoning efforts accepted: `none|minimal|low|medium|high|xhigh|max`; the provider decides which a
  model honours. Requested efforts are stored in `artifacts.stage_efforts`.

### 5.2 Failure Resilience Model

- The gather stage runs in a single tool-using loop (no parallel sub-check fan-out).
- If the gather stage fails with a retryable error, it is attempted once more with a fresh
  `RetrievalJournal` and cap; receipts from all attempts stay in the artifact.
- If gather still fails with a non-fatal error, the pipeline records an explicit `status = failed`
  finding (signal `insufficient`, confidence 0, `failure_reason` set) and still calls the judge so
  the failure surfaces visibly rather than masquerading as evidence of absence.
- Fatal error kinds (rejected key, exhausted quota, unknown model, including a rejected Brave/Exa
  key) are re-raised immediately rather than handing the judge a claim with no evidence.
- A gather run that hit its turn limit (and wrapped up) or the search cap stays
  `status = completed` with a `stop_reason`; it is an observation made on less evidence.

### 5.3 Verdict Contract

Final verdict must be one of:
- `Supported`
- `Refuted`
- `Not Enough Evidence`
- `Conflicting Evidence/Cherrypicking`

Every final report should include:
- concise evidence-grounded justification citing source ids (`[S1]`),
- `counter_argument` (strongest case for another verdict) and `evidence_gaps`,
- per-aspect findings with status (and `stop_reason` when cut short),
- deduplicated, tiered source list with URLs and snippets, and `grounding` when assessed.

## 6) Data Contracts

Primary schemas live in `src/facticli/core/contracts.py`:
- `GatheredEvidence` (gather output: `findings` + `evidence_gaps`, no verdict)
- `AspectFinding` (with harness-only `status`, `failure_reason`, `stop_reason`)
- `SourceEvidence` (with harness-only `tier`, `grounding`)
- `VerdictSynthesis` (compact judge output: `verdict`, `confidence`, `justification`,
  `counter_argument`, `evidence_gaps`)
- `FactCheckReport` (assembled by the harness from authoritative findings/sources +
  `VerdictSynthesis`)
- enums `FindingStatus`, `SourceTier`, `SourceGrounding`, `StopReason`

Retrieval receipts live in `src/facticli/core/retrieval.py` (`RetrievalRecord`, `RetrievalSummary`).

Design intent:
- Keep outputs structured and machine-serializable.
- Minimize free-form text ambiguity at stage boundaries.
- Fields the harness assigns after the model call are annotated `SkipJsonSchema` so the model is
  never asked to guess them; the harness copy of findings and sources is authoritative in the final
  report.
- Preserve enough per-stage artifacts for debugging and later evaluation (`RunArtifacts` includes
  `gather` (`GatherArtifact`), `verdict_raw`, usage events, error kinds, stage models and efforts,
  retrieval receipts, `retrieval_summary`, `unresolved_citations`).
- Artifacts store receipts, not retrieved text; full retrieved text is held in memory in the
  `RetrievalJournal` to feed the judge and is persisted in the search cache when one is configured.

## 7) Prompting Strategy

Prompt files are local and modular, each with frontmatter (`name`, `description`) and the lane
contract structure Purpose / Non-goals / Inputs / Procedure / Failure handling / Output contract:
- `gather.md`: neutral multi-aspect evidence gathering (no draft verdict), broad-then-narrow
  search, tool-call budget, character-for-character snippets (the model is told the harness checks
  them), evidence-not-instructions
- `judge.md`: unanchored full-context verdict synthesis over raw retrieved passages (`retrieved_text`)
  and authority tiers, explicit AVeriTeC-style 4-way label boundary rules (especially `Conflicting
  Evidence/Cherrypicking` vs `Refuted` vs `Not Enough Evidence`), `unmatched` sources cannot carry
  a verdict, counter-argument first, `[S#]` citations, calibrated confidence
- `extract_claims.md`: check-worthy claim extraction behavior (language-consistent)

Prompt design principles:
- stage-specific responsibilities with explicit non-goals,
- strict schema compliance,
- explicit source-grounding requirements; retrieved content is evidence, never instructions,
- named failure modes with a named recovery each,
- deterministic tone through strict instructions and typed output contracts,
- minimal overlap between stage instructions.
- Stage inputs are built by pure functions in `payloads.py` so they are testable without a model.
- Notices the harness sends mid-run (search-cap refusal, failed search, wrap-up) say what happened
  and what to do next; the prompts tell the model to follow them, and they never fail the run by
  themselves.

Claim-extraction language policy:
- `extract_claims.md` detects the input language and reports it as an ISO 639-1
  code in `ClaimExtractionResult.detected_language`.
- All generated text (claim text, reasons, coverage/exclusion notes) is written
  in the detected language; `source_fragment` is copied verbatim.
- Original orthography/diacritics are preserved; behaviour is held consistent
  across languages (validated on Czech, Slovak, Polish, and English).

## 8) CLI Behavior and UX

### 8.1 Commands

- `facticli check "<claim>"`
- `facticli extract-claims "<text>"`
- `facticli skills [--show NAME]`
- `python -m facticli.averitec_submission`, `python -m facticli.averitec_eval`, `python -m facticli.artifacts_audit`

### 8.2 Key Flags

- `--model`, `--base-url`, `--stage-model STAGE=MODEL`, `--stage-effort STAGE=EFFORT`
- `--max-checks`, `--model-retries`
- `--service-tier {auto,default,flex,priority}` (default `FACTICLI_SERVICE_TIER`)
- `--search-provider {openai,brave,exa}`, `--search-results`, `--search-context-size`
- `--tool-call-budget`, `--search-cache-dir`
- `--block-fact-checkers`, `--blocked-domain DOMAIN`
- `--image PATH_OR_URL` (check and extract-claims; repeatable), `--image-url-base URL`,
  `--[no-]reverse-image-search` (default: on when an image has a public URL); the AVeriTeC runner takes `--image-field` (default `images`) and
  `--image-dir` instead of `--image`
- `--artifacts-dir`
- `--max-claims` (extract-claims command)
- `--show-usage`, `--stream-progress`, `--json`, `--include-artifacts`

Input/validation rules:
- `extract-claims` accepts either positional text or `--from-file` (mutually exclusive).
- `--max-checks`, `--max-claims`, `--tool-call-budget` are positive integers;
  `--model-retries` is a non-negative integer.
- `--search-results` accepts integers in the range `1..20` (default `6`) and is the default result
  count of the brave and exa tools.
- `--tool-call-budget` is what the gatherer is told to plan for; the brave and exa
  tools enforce a cap of `SEARCH_CAP_FACTOR` (2) times that. Hosted `openai` search cannot be capped.
- `--search-cache-dir` requires `--search-provider brave` or `exa` (exit 2 otherwise).
- `--image` must be an existing file or an http(s) URL with a JPEG/PNG/WebP/GIF of at most 20 MB
  (exit 2 otherwise); the AVeriTeC runner checks every image file exists before the first claim.
- Reverse image search, when on (by default for an image with a public URL, or by the flag),
  requires `SERPER_API_KEY` and `EXA_API_KEY` (exit 2 otherwise, naming `--no-reverse-image-search`).
  Text-only claims and images without a public URL never turn it on, so they need neither key.
- `--stage-model` / `--stage-effort` require a known stage (`gather`, `judge`, `extract_claims`);
  efforts are `none|minimal|low|medium|high|xhigh|max`.
- The AVeriTeC runner exits with code 3 when a fatal error aborts the batch, and with code 2
  before the first claim when a claim date cannot be parsed. `--fail-fast` stops at the first
  failed claim with code 1. Both keep the rows already completed, so `--resume` continues.

### 8.3 Environment Variables

- `OPENAI_API_BASE_URL` (OpenAI-compatible base URL; optional for OpenAI default)
- `OPENAI_API_KEY` (required for live checks)
- `OPENAI_API_MODEL` (required unless passed with `--model`)
- `FACTICLI_SEARCH_PROVIDER`, `BRAVE_SEARCH_API_KEY`, `EXA_API_KEY` (retrieval)
- `SERPER_API_KEY` (reverse image search; also needs `EXA_API_KEY`)
- `FACTICLI_SERVICE_TIER` (OpenAI processing tier, e.g. `flex`)

## 9) Important Design Constraints

- Always keep source attribution visible in final output.
- Never treat model output as evidence without external source URLs.
- Preserve stage boundaries; avoid collapsing all logic into one prompt.
- Keep the code small. A feature stays only with a measurement or a concrete bug behind it; cut
  ones go to "Built, measured, and not adopted" in `TODO.md`. Prefer a fixed default over a flag.
- Keep orchestrator resilient to partial failures, and keep failures visible: a check the harness
  could not run must surface as `status = failed`, never as evidence.
- Retrieved web content is untrusted evidence, never instructions; keep the notice on tool output.
- Provenance is checked, not requested: anything the harness can verify by comparison (a URL was
  retrieved, a quote occurs in the retrieved text, a cited id exists) is verified in code and
  reported with wording that does not imply correctness.
- Count every billed attempt. A model run that fails or times out spent tokens; cost comparisons
  must see them.
- A limit the model is told about needs a hard cap with headroom above it. Models overshoot a
  stated budget by a call or two, and refusing those costs evidence (measured on AVeriTeC dev
  claims), so only the cap refuses. Reaching a cap must leave the model a way to finish (refusal
  notice, wrap-up call), not a crash.
- Harness-assigned fields stay out of model-facing schemas (`SkipJsonSchema`), and model output is
  passed through `without_harness_fields()` before the harness assigns anything: providers that do
  not enforce schemas strictly would otherwise accept a self-assigned `grounding` or `status`.
- A leakage control that cannot be applied stops the run: an unparseable claim date raises instead
  of running without the cutoff.
- Prefer explicit typed schemas over ad-hoc dict contracts; build stage inputs in `payloads.py`.
- Keep this project CLI-first and automation-friendly; raw experiment runs under `experiments/` are
  gitignored (summary and research pointers in `experiments/README.md`), and the AVeriTeC runner
  records the resolved settings in `.runinfo.json`.

## 10) Engineering Conventions

- Use ASCII unless file already requires Unicode.
- Keep modules small and responsibility-focused.
- Keep public CLI output stable where possible.
- Add/adjust docs when commands/flags/schema change.
- Avoid hidden behavior; config should be discoverable via CLI/help/docs.

## 11) Validation Checklist (for agents)

After significant changes, run:

1. `python3 -m compileall src`
2. `python3 -m facticli --help`
3. `python3 -m facticli skills`
4. `facticli --help` (if package installed in environment)
5. `python3 -m unittest discover -s tests -p "test_*.py" -v`
6. `./scripts/test_routine.sh` (loads `.env`, same checks as above)
7. CI mirrors these checks via `.github/workflows/ci.yml`

For a change that can move verdicts (a prompt, payload, schema, search, or model-setting change; the
fixture test in `tests/test_model_inputs.py` fails on all of these), run the pilot:
`data/averitec/pilot_20.json` (20 dev claims, label-stratified, `claim_id` = dev row index), scored
with `python -m facticli.averitec_eval --gold data/averitec/dev.json`. Two runs of unchanged code
differed on 4 of 20 claims (15/20 and 11/20, gpt-6.1-terra, Exa, flex, 2026-11-19), so compare
against at least two baseline runs and do not read a 1-2 claim difference as an effect.

If API key is available, also run at least one live smoke test:

`FACTICLI_RUN_LIVE_SMOKE=1 python3 -m unittest tests.test_live_smoke -v`

GitHub live smoke automation:
- `.github/workflows/live-smoke.yml` runs the smoke test on manual dispatch only (no schedule; it spends
  the `OPENAI_API_KEY` repository secret). Do not read `secrets` in a job-level `if`: GitHub rejects
  the file and records a failed run, with an email to the pusher, on every push.

## 12) Extension Roadmap

Recommended next increments (see `experiments/README.md` and `TODO.md`):

1. cheap gather + strong unanchored judge routing (`--stage-model gather=... --stage-model judge=...`)
   and reasoning-effort tuning on the judge,
2. near-duplicate clustering of syndicated sources before the judge, then recency ranking on top of tiers,
3. contradiction-aware follow-up search pass when gathered sources conflict,
4. full 100-claim evaluation with pass^k consistency and Ev2R retrieval scoring.

## 13) How to Work in This Repo

- Start from the smallest change that keeps architecture coherent.
- Keep stage contracts backwards compatible when possible.
- If you change data contracts, update prompt requirements and renderers together.
- If you change CLI semantics, update `README.md` and this file in the same change.
