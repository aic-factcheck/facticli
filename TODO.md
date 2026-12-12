# facticli Bootstrap TODOs

- [x] Define package layout and Python packaging metadata (`pyproject.toml`, `src/`).
- [x] Implement typed fact-checking data contracts (plan, findings, verdict, sources).
- [x] Add Codex-inspired prompt modules as reusable local skills (`plan`, `research`, `judge`).
- [x] Build `openai-agents` pipeline:
  - [x] planner agent to decompose claim into parallelizable checks
  - [x] researcher agent (with open web search tool) for each check
  - [x] judge agent to synthesize final veracity verdict + justification + sources
- [x] Implement CLI entrypoint (`facticli check`) and output formatting (text + JSON).
- [x] Document architecture and usage in `README.md`.
- [x] Run lightweight validation (`python -m compileall`, CLI `--help`).

## Quality hardening backlog

- [x] Normalize planner output before research (strip/repair `aspect_id`, question text, and query lists).
- [x] Add bounded retries for per-check research and preserve partial results under flaky retrieval.
- [x] Make Brave query fan-out resilient: keep successful query payloads when others fail.
- [x] Replace silent CLI coercion with strict argument validation for positive/ranged integer flags.
- [x] Reject ambiguous claim-extraction input (`text` + `--from-file`) with explicit error.
- [x] Tighten prompt guidance around source quality, corroboration, and time-sensitive claims.
- [x] Add optional CLI progress streaming for plan + per-check research updates.
- [x] Add an opt-in bounded review loop that can request targeted follow-up research rounds.

- [x] Add provider-agnostic retry/backoff taxonomy (timeouts, rate limits, transient network, schema mismatch) — `core/errors.py` + SDK `ModelRetrySettings` policy (2026-09).
- [x] Persist per-round metrics/artifacts for evaluation of follow-up loop effectiveness (FileRunArtifactRepository + per-stage usage/latency events).
- [ ] Add contradiction-specific follow-up planning so mixed findings trigger resolution checks automatically.
- [x] Add source quality scoring and ranking (authority, recency, primary-source preference, duplication) — deterministic tiers in `core/source_quality.py`; judge weighs tiers (2026-09). Recency/duplication ranking beyond tiers still open.
- [ ] Add contradiction-focused synthesis checks for `Conflicting Evidence/Cherrypicking`.
- [x] Expand deterministic tests for prompt/schema drift and renderer behavior (schema exclusion, lane-contract sections, renderer, payload builders; 2026-09).
- [x] Add dataset-driven regression/evaluation CLI with artifact logging (`facticli.averitec_eval`: label metrics + vendored Ev2R judge scorer; submission runner: `--artifacts-dir`, `--run-info`, `--resume`).

## Benchmark instrumentation (2026-07, for the EACL paper experiments)

- [x] Per-stage token usage and latency tracking wired into run artifacts.
- [x] Leakage controls: fact-check-domain blocklist (`--block-fact-checkers`, `--blocked-domain`) and per-claim evidence date cutoff (`--claim-date-field`; Brave freshness cap + post-hoc source filter; raw findings kept in artifacts for the leakage audit).
- [x] Closed-world mode: `knowledge_store` search provider (removed in the 2026-12 lean-down; never validated end-to-end, preserved in git history at `74f02d2`).
- [x] AVeriTeC eval CLI: accuracy/macro-F1/per-label/confusion/FP-rates + Ev2R QA-recall with configurable judge (`--ev2r`, threshold note: 0.5 local FEVER-8 parity vs 0.44 on the permanent HF leaderboard).
- [x] Leakage audit script over persisted artifacts (fact-check-domain hit rates, post-claim-date evidence rates, leaked-vs-clean accuracy split) — `python -m facticli.artifacts_audit` (2026-09).
- [x] No-harness single-agent baseline mode (same model + web tool + token budget, single prompt) — `--strategy single_agent` (2026-09).
- [ ] Submit final config to the permanent HF leaderboard (https://huggingface.co/spaces/fever/AVeriTeC).

## Harness modernization (2026-09, from Codex / pi / OpenClaw / 2026 harness + fact-checking survey)

Source survey: Codex CLI (typed context fragments, rollout token budgets, reviewer rubric + schema,
Guardian trust taxonomy, middle-elision truncation, per-role sub-agent TOML, web-search trust modes),
pi (~1k-token prompts, tools declare their own prompt snippets, typed terminal tool, tree sessions,
fixed compaction template), OpenClaw (tool policy filters schemas before the call, untrusted-content
wrapping, failover taxonomy, role-specific models, lane contracts with non-goals), and 2026 papers
(unverified-vs-insufficient findings, evidence ablation, cherry-pick override, citation faithfulness,
authority tiers, temporal leakage, alignment bottleneck, per-step effort routing, pass^k evals).

### A. Contracts and evidence quality
- [x] `AspectFinding.status` (`completed` | `failed` | `budget_exhausted`) + `failure_reason`: a check
      that crashed/timed out is a missing observation, not evidence of absence; judge prompt and renderer
      treat the two differently (Claude Code `/deep-research`, silent-failure taxonomy, Codex
      `guardian_context_omission`).
- [x] `SourceEvidence.tier` deterministic authority tiering (primary/official, reference, major outlet,
      fact-checker, other, user-generated) computed in the research stage from a domain table and
      surfaced to judge + renderer (AuthorityBench: explicit authority metadata in the prompt helps).
- [x] `VerificationCheck.acceptance_criteria`: planner emits "done when ..." rubric per check; reviewer
      grades checks against the rubric instead of vibes (Codex review rubric, rubric-guided verification).
- [x] Judge input restructuring: findings grouped by signal with counts, stable source ids (`S1..Sn`),
      verbatim snippets next to summaries; justification cites source ids; mandatory
      `counter_argument` (strongest case for a different verdict) and `evidence_gaps`
      (cherry-pick override; "Who is the Agent to Blame"; Anthropic generator/evaluator split).
- [x] `ReviewDecision.gaps` + per-follow-up `priority`: reviewer emits gap descriptions that seed
      targeted follow-up queries (PROClaim progressive RAG, WKGFC adaptive expansion).

### B. Harness robustness
- [x] Retry/backoff taxonomy: SDK `ModelRetrySettings` with a facticli policy (retry 408/409/429/5xx,
      network, timeout; never 400/401/403/404/context overflow), exponential backoff with jitter,
      per-run retry cap, and `error_kind` classification recorded in artifacts
      (OpenClaw failover semantics, Codex `request_max_retries`).
- [x] Run-level token budget ledger (`--token-budget`): planner + N researchers + review rounds + judge
      share one ledger; when exhausted, remaining checks become `budget_exhausted`, follow-up rounds are
      skipped, and the report says so (Codex rollout budget / `<rollout_budget>` reminders).
- [x] Tool-output truncation with header + middle elision for Brave / knowledge-store results, and
      explicit untrusted-content markers on every search payload (Codex output-truncation, OpenClaw
      `EXTERNAL_UNTRUSTED_CONTENT`, Guardian "tool outputs are untrusted evidence").
- [x] Per-stage model and reasoning-effort routing: `--stage-model STAGE=MODEL`,
      `--stage-effort STAGE=low|medium|high` (OpenClaw `utilityModel`/`subagents.model`, ARES per-step
      effort routing, ClaimCheck small research models + frontier judge).
- [x] Cached/reasoning token accounting in usage events (prompt-cache hit rate is the cost metric;
      static instructions first, volatile payload last).

### C. Prompts as lane contracts
- [x] Rewrite all skill prompts as contracts: Purpose / Non-goals / Inputs / Procedure / Failure handling
      / Output contract (OpenClaw lane contracts, NLAH failure taxonomy, Codex terse formatting rules).
- [x] Researcher: broad-then-narrow search, tool-call budget, evolving-note compression before answering,
      evidence-not-instructions rule, verbatim snippets, "do not adjudicate the claim"
      (Anthropic multi-agent research, Open Deep Research compress-then-return).
- [x] Planner: avoid over-decomposition when evidence cannot be aligned to sub-checks
      (alignment bottleneck), explicit temporal check policy, acceptance criteria.
- [x] SKILL.md-style frontmatter (`name`, `description`) on prompt files; `facticli skills` reads
      descriptions from the files; `facticli skills --show NAME` prints a prompt (pi / Codex skills).

### D. Observability, evaluation, baselines
- [x] Citation URL health pass (`--verify-sources`): HEAD/GET each cited URL, Wayback fallback,
      `url_status` live/archived/broken recorded per source ("Detecting and Correcting Reference
      Hallucinations", "Cited but Not Verified").
- [x] Artifact audit CLI (`python -m facticli.artifacts_audit`): leakage stats over persisted runs
      (fact-check-domain hits, post-claim-date sources, removed-source counts) and evidence-dependence
      ablation (re-judge with findings removed; flag verdicts that survive) (FAE/REAL, BrowseComp eval
      awareness).
- [x] Eval CLI: pass^k / per-claim verdict consistency across repeated submissions
      (Anthropic "Demystifying evals").
- [x] No-harness single-agent baseline (`--strategy single_agent`): one agent, same model + search tool,
      one prompt, same output contract; for the harness-vs-no-harness experiment.
- [x] Text renderer: source tiers, failed-check markers, counter-argument, usage/budget footer
      (`--show-usage`).

### E. Configuration
- [x] `facticli.toml` config file with `[defaults]` and `[profiles.<name>]` (`--config`, `--profile`,
      `FACTICLI_CONFIG`); CLI flags override profile values (Codex `config.toml` profiles, pi settings
      layering).

### Considered and deliberately not adopted (for now)
- Persistent memory tiers / dreaming / standing intents (OpenClaw): fact-checks are stateless per claim;
  revisit if a monitoring service is built.
- Heartbeat / cron scheduling: outside the CLI's scope; GitHub Actions covers periodic smoke runs.
- Free-form sub-agent spawning tools (Codex multi-agent v2): the fixed plan -> research -> review ->
  judge graph is the point of the research; the bounded review loop already covers adaptive depth.
- Context compaction: per-check research runs are short (<= max_turns); compaction would add cost
  without benefit. Tool-output truncation covers the actual bloat source.
- Debate-style judging (DebateCV / PROClaim): survey shows a single strong judge call often matches or
  beats debate; counter-argument field captures the cheap half. Left as a future `--judge-mode` flag.

## Harness modernization II (2026-11, second survey)

Second pass over Codex, pi, OpenClaw, Hermes, Claude Code, DeerFlow, opencode, deepagents, and
GPT-Researcher. Since 2026-09 these harnesses added little agent structure; the new work is
deterministic bookkeeping around the model: checking what the model claims against an execution
record, naming every way a run can end, billing failed attempts, replaying retrieval. The survey
was read by research agents and the individual harness citations were not re-verified.

### Adopted
- [x] Retrieval journal + source grounding: each research run records what its search tools returned;
      every cited source is labelled `quote_matched` / `url_matched` / `unmatched` by string comparison
      (`core/retrieval.py`, `core/grounding.py`). The judge and reviewer are told about `unmatched` only.
- [x] Hard search cap enforced by the tools at twice the advertised `--tool-call-budget`.
- [x] Wrap-up call: a research run at its turn limit gets one tools-off call instead of failing.
- [x] Usage ledger counts every attempt (failed, timed out, wrap-up) and records cache-write tokens.
- [x] Record/replay cache for Brave responses (`--search-cache-dir`).
- [x] Error taxonomy: `quota` vs `rate_limit`, `forbidden` vs `auth`, `refusal`; fatal kinds (auth,
      quota, unknown model, rejected Brave key) abort the run and the AVeriTeC batch (exit code 3).
- [x] Reference date (claim date, else today) in the research, review, judge, and single-agent payloads,
      not the planner's; reasoning efforts up to `max`.
- [x] AVeriTeC evidence rows each state a different fact (one row per finding first, then snippets).
- [x] Fixed along the way: `--search-results` had no effect; `blocked_domains` and `search_results`
      in `facticli.toml` were ignored and file values skipped validation; Brave results reached the
      model with `<strong>` markup; an unparseable claim date silently disabled the evidence cutoff.

### Measured (gpt-5.6-terra, first 10 claims of `dev_20.json`, Brave, fact-checkers blocked, claim-date cutoff)
Single runs per configuration unless stated, so a difference of one or two claims is noise.
- Old code 9/10 correct at 90.5k tokens per claim. This code 8/10 at 98.3k, agreeing with old on 9 of
  10 claims. The one difference (claim 18, gold `Conflicting Evidence/Cherrypicking`, a deadline
  rule that holds in some states stated as universal) is judge sampling, not a regression. Research
  finds the same split in old and new runs; the old 9/10 rests on one `Conflicting` call. End to end,
  old code then answered `Refuted` 3 of 3 times. On fixed findings judged 30 times each, the old and
  the current judge both answer `Conflicting` 3/30; the current judge without the reference date
  3/30, with the old `judge.md` 6/30 (noise at this n). Nothing in the old judge to bring back.
- Provenance: 57 of 57 cited sources `quote_matched` in the final run. An earlier run had 62 of 64, one
  `url_matched` (table text re-typed with separators) and one `unmatched` (the researcher wrote
  `..._JUDICIARY.pdf` where the search had returned `...-JUDICIARY.pdf`). With hosted OpenAI search,
  24 of 24 `url_matched`. In one review-enabled run the judge mis-copied a URL into its own source list.
- Reference date in the planner input: on claim 270 ("House Speaker Nancy Pelosi said ...") the planner
  then added a check on whether she was Speaker on that date; it came back `supports` and the verdict
  went from `Refuted` to `Not Enough Evidence` in 3 of 3 runs (old code: 1 of 3). Withholding the date
  from the planner only: 1 of 3, and no such check.
- Search cap enforced at the advertised budget (1x): calls refused in 6 of 20 checks, 7/10 correct. At
  2x: one check in about 20 reaches it (19 searches attempted against a budget of 8); it still returned
  a finding.
- Turn limit forced to 3 (4 claims): the old code lost a check and its ledger showed 4k tokens for a
  claim that spent about 120k; with the wrap-up call no check failed.
- 40 to 50% of input tokens were billed cache writes, which the old ledger did not record.
- Evidence packing, 40 saved reports scored twice with Ev2R (gpt-5.2): mean recall 0.72 with distinct
  rows vs 0.63 with one summary per source; better on 8 of 10 claims, worse on 1. The old packing put
  8.6 rows per claim into the submission but only 2.9 distinct answers.
- Harness audit (2026-11-19, same setup, 10 claims): 8/10 correct at 103k tokens per claim, research 92%
  of tokens (plan 1.8k, judge 6.9k). 20 checks, 3.8 model requests and 8.6 searches each; no failed
  attempt, timeout, wrap-up call, or cap refusal. The retry, timeout, wrap-up, and cap machinery costs
  nothing when it does not fire, so the spend is evidence tokens.

### Built, measured, and not adopted
- Lower search budget (`--tool-call-budget 5` instead of 8, 2026-11-19): 32% fewer tokens (69.7k per
  claim) but 6/10 correct instead of 8/10, both losses turning into `Not Enough Evidence`. Rerun twice
  at budget 8 on the same code: claim 307 `Refuted` both times, so that loss is the budget; claim 270
  `Not Enough Evidence` once (it flips at budget 8 too, see above). Fewer searches cost verdicts, as
  with the 1x cap.
- Page reading (`fetch_page` on search results, Wayback snapshot under a claim date, visible-text
  extraction, passage selection): 42% more tokens, no verdict change, and only 13 of 40 reads found a
  snapshot from before the claim date. It also adds a fetch surface (SSRF checks, a DNS-rebinding
  gap). Worth another look for undated claims, where pages are read live.
- Schema-repair call after invalid structured output: never fired in a real run, and on tool-using
  stages it turned "the model answered in prose" into a tools-off answer that looked like a normal
  finding. A failed check that is retried with tools is the better outcome.
- Deterministic reviewer flags (single source, low tier only, conflicting checks, ...): most restate
  fields already in the review payload, and no review-enabled run was measured.
- A separate `--tool-call-cap` flag: the only other setting tried (1x) cost a verdict.

### Open
- [ ] A run that raises (planner or judge failure, fatal abort) saves no artifact, so its spend is
      missing from the audit and from the batch manifest.
- [ ] Brave monthly-quota exhaustion is not told apart from throttling (response shape unverified);
      it shows up as failed searches in the receipts, not as a fatal error.
- [ ] Near-duplicate clustering of syndicated sources before the judge.
- [ ] Hosted OpenAI search: blocklist is applied post hoc; the API's `filters` only allow-list.
- [x] `facticli check` offered `--search-provider knowledge_store` with no way to point at a store, so
      every check came back insufficient; it now refuses it (2026-11-19).

## Simplification (2026-11-19)

Goal: keep the measured pipeline, drop what no measurement or bug supports. Ideas came from three
independent read-only reviews (Codex gpt-6.2-sol, Gemini 4 Argon, Claude Opus 5.5) that agreed on
the ranking below. Code before the change: git tag `pre-simplify`.

### Removed
- Review loop (`--feedback-rounds`, `--follow-up-checks`, `review.md`): off by default, never in a
  measured run, no scored comparison with and without it.
- Single-agent baseline (`--strategy single_agent`, `single_agent.md`): no result was ever recorded.
  Restore from the tag if the paper needs the decomposition ablation.
- Token budget, retry budget, `budget_exhausted`, and the SDK retry policy: no measured run set a
  budget. Transient errors are now retried by the OpenAI client (`--model-retries`, honours
  `Retry-After`); fatal kinds still abort, failed-attempt tokens are still counted.
- Citation URL health pass (`--verify-sources`, `url_status`, `archived_url`): ran after the judge,
  so it never affected a verdict or a submission.
- TOML config profiles (`facticli.toml`, `--config`, `--profile`): experiments are scripts with
  explicit flags, and the batch runner records the resolved settings.
- The core/application/adapters layering: six Protocols with one implementation each, five stage
  classes, three services, a factory, an artifact repository, and six adapter classes became
  `pipeline.py` + `llm.py` + `payloads.py` + `config.py`. Typed progress events became text lines.

### Kept, and why
- Plan -> parallel research -> judge, the prompts, and every stage payload: they produce the measured
  results. `tests/test_model_inputs.py` pins all model-facing inputs to what the pre-simplification
  code sent (recorded from it), so the refactor cannot move a verdict except by sampling.
- Leakage controls, source tiers (the judge prompt uses them), grounding (cheap; feeds `unmatched` to
  the judge), the 2x search cap and wrap-up call (measured), the usage ledger (cost tables), the
  search cache, Brave/Exa/hosted/knowledge-store providers, the AVeriTeC runner, scorer, and audit.

### Not done (considered)
- Leaving the Agents SDK for a hand-written loop: about 200-450 lines for Responses + Chat
  Completions with tools, structured output, reasoning items, usage, and the wrap-up call, and it
  loses `ScriptedModel` tests; the SDK is now confined to `llm.py`, so the switch stays cheap if the
  SDK keeps changing. litellm: a large dependency for what OpenAI-compatible endpoints already give.
  pi (pi-ai / pi-agent-core) is TypeScript: a full rewrite of the runner, scorer, tests, and the
  deployed extractor for no verdict gain.
- A judge that returns only its synthesis (no echoed findings/sources): fewer output tokens, but it
  changes the judge's schema, so it needs a measurement first.

### Pilot set
`data/averitec/pilot_20.json`: 20 dev claims (10 Refuted, 4 Supported, 3 Conflicting, 3 NEE; seed
2026), `claim_id` = dev row index. Baseline, unchanged code, gpt-6.1-terra, Exa, flex, max 4 checks,
search budget 8, fact-checkers blocked, claim-date cutoff: 15/20 and 11/20 on two runs; the runs
disagree on 4 claims (pass^2 0.55). Conflicting recall 0/3 in both runs. About 58k tokens and 55 s
per claim.
After the simplification (same settings, one run): 12/20, inside the baseline's 11-15; agreement
over the three runs 0.7, no failed attempts or checks, 68k tokens (14.8 searches vs 12-13) and 47 s
per claim. With byte-identical model inputs these differences are sampling.

## Images (2026-11-25)

Claim images became a modality: `--image` on `check` and `extract-claims`, image fields in the
AVeriTeC runner, and an optional reverse image search tool. Design notes (from DEFAME, the VeriTaS
baselines, Codex, pi, Gemini CLI):
- Images go into the stage's user message as `input_image` data URLs, each after an `[image_N]`
  text part, and the payload gets an `images` block (ids + per-stage notice). Text-only requests are
  byte-identical to before, so `tests/test_model_inputs.py` still pins AVeriTeC behaviour.
- What an image shows is the claim, not evidence; evidence about it needs a source URL.
- No resizing (Codex and pi resize; the providers already scale, and no measurement asked for it).
- Reverse image search: Serper Lens (needs a public image URL; inline data is refused with
  "The url is invalid") plus Exa `/contents` for publication dates and focused highlights. Lens
  matches carry no dates, so under a claim date undated pages are dropped, as for Exa search.
  Probe on AVerImaTeC dev claim 0: 60 Lens matches; Exa dated about 70% of them at $0.001 a page.
- Lens matches are memoized per image URL for the life of the tool: researchers re-call it on the
  same image with a new `focus` (claim 16: 3 calls on one image in one check).

### Measured (AVerImaTeC dev pilot, `data/averimatec/pilot_20.json`)
Built by `scripts/fetch_averimatec.py` (not in the repository). 20 label-stratified dev claims (9 Refuted, 6 NEE, 4 Supported, 1 Conflicting; all non-Refuted dev
claims plus every 15th Refuted), gpt-6.1-terra, Exa, default tier (flex was unavailable), max 4
checks, budget 8, fact-checkers blocked, claim-date cutoff, two runs per configuration
(`experiments/2026-11-25_images/run.sh`):

| Configuration | Correct, run 1 / run 2 | Agreement | Tokens per claim | Time per claim | Searches / image searches per claim |
| --- | --- | --- | --- | --- | --- |
| Text only (images withheld) | 8 / 9 | 0.95 | 53k | 74 s | 9.8 / 0 |
| Images | 9 / 10 | 0.85 | 121k | 90 s | 18.4 / 0 |
| Images + reverse image search | 11 / 11 | 1.00 | 112k | 105 s | 14.3 / 3.5 |

- Reverse image search is the part that moves verdicts: claims 36, 70, and 86 were right in both
  runs with it, and in at most one images-only run and no text-only run. Images alone fixed 135
  (both runs). Claim 19 (NEE) went wrong in 3 of the 4 runs that showed the image and in neither
  text-only run.
- Reverse-image pages were about 40% of the sources cited in the final reports.
- Images double the cost mostly through planning, not image tokens: the planner makes 2.6 checks
  per claim with images against 1.6 without (it adds provenance checks), so researchers search more.
- 7 claims are wrong in all six runs (16, 45, 68, 69, 104, 119, 151). The judge answers Not Enough Evidence where AVerImaTeC's gold
  says Refuted because the image is unrelated to the claim (104, 119) or Supported because the event
  is real (68, 151); under the cutoff reverse image search finds no dated page for 16 and 104.
- Cost of the tool: about 3.5 calls per claim, 3 Serper credits each (fewer with the memo), and
  Exa page reads at $0.001 a page.

### Open
- [ ] Judge calibration on image claims: "image does not show what the claim says" should refute
  (AVerImaTeC gold), not leave the claim unproven. Measure a judge notice before adopting one.
- [ ] Undated reverse-image matches (social media, Lens-only pages) are dropped under a cutoff;
  a date from the page itself (meta tags, Wayback first capture) could keep some.
- [ ] Video claims: VeriTaS Q3-2026 has 369 of 1000 claims with video (395 videos, median 3 MB).
  Options: Gemini native video, or N frames + transcript for other models (the VeriTaS baselines
  use 5 frames; their paper says a transcript, their code has none).
- [ ] Images returned by tools (page images, Codex `view_image`): the Agents SDK drops them on Chat
  Completions unless moved into a user message (as pi does). DEFAME's "Unimodal Develop" ablation
  costs only 2-4 points, so not first.
- [ ] Score against VeriTaS once a labelled split (verdicts included in the export) is available;
  its target is an Integrity score in [-1, 1], not the four AVeriTeC labels.
- [x] Reverse image search on by default when a claim image has a public URL (measured gain above);
  `--no-reverse-image-search` opts out. Missing keys then exit 2 instead of silently skipping it.

## Single-agent baseline vs pipeline (2026-12-07) & Massive-context `gather -> judge` (2026-12-12)

Held-out 40-claim AVeriTeC comparison (`gpt-6.2-sol` and `gemini-4-neon`, Exa search, fact-checkers blocked, claim-date cutoff; full tables in `experiments/README.md`):
- The old `plan -> research -> judge` pipeline lost to a plain single-agent RAG baseline on `gpt-6.2-sol` (20/40 vs 25/40) and trailed on `gemini-4-neon` (26/40 vs 28/40) at ~2.6x tokens and ~1.6-2x wall time.
- **Adopted (2026-12-12)**: replaced the three-stage split with a lean two-stage **`gather -> unanchored full-context judge`** architecture:
  - Single neutral `gather` agent with rich Exa query-focused highlights (`maxCharacters=4000`, same `$0.007`/search cost), inline authority `tier` on every search result, and bare-domain primary suffix fix (`gov.uk`, `gov.cz`, etc.).
  - Unanchored compact `judge` (`VerdictSynthesis`, ~400 output tokens, no draft verdict) reading the **full raw retrieved passages** from the retrieval journal.
  - Measured across 40 claims (`pilot_20` + stratified `heldout_val20`, `gpt-6.2-sol` + Exa): **29/40 (72.5%) / macro-F1 0.665** vs **27/40 (67.5%) / macro-F1 0.495** for the plain RAG baseline (and `13/20` / `0.560` vs `9/20` / `0.325` for the old 3-stage pipeline at 3x lower latency).
- Lean-down: gitignored raw experiment directories (leaving `experiments/README.md`), removed broken notebooks, stale submission dumps, redundant wrapper script, unmeasured `knowledge_store` provider, and standalone `cli_validators.py`; raised default research timeout to 600 s so slow reasoning models work without patching.

## Testing operations

- [x] Add opt-in live smoke test guarded by environment flags.
- [x] Add a routine runner script for compile + test flow with optional live smoke execution.
