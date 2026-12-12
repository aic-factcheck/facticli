# Experiments overview

Raw experiment runs, artifacts, logs, and scratch scripts live locally under `experiments/<date>_<name>/` and are gitignored so the repository stays lean while full outputs remain inspectable on disk.

## Headline takeaway

`facticli`'s current three-stage pipeline (`plan -> research -> judge`) **does not yet beat a single-agent RAG baseline** (one model with the same search tool inside `facticli`'s harness):

- On 40 held-out AVeriTeC dev claims, the single-agent baseline beats the pipeline on `gpt-6.2-sol` (`25/40` vs `20/40`) and edges it out on `gemini-4-neon` (`28/40` vs `26/40`) at less than half the tokens and roughly half the wall time.
- What *does* consistently help is **the harness around the model** (claim-date cutoff, fact-checker blocklist, retrieval journal and source provenance, hard search cap with turn-limit wrap-up, and full cost accounting), **reverse image search** on multimodal claims, and **explicit label-boundary rules** in the prompt.

All evaluations below use fact-checker domain blocking and claim-date evidence cutoffs.

---

## Summary of measured runs

### 1. Single-agent vs pipeline on 40 held-out AVeriTeC dev claims (`2026-12-07_single_vs_pipeline`)

40 AVeriTeC dev claims outside `data/averitec/pilot_20.json` (18 Refuted, 10 Supported, 6 Conflicting, 6 Not Enough Evidence), Exa search (`fast`, highlights), `max_checks=4`, `tool_call_budget=8`, one run per configuration. Ev2R QA-recall judged by `gemini-3.5-flash` (threshold `0.5`).

| Configuration | Model | Correct | Macro-F1 | Ev2R recall | AVeriTeC score (@0.5) | Tokens / claim (in) | Time / claim | Per-label recall (S / R / NEI / C) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Single agent | `gpt-6.2-sol` | 25/40 | 0.454 | 0.575 | 0.350 | 46k (43k) | 71 s | 0.70 / 0.89 / 0.33 / 0.00 |
| Single agent + label rules | `gpt-6.2-sol` | 25/40 | **0.548** | 0.588 | 0.375 | 47k (44k) | 70 s | 0.70 / 0.72 / 0.17 / 0.67 |
| `facticli` pipeline | `gpt-6.2-sol` | 20/40 | 0.378 | 0.549 | 0.300 | 82k (75k) | 148 s | 0.30 / 0.72 / 0.67 / 0.00 |
| Single agent | `gemini-4-neon` | 28/40 | 0.487 | 0.688 | **0.500** | 85k (67k) | 235 s | 0.90 / 1.00 / 0.00 / 0.17 |
| Single agent + label rules | `gemini-4-neon` | **29/40** | 0.525 | 0.683 | 0.450 | 83k (65k) | 184 s | 0.90 / 1.00 / 0.00 / 0.33 |
| `facticli` pipeline | `gemini-4-neon` | 26/40 | 0.517 | **0.712** | 0.475 | 216k (173k) | 377 s | 0.60 / 0.94 / 0.00 / 0.50 |

Key observations:
- Splitting claims into independent sub-checks hurts `Supported` recall (`0.70 -> 0.30` on sol, `0.90 -> 0.60` on Neon): individual sub-checks frequently return `insufficient`, which the judge reads as `Not Enough Evidence` overall.
- Across all six configurations, at least one configuration solves **36 of 40** claims; the remaining 4 misses are 3 `Not Enough Evidence` and 1 `Conflicting`. Evidence is mostly already retrieved; errors concentrate in the final label call.
- Stating AVeriTeC's label boundaries lifted `Conflicting` recall on `gpt-6.2-sol` (`0/6 -> 4/6`, macro-F1 `0.454 -> 0.548`). `gemini-4-neon` never predicted `Not Enough Evidence` (`0/6` in every configuration).
- Majority vote across configurations/models scored `27-29/40`, no better than the best single configuration (`29/40`).
- Local files: `experiments/2026-12-07_single_vs_pipeline/` (`heldout_40.json`, `run_single.py`, `pipe.py`, `investigate*.md`, `summ.py`, `runs/`).

### 2. Multimodal claims and reverse image search (`2026-11-25_images`)

20 label-stratified AVerImaTeC dev claims (`data/averimatec/pilot_20.json`, fetched via `scripts/fetch_averimatec.py`: 9 Refuted, 6 NEI, 4 Supported, 1 Conflicting), `gpt-6.1-terra`, Exa search, default tier, two runs per configuration.

| Configuration | Run 1 / Run 2 | Agreement | Tokens / claim | Time / claim | Searches / image searches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text only (images withheld) | 8/20 / 9/20 | 0.95 | 53k | 74 s | 9.8 / 0.0 |
| Images attached | 9/20 / 10/20 | 0.85 | 121k | 90 s | 18.4 / 0.0 |
| Images + reverse image search | **11/20 / 11/20** | **1.00** | 112k | 105 s | 14.3 / 3.5 |

Key observations:
- Reverse image search drove the reliable gain (3 claims fixed in both runs, ~40% of final cited sources came from Lens + Exa dating).
- Attaching images roughly doubled token usage because the planner spawned more checks (`2.6` vs `1.6` checks/claim).
- 7 of 20 claims failed in all six runs, mainly because the judge answered `Not Enough Evidence` where AVerImaTeC labels unrelated/miscaptioned images as `Refuted`, or because undated Lens matches were dropped under the claim-date cutoff.
- Local files: `experiments/2026-11-25_images/` (`run.sh`, `summarize.py`, `*.json`, `art_*/`).

### 3. Search provider & service tier pilot (`2026-11-19_pilot`)

6-claim AVeriTeC smoke comparison (`gpt-6.1-terra`, Brave vs Exa, `flex` vs `default` tier) plus 4-claim VeriTaS Q3 text-only smoke check.

- Exa (`fast`) and Brave reached the same accuracy (`3/6`) at ~65k-72k tokens/claim and 11-13 searches/claim, with zero failed checks.
- OpenAI `flex` tier halved LLM cost (~`$0.03/claim` vs `~$0.065/claim`) with similar latency (`51-56 s` vs `75 s`) when capacity was available.
- On `data/averitec/pilot_20.json` (20 claims, `gpt-6.1-terra`, Exa, `flex`), two identical baseline runs scored `15/20` and `11/20` (disagreeing on 4/20 claims, `pass^2 = 0.55`; post-simplification run scored `12/20`). Always compare against at least two runs and do not treat a 1-2 claim delta on `n=20` as signal.
- Local files: `experiments/2026-11-19_pilot/` (`run.sh`, `summarize.py`, `*.json`, `art_*/`).

---

## Pointers for future research (beating the RAG baseline)

1. **Attack the label-decision bottleneck first (highest leverage).**
   - Evidence recall is already high (`~0.68-0.71` Ev2R on Neon), and 36/40 held-out claims are solved by at least one configuration.
   - Calibrate the two minority classes: explicit `Conflicting Evidence/Cherrypicking` boundaries (selective framing / partial truth) and explicit `Not Enough Evidence` criteria (especially for models like `gemini-4-neon` that never abstain). Test with worked examples and >=2 runs on held-out claims.
2. **Fix or replace unconditional decomposition.**
   - Static `plan -> parallel research -> judge` loses `Supported` recall because isolated checks miss shared context and return `insufficient`.
   - Promising alternatives to benchmark against the single-agent baseline:
     - **Single-agent default + structured verification pass** (one investigator gathers evidence with full context, followed by a focused adversarial/calibration check only when evidence is mixed or abstaining).
     - **Conditional decomposition**: only split claims that are genuinely multi-part conjunctions; keep single-assertion claims in one check.
     - **Shared/fuller evidence view for the judge**: avoid information loss between search output and judge synthesis, and cluster syndicated near-duplicates before judging.
3. **Multimodal & VeriTaS gaps.**
   - Image judge calibration: test an explicit rule for when an image is unrelated to or miscaptioned by the claim (`Refuted` vs `Not Enough Evidence` on AVerImaTeC).
   - Recover dates for undated reverse-image matches (HTML meta tags or Wayback first-capture timestamps) so pre-claim social/Lens matches survive the date cutoff.
   - Video claims (369/1000 claims in VeriTaS Q3-2026): sampled frames + transcript or native video input.
   - Score directly on VeriTaS MSE once a labelled split is available.
4. **Measurement discipline.**
   - Pin retrieval with `--search-cache-dir` for paired prompt/architecture comparisons, and run at least 2 seeds/replicates on `pilot_20.json` or `heldout_40.json` before adopting a change into the harness.
