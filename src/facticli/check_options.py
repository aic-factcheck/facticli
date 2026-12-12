"""Flags, environment checks, and runtime config shared by `facticli check` and the AVeriTeC runner."""

from __future__ import annotations

import argparse
import os
from typing import Any

from .config import REASONING_EFFORTS, SERVICE_TIERS, STAGE_NAMES, FactCheckRuntimeConfig, parse_stage_assignments

SEARCH_PROVIDERS: tuple[str, ...] = ("openai", "brave", "exa")


def positive_int(raw_value: str) -> int:
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got: {raw_value!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"Value must be >= 1, got: {value}")
    return value


def non_negative_int(raw_value: str) -> int:
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got: {raw_value!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"Value must be >= 0, got: {value}")
    return value


def search_results_int(raw_value: str) -> int:
    value = positive_int(raw_value)
    if value > 20:
        raise argparse.ArgumentTypeError(f"Value must be between 1 and 20, got: {value}")
    return value


def add_inference_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=None, help="Model name override. Falls back to OPENAI_API_MODEL.")
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL override. Falls back to OPENAI_API_BASE_URL.",
    )
    parser.add_argument(
        "--stage-model",
        action="append",
        default=None,
        metavar="STAGE=MODEL",
        help=(
            "Route one stage to a different model (repeatable). Stages: "
            + ", ".join(STAGE_NAMES)
            + ". Example: --stage-model research=gpt-5-mini --stage-model judge=gpt-5.4"
        ),
    )
    parser.add_argument(
        "--stage-effort",
        action="append",
        default=None,
        metavar="STAGE=EFFORT",
        help=(
            "Reasoning effort per stage for reasoning models (repeatable). Efforts: "
            + ", ".join(REASONING_EFFORTS)
            + ". Example: --stage-effort research=low --stage-effort judge=high"
        ),
    )
    parser.add_argument(
        "--model-retries",
        type=non_negative_int,
        default=3,
        help="Retries of one model request on a transient error: 429, 5xx, timeout, connection (default: 3).",
    )
    parser.add_argument(
        "--service-tier",
        choices=list(SERVICE_TIERS),
        default=os.getenv("FACTICLI_SERVICE_TIER") or None,
        help=(
            "OpenAI processing tier for every model call (default: FACTICLI_SERVICE_TIER or the provider's). "
            "flex is half price and slower; research checks then get a longer timeout."
        ),
    )


def add_fact_check_args(parser: argparse.ArgumentParser) -> None:
    """Flags that configure one fact-check run (one claim)."""
    add_inference_args(parser)
    parser.add_argument("--max-checks", type=positive_int, default=4, help="Maximum number of verification sub-checks.")
    parser.add_argument("--parallel", type=positive_int, default=4, help="Maximum parallel research workers.")
    parser.add_argument(
        "--search-provider",
        choices=list(SEARCH_PROVIDERS),
        default=os.getenv("FACTICLI_SEARCH_PROVIDER", "openai"),
        help="Search backend for research stage (default: FACTICLI_SEARCH_PROVIDER or openai).",
    )
    parser.add_argument(
        "--search-context-size",
        choices=["low", "medium", "high"],
        default="high",
        help="Context size for hosted OpenAI web search tool (used when --search-provider openai).",
    )
    parser.add_argument(
        "--search-results",
        type=search_results_int,
        default=5,
        dest="search_results_per_query",
        help=(
            "Results per query when the model does not ask for a number (1-20, default 5); "
            "used by the brave and exa tools."
        ),
    )
    parser.add_argument(
        "--tool-call-budget",
        type=positive_int,
        default=8,
        help=(
            "Searches a researcher is told to plan for per check (default: 8). The brave and exa "
            "tools refuse calls beyond twice this number."
        ),
    )
    parser.add_argument(
        "--search-cache-dir",
        default=None,
        help=(
            "Directory that records Brave, Exa, and reverse image search responses and replays them on identical "
            "requests, so repeated or paired runs see the same retrieval (needs --search-provider brave or exa)."
        ),
    )
    parser.add_argument(
        "--block-fact-checkers",
        action="store_true",
        default=False,
        help="Exclude known fact-checking domains from evidence (label-leakage control for benchmarks).",
    )
    parser.add_argument(
        "--blocked-domain",
        action="append",
        default=None,
        dest="blocked_domains",
        metavar="DOMAIN",
        help="Additional domain (or domain/path prefix) to exclude from evidence (repeatable).",
    )
    parser.add_argument(
        "--image-url-base",
        default=None,
        metavar="URL",
        help=(
            "Public base URL under which local image files are mirrored by file name; gives local images the URL "
            "reverse image search needs. Images given as URLs need none."
        ),
    )
    parser.add_argument(
        "--reverse-image-search",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Reverse image search tool for the researcher: Google Lens via Serper, pages dated through Exa (needs "
            "SERPER_API_KEY and EXA_API_KEY). On by default when a claim image has a public URL (an image URL, or a "
            "local file under --image-url-base); --no-reverse-image-search turns it off."
        ),
    )
    parser.add_argument(
        "--artifacts-dir",
        default=None,
        help="Directory to persist the full run artifacts JSON (plan, findings, usage, receipts) for audits.",
    )


def missing_environment(args: argparse.Namespace) -> str | None:
    """Message naming the first required setting that is missing, or None."""
    if not (os.getenv("OPENAI_API_KEY") or "").strip():
        return "OPENAI_API_KEY is not set. Export it or add it to .env."
    if not (args.model or "").strip() and not (os.getenv("OPENAI_API_MODEL") or "").strip():
        return "OPENAI_API_MODEL is not set. Export it, add it to .env, or pass --model."
    provider = getattr(args, "search_provider", None)
    if provider == "brave" and not os.getenv("BRAVE_SEARCH_API_KEY"):
        return "BRAVE_SEARCH_API_KEY is not set. Export it or switch to --search-provider openai."
    if provider == "exa" and not os.getenv("EXA_API_KEY"):
        return "EXA_API_KEY is not set. Export it or add it to .env."
    if getattr(args, "reverse_image_search", None):
        missing_keys = missing_image_search_keys()
        if missing_keys:
            return missing_keys
    if provider and provider not in SEARCH_PROVIDERS:
        return f"Unsupported search provider {provider!r}; expected one of {', '.join(SEARCH_PROVIDERS)}."
    return None


def missing_image_search_keys() -> str | None:
    """Message naming a missing reverse image search key, or None."""
    for key in ("SERPER_API_KEY", "EXA_API_KEY"):
        if not os.getenv(key):
            return (
                f"{key} is not set. Reverse image search (on by default for claim images with a public URL) needs "
                "SERPER_API_KEY and EXA_API_KEY; set them or pass --no-reverse-image-search."
            )
    return None


def resolve_reverse_image_search(args: argparse.Namespace, *, searchable_images: bool) -> str | None:
    """Turn reverse image search on when it was not set and some claim image can be searched.

    Returns a warning when it was asked for explicitly but no image has a public URL.
    """
    if args.reverse_image_search is None:
        args.reverse_image_search = searchable_images
    elif args.reverse_image_search and not searchable_images:
        return (
            "[warn] Reverse image search needs a public image URL: give the image as a URL or pass --image-url-base."
        )
    return None


def stage_routing(args: argparse.Namespace) -> tuple[dict[str, str], dict[str, str]]:
    """Parse --stage-model / --stage-effort; raises ValueError on a malformed entry."""
    stage_models = parse_stage_assignments(args.stage_model, option_name="--stage-model")
    stage_efforts = parse_stage_assignments(
        args.stage_effort, allowed_values=REASONING_EFFORTS, option_name="--stage-effort"
    )
    return stage_models, stage_efforts


def fact_check_config(args: argparse.Namespace, **extra: Any) -> FactCheckRuntimeConfig:
    """Runtime config from parsed fact-check flags; raises ValueError on a malformed stage entry."""
    stage_models, stage_efforts = stage_routing(args)
    return FactCheckRuntimeConfig(
        model=args.model,
        base_url=args.base_url,
        stage_models=stage_models,
        stage_efforts=stage_efforts,
        model_retry_attempts=args.model_retries,
        service_tier=getattr(args, "service_tier", None),
        max_checks=args.max_checks,
        max_parallel_research=args.parallel,
        search_context_size=args.search_context_size,
        search_provider=args.search_provider,
        search_results_per_query=args.search_results_per_query,
        block_fact_checkers=args.block_fact_checkers,
        blocked_domains=tuple(args.blocked_domains or ()),
        tool_call_budget=args.tool_call_budget,
        search_cache_dir=args.search_cache_dir,
        reverse_image_search=bool(args.reverse_image_search),
        **extra,
    )
