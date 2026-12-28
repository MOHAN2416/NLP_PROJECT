"""Process raw NASA OSDR studies with NVIDIA NIM to generate summaries and KG triplets.

Usage:
    python3 -m src.nlp_pipeline --limit 5
    python3 -m src.nlp_pipeline --no-resume
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from config import (
    NVIDIA_API_KEY,
    NVIDIA_BASE_URL,
    NVIDIA_MODEL,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    validate_config,
)

REQUEST_TIMEOUT = 120.0
MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 2.0
RATE_LIMIT_DELAY_SECONDS = 1.6
TEMPERATURE = 0.2

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")

SYSTEM_PROMPT = (
    "You are a NASA bioscience research analyst and knowledge graph extractor. "
    "Respond ONLY with strict, valid JSON matching the requested schema. "
    "Do not include markdown code fences, commentary, or extra keys."
)

USER_PROMPT_TEMPLATE = """Analyze the following NASA Open Science Data Repository (OSDR) study and return a single valid JSON object.

Study metadata:
- Title: {title}
- Organism(s): {organism}
- Experimental Factor(s): {factor}
- Assay Type(s): {assay_type}
- Description: {description}

Return EXACTLY this JSON structure:
{{
  "summary": "2-3 sentence summary covering the experiment goal, approach, and key focus.",
  "key_takeaways": ["bullet 1", "bullet 2", "bullet 3"],
  "triplets": [
    {{"subject": "...", "relation": "...", "object": "..."}}
  ]
}}

Rules:
- "summary" must be concise (2-3 sentences), grounded strictly in the provided metadata.
- "key_takeaways" must contain 3 short, informative bullet strings (no leading bullet symbols).
- "triplets" must contain 4 to 8 meaningful (subject, relation, object) objects connecting entities such as organisms, tissues, experimental factors/conditions, assays, and biological effects.
- Keep "relation" short, verb-based, and lowercase snake_case (e.g., "exposed_to", "studied_in", "affects", "uses_assay", "causes", "exhibits").
- Output valid JSON only. No markdown fences or surrounding text."""

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _clean_str(value: Any) -> str:
    """Normalize whitespace in a string value."""
    if not isinstance(value, str):
        return ""
    return _WHITESPACE_RE.sub(" ", value).strip()


def _normalize_relation(value: Any) -> str:
    """Normalize a triplet relation into short lowercase snake_case."""
    text = _clean_str(value).lower()
    if not text:
        return ""
    text = _NON_ALNUM_RE.sub("_", text).strip("_")
    return text


def strip_code_fences(raw_text: str) -> str:
    """Remove surrounding markdown code fences from an LLM response."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = _CODE_FENCE_RE.sub("", text).strip()
    return text


def parse_llm_response(raw_text: str) -> dict[str, Any] | None:
    """Parse and validate the JSON output returned by the LLM.

    Returns:
        Dict with validated `summary`, `key_takeaways`, and `triplets`, or None if malformed.
    """
    if not raw_text or not raw_text.strip():
        return None

    cleaned = strip_code_fences(raw_text)
    data: Any = None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return None

    if not isinstance(data, dict):
        return None

    summary = _clean_str(data.get("summary"))
    if not summary:
        return None

    raw_takeaways = data.get("key_takeaways")
    if not isinstance(raw_takeaways, list):
        return None
    key_takeaways = [_clean_str(item) for item in raw_takeaways]
    key_takeaways = [item for item in key_takeaways if item]
    if not key_takeaways:
        return None

    raw_triplets = data.get("triplets")
    if not isinstance(raw_triplets, list):
        return None

    triplets: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in raw_triplets:
        if not isinstance(item, dict):
            continue
        subject = _clean_str(item.get("subject"))
        relation = _normalize_relation(item.get("relation"))
        obj = _clean_str(item.get("object"))
        if not (subject and relation and obj):
            continue
        key = (subject.lower(), relation, obj.lower())
        if key not in seen:
            seen.add(key)
            triplets.append({"subject": subject, "relation": relation, "object": obj})

    if not triplets:
        return None

    return {
        "summary": summary,
        "key_takeaways": key_takeaways,
        "triplets": triplets,
    }


def _format_list(value: Any) -> str:
    """Format a metadata list cleanly for the prompt."""
    if isinstance(value, list):
        cleaned = [_clean_str(v) for v in value if _clean_str(v)]
        return ", ".join(cleaned) if cleaned else "Not specified"
    text = _clean_str(value)
    return text if text else "Not specified"


def build_user_prompt(study: dict[str, Any]) -> str:
    """Build the combined summarization and triplet extraction prompt for a study."""
    return USER_PROMPT_TEMPLATE.format(
        title=_clean_str(study.get("title")) or "Untitled study",
        organism=_format_list(study.get("organism")),
        factor=_format_list(study.get("factor")),
        assay_type=_format_list(study.get("assay_type")),
        description=_clean_str(study.get("description")),
    )


def _extract_retry_after(exc: Exception) -> float | None:
    """Return Retry-After header seconds if present on an API error."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def call_llm(client: OpenAI, user_prompt: str) -> str | None:
    """Call NVIDIA NIM chat completions with retries and exponential backoff."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=NVIDIA_MODEL,
                temperature=TEMPERATURE,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            choices = getattr(response, "choices", None) or []
            if not choices:
                logger.warning("Empty choices returned by model %s.", NVIDIA_MODEL)
                return None
            return choices[0].message.content or ""
        except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
            if attempt >= MAX_RETRIES:
                logger.error("API call failed after %d attempts: %s", MAX_RETRIES + 1, exc)
                return None
            retry_after = _extract_retry_after(exc)
            delay = retry_after if retry_after is not None else BACKOFF_BASE_SECONDS * (2**attempt)
            logger.warning(
                "Transient API error (%s), attempt %d/%d; retrying in %.1fs",
                type(exc).__name__,
                attempt + 1,
                MAX_RETRIES + 1,
                delay,
            )
            time.sleep(delay)
        except APIStatusError as exc:
            status = getattr(exc, "status_code", 0)
            if status in {429, 500, 502, 503, 504} and attempt < MAX_RETRIES:
                retry_after = _extract_retry_after(exc)
                delay = retry_after if retry_after is not None else BACKOFF_BASE_SECONDS * (2**attempt)
                logger.warning(
                    "HTTP %s from API, attempt %d/%d; retrying in %.1fs",
                    status,
                    attempt + 1,
                    MAX_RETRIES + 1,
                    delay,
                )
                time.sleep(delay)
                continue
            logger.error("Non-retryable API error (HTTP %s): %s", status, exc)
            return None
        except Exception as exc:  # pragma: no cover - defensive guard
            logger.error("Unexpected error calling NVIDIA NIM API: %s", exc)
            return None
    return None


def load_json_list(path: Path) -> list[dict[str, Any]]:
    """Load a JSON list from disk, raising ValueError if the format is invalid."""
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}, got {type(data).__name__}.")
    return data


def save_json_atomic(records: list[dict[str, Any]], output_path: Path) -> None:
    """Atomically write JSON records to disk to prevent partial-write corruption."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(f"{output_path.suffix}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, ensure_ascii=False)
    os.replace(tmp_path, output_path)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Summarize NASA OSDR studies and extract KG triplets using NVIDIA NIM."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of studies to process in this run (default: all pending).",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing processed_studies.json and skip completed IDs (default: True).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be a positive integer.")

    validate_config()

    if not RAW_DATA_PATH.exists():
        raise SystemExit(
            f"Raw dataset not found at {RAW_DATA_PATH}. Run `python3 -m src.fetch_nasa` first."
        )

    raw_studies = load_json_list(RAW_DATA_PATH)
    processed_studies: list[dict[str, Any]] = []
    completed_ids: set[str] = set()

    if args.resume and PROCESSED_DATA_PATH.exists():
        processed_studies = load_json_list(PROCESSED_DATA_PATH)
        completed_ids = {
            str(entry["id"]) for entry in processed_studies if isinstance(entry, dict) and entry.get("id")
        }
        logger.info("Resuming: loaded %d previously processed studies from %s.", len(completed_ids), PROCESSED_DATA_PATH)

    pending = [
        study
        for study in raw_studies
        if isinstance(study, dict) and study.get("id") and str(study["id"]) not in completed_ids
    ]

    if args.limit is not None:
        pending = pending[: args.limit]

    total_to_process = len(pending)
    if total_to_process == 0:
        logger.info("Nothing to process (already completed: %d).", len(completed_ids))
        return

    logger.info(
        "Starting NLP pipeline | Model: %s | Pending this run: %d | Already done: %d",
        NVIDIA_MODEL,
        total_to_process,
        len(completed_ids),
    )

    client = OpenAI(
        base_url=NVIDIA_BASE_URL,
        api_key=NVIDIA_API_KEY,
        timeout=REQUEST_TIMEOUT,
        max_retries=0,
    )

    succeeded = 0
    failed = 0

    for idx, study in enumerate(pending, start=1):
        study_id = str(study["id"])
        prompt = build_user_prompt(study)
        raw_output = call_llm(client, prompt)

        if raw_output is None:
            logger.warning("[%d/%d] Skipped %s (API call failed).", idx, total_to_process, study_id)
            failed += 1
        else:
            parsed = parse_llm_response(raw_output)
            if parsed is None:
                logger.warning("[%d/%d] Skipped %s (malformed JSON response).", idx, total_to_process, study_id)
                failed += 1
            else:
                merged = {**study, **parsed}
                processed_studies.append(merged)
                completed_ids.add(study_id)
                save_json_atomic(processed_studies, PROCESSED_DATA_PATH)
                succeeded += 1
                logger.info(
                    "[%d/%d] Processed %s (%d triplets)",
                    idx,
                    total_to_process,
                    study_id,
                    len(parsed["triplets"]),
                )

        if idx < total_to_process:
            time.sleep(RATE_LIMIT_DELAY_SECONDS)

    logger.info(
        "Done. Succeeded: %d | Skipped/Failed: %d | Total saved: %d | Output: %s",
        succeeded,
        failed,
        len(processed_studies),
        PROCESSED_DATA_PATH,
    )


if __name__ == "__main__":
    main()
