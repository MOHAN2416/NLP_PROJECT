"""Fetch and normalize NASA OSDR study metadata into a local JSON dataset.

Usage:
    python3 -m src.fetch_nasa --limit 50 --start-id 1
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from config import NASA_OSDR_API_BASE, RAW_DATA_PATH

OSDR_SEARCH_URL = "https://osdr.nasa.gov/osdr/data/search"
OSDR_STUDY_URL_TEMPLATE = "https://osdr.nasa.gov/bio/repo/data/studies/{study_id}"

REQUEST_TIMEOUT = 15
MAX_RETRIES = 3
BACKOFF_SECONDS = 0.5
RATE_LIMIT_SECONDS = 0.2
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
SEARCH_PAGE_SIZE = 100

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")
_WHITESPACE_RE = re.compile(r"\s+")
_OSD_NUM_RE = re.compile(r"(\d+)$")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def clean_text(value: Any) -> str:
    """Strip HTML tags, decode entities, and collapse whitespace."""
    if value is None:
        return ""
    text = str(value)
    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def to_clean_list(value: Any) -> list[str]:
    """Convert a string, list, or dict-list field into a deduplicated list of strings."""
    if value is None:
        return []

    raw_items: list[str] = []
    if isinstance(value, str):
        # OSDR Search API joins multi-valued string fields with multiple spaces (often 5 spaces).
        cleaned_raw = html.unescape(_HTML_TAG_RE.sub(" ", value)).strip()
        if cleaned_raw:
            raw_items = [part.strip() for part in _MULTI_SPACE_RE.split(cleaned_raw)]
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            if isinstance(item, dict):
                candidate = (
                    item.get("annotationValue")
                    or item.get("value")
                    or item.get("name")
                    or item.get("Name")
                    or ""
                )
                raw_items.append(clean_text(candidate))
            else:
                raw_items.extend(to_clean_list(item))
    elif isinstance(value, dict):
        candidate = (
            value.get("annotationValue")
            or value.get("value")
            or value.get("name")
            or value.get("Name")
            or ""
        )
        raw_items.append(clean_text(candidate))
    else:
        raw_items.append(clean_text(value))

    seen: set[str] = set()
    result: list[str] = []
    for item in raw_items:
        item = _WHITESPACE_RE.sub(" ", item).strip()
        if not item:
            continue
        key = item.lower()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def normalize_date(value: Any) -> str:
    """Normalize Unix timestamps or date strings to ISO YYYY-MM-DD when possible."""
    if value is None or value == "":
        return ""

    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc).strftime("%Y-%m-%d")
        except (OSError, OverflowError, ValueError):
            return ""

    text = clean_text(value)
    if not text:
        return ""

    # Handle stringified Unix timestamps.
    try:
        ts = float(text)
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%B-%Y", "%Y/%m/%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue

    return text


def normalize_study_id(raw_id: Any) -> str:
    """Normalize an OSDR identifier into 'OSD-<num>' format when possible."""
    text = clean_text(raw_id)
    if not text:
        return ""
    if text.upper().startswith("OSD-"):
        return f"OSD-{text[4:].strip()}"
    if text.isdigit():
        return f"OSD-{text}"
    return text


def extract_numeric_id(study_id: str) -> int | None:
    """Extract numeric ID from an accession like 'OSD-48'."""
    match = _OSD_NUM_RE.search(study_id)
    return int(match.group(1)) if match else None


def fetch_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """GET JSON with timeout and retry backoff on 429/5xx or transient network errors."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if response.status_code == 404:
                return None
            if response.status_code in RETRYABLE_STATUS_CODES:
                if attempt < MAX_RETRIES:
                    delay = BACKOFF_SECONDS * (2**attempt)
                    logger.warning(
                        "HTTP %s for %s (attempt %d/%d); retrying in %.1fs",
                        response.status_code,
                        url,
                        attempt + 1,
                        MAX_RETRIES + 1,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                logger.error("HTTP %s for %s after %d attempts", response.status_code, url, MAX_RETRIES + 1)
                return None

            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            if attempt < MAX_RETRIES:
                delay = BACKOFF_SECONDS * (2**attempt)
                logger.warning(
                    "Request error for %s: %s (attempt %d/%d); retrying in %.1fs",
                    url,
                    exc,
                    attempt + 1,
                    MAX_RETRIES + 1,
                    delay,
                )
                time.sleep(delay)
                continue
            logger.error("Failed to fetch %s after %d attempts: %s", url, MAX_RETRIES + 1, exc)
            return None
    return None


def parse_meta_payload(payload: dict[str, Any], fallback_id: str = "") -> dict[str, Any] | None:
    """Extract normalized study fields from {NASA_OSDR_API_BASE}/meta/{id} payload."""
    study_map = payload.get("study")
    if not isinstance(study_map, dict) or not study_map:
        return None

    accession_key, entry = next(iter(study_map.items()))
    study_id = normalize_study_id(accession_key or fallback_id)
    if not study_id or not isinstance(entry, dict):
        return None

    studies = entry.get("studies")
    study_obj = studies[0] if isinstance(studies, list) and studies and isinstance(studies[0], dict) else {}

    title = clean_text(study_obj.get("title") or entry.get("title"))
    description = clean_text(study_obj.get("description") or entry.get("description"))

    # Factors
    raw_factors: list[str] = []
    for factor in study_obj.get("factors", []) or []:
        if isinstance(factor, dict):
            val = factor.get("factorName") or (
                factor.get("factorType", {}).get("annotationValue")
                if isinstance(factor.get("factorType"), dict)
                else ""
            )
            if val:
                raw_factors.append(str(val))
    factors = to_clean_list(raw_factors)

    # Assay types
    raw_assays: list[str] = []
    for assay in study_obj.get("assays", []) or []:
        if isinstance(assay, dict):
            mtype = assay.get("measurementType")
            ttype = assay.get("technologyType")
            val = (
                (mtype.get("annotationValue") if isinstance(mtype, dict) else mtype)
                or (ttype.get("annotationValue") if isinstance(ttype, dict) else ttype)
                or ""
            )
            if val:
                raw_assays.append(str(val))
    assay_types = to_clean_list(raw_assays)

    # Organisms from study comments or materials
    raw_organisms: list[str] = []
    for source_list in (study_obj.get("comments", []), entry.get("comments", [])):
        for comment in source_list or []:
            if isinstance(comment, dict) and str(comment.get("name", "")).lower() == "organism":
                val = comment.get("value")
                if val:
                    raw_organisms.append(str(val))
    if not raw_organisms:
        samples = (study_obj.get("materials") or {}).get("samples") or []
        for sample in samples[:50]:
            if isinstance(sample, dict):
                for char in sample.get("characteristics", []) or []:
                    cat = char.get("category", {}) if isinstance(char, dict) else {}
                    cat_name = str(cat.get("characteristicType", {}).get("annotationValue", "")).lower()
                    if cat_name == "organism":
                        val = char.get("value", {}).get("annotationValue", "")
                        if val:
                            raw_organisms.append(str(val))
    organisms = to_clean_list(raw_organisms)

    # Mission from comments
    mission = ""
    for comment in study_obj.get("comments", []) or []:
        if isinstance(comment, dict):
            name = str(comment.get("name", "")).lower()
            if name in {"mission name", "mission", "flight program"} and comment.get("value"):
                mission = clean_text(comment.get("value"))
                if mission:
                    break

    release_date = normalize_date(study_obj.get("publicReleaseDate"))

    return {
        "id": study_id,
        "title": title,
        "description": description,
        "organism": organisms,
        "factor": factors,
        "assay_type": assay_types,
        "mission": mission,
        "release_date": release_date,
        "url": OSDR_STUDY_URL_TEMPLATE.format(study_id=study_id),
    }


def extract_mission(source: dict[str, Any]) -> str:
    """Extract mission name from Search API source dict."""
    raw_mission = source.get("Mission")
    if isinstance(raw_mission, dict):
        name = clean_text(raw_mission.get("Name"))
        if name:
            return name
    elif isinstance(raw_mission, str):
        name = clean_text(raw_mission)
        if name:
            return name

    for fallback_key in ("Flight Program", "Space Program"):
        val = clean_text(source.get(fallback_key))
        if val:
            return val
    return ""


def normalize_search_hit(source: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize a single Search API `_source` dict into the target study schema."""
    study_id = normalize_study_id(source.get("Accession") or source.get("Study Identifier"))
    if not study_id:
        return None

    title = clean_text(source.get("Study Title"))
    description = clean_text(source.get("Study Description"))

    organisms = to_clean_list(source.get("organism") or source.get("Organism"))
    factors = to_clean_list(source.get("Study Factor Name") or source.get("Study Factor Type"))
    assay_types = to_clean_list(
        source.get("Study Assay Measurement Type") or source.get("Study Assay Technology Type")
    )
    mission = extract_mission(source)
    release_date = normalize_date(source.get("Study Public Release Date"))

    return {
        "id": study_id,
        "title": title,
        "description": description,
        "organism": organisms,
        "factor": factors,
        "assay_type": assay_types,
        "mission": mission,
        "release_date": release_date,
        "url": OSDR_STUDY_URL_TEMPLATE.format(study_id=study_id),
    }


def enrich_from_meta(session: requests.Session, study: dict[str, Any]) -> dict[str, Any]:
    """Fill missing fields on a search-derived study record using the OSDR Meta API."""
    num_id = extract_numeric_id(study["id"])
    if num_id is None:
        return study

    meta_url = f"{NASA_OSDR_API_BASE.rstrip('/')}/meta/{num_id}"
    payload = fetch_json(session, meta_url)
    time.sleep(RATE_LIMIT_SECONDS)
    if not payload:
        return study

    meta = parse_meta_payload(payload, fallback_id=study["id"])
    if not meta:
        return study

    enriched = dict(study)
    for field in ("title", "description", "organism", "factor", "assay_type", "mission", "release_date"):
        if not enriched.get(field) and meta.get(field):
            enriched[field] = meta[field]
    return enriched


def needs_enrichment(study: dict[str, Any]) -> bool:
    """Return True if key descriptive fields are missing and worth looking up in Meta API."""
    return not study["description"] or not study["title"]


def fetch_via_search(
    session: requests.Session,
    limit: int,
    start_id: int,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Fetch studies from the OSDR Search API.

    Returns:
        Tuple of (studies, skipped_count, api_reachable).
    """
    studies: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    skipped = 0
    offset = max(0, start_id - 1)
    api_reachable = False

    while len(studies) < limit:
        remaining = limit - len(studies)
        page_size = min(SEARCH_PAGE_SIZE, max(remaining, 25))
        params = {"size": page_size, "from": offset, "type": "cgene"}

        logger.info("Querying OSDR Search API (from=%d, size=%d)...", offset, page_size)
        payload = fetch_json(session, OSDR_SEARCH_URL, params=params)
        time.sleep(RATE_LIMIT_SECONDS)

        if payload is None:
            logger.warning("OSDR Search API request failed at offset %d.", offset)
            break

        api_reachable = True
        hits_container = payload.get("hits", {})
        hits = hits_container.get("hits", []) if isinstance(hits_container, dict) else []
        if not hits:
            logger.info("No more hits returned by OSDR Search API at offset %d.", offset)
            break

        for hit in hits:
            if len(studies) >= limit:
                break

            source = hit.get("_source", {}) if isinstance(hit, dict) else {}
            record = normalize_search_hit(source)
            if not record:
                skipped += 1
                continue
            if record["id"] in seen_ids:
                continue
            seen_ids.add(record["id"])

            if needs_enrichment(record):
                logger.info("Enriching %s via OSDR Meta API...", record["id"])
                record = enrich_from_meta(session, record)

            if not record["description"]:
                logger.info("Skipping %s (empty description).", record["id"])
                skipped += 1
                continue

            studies.append(record)
            logger.info("Fetched [%d/%d] %s — %s", len(studies), limit, record["id"], record["title"][:70])

        offset += len(hits)
        total = hits_container.get("total")
        if isinstance(total, dict):
            total = total.get("value")
        if isinstance(total, int) and offset >= total:
            break

    return studies, skipped, api_reachable


def fetch_via_meta_fallback(
    session: requests.Session,
    limit: int,
    start_id: int,
    existing_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Sequentially fetch studies from {NASA_OSDR_API_BASE}/meta/{id} as a fallback."""
    studies: list[dict[str, Any]] = []
    seen_ids = set(existing_ids or ())
    skipped = 0
    current_id = max(1, start_id)
    consecutive_misses = 0
    max_consecutive_misses = 25

    logger.info("Falling back to sequential OSDR Meta API starting at OSD-%d...", current_id)
    while len(studies) < limit and consecutive_misses < max_consecutive_misses:
        osd_id = f"OSD-{current_id}"
        current_id += 1
        if osd_id in seen_ids:
            continue

        meta_url = f"{NASA_OSDR_API_BASE.rstrip('/')}/meta/{osd_id.split('-')[1]}"
        payload = fetch_json(session, meta_url)
        time.sleep(RATE_LIMIT_SECONDS)

        if not payload:
            consecutive_misses += 1
            continue

        record = parse_meta_payload(payload, fallback_id=osd_id)
        if not record or not record["description"]:
            skipped += 1
            consecutive_misses = 0
            continue

        consecutive_misses = 0
        seen_ids.add(record["id"])
        studies.append(record)
        logger.info("Fetched [%d/%d] %s — %s", len(studies), limit, record["id"], record["title"][:70])

    return studies, skipped


def save_studies(studies: list[dict[str, Any]], output_path: Path) -> None:
    """Save normalized study records as UTF-8 pretty-printed JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(studies, fh, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Fetch and normalize NASA OSDR study metadata into JSON."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of valid studies to fetch (default: 50).",
    )
    parser.add_argument(
        "--start-id",
        type=int,
        default=1,
        help="Starting offset (1-based) for search pagination or numeric OSD ID for meta fallback (default: 1).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    if args.limit <= 0:
        raise SystemExit("--limit must be a positive integer.")
    if args.start_id <= 0:
        raise SystemExit("--start-id must be a positive integer.")

    session = requests.Session()
    session.headers.update(
        {"User-Agent": "NASA-Bioscience-Publications-Dashboard/1.0 (academic project)"}
    )

    try:
        studies, skipped, api_reachable = fetch_via_search(
            session=session,
            limit=args.limit,
            start_id=args.start_id,
        )

        if not api_reachable and len(studies) < args.limit:
            fallback_studies, fallback_skipped = fetch_via_meta_fallback(
                session=session,
                limit=args.limit - len(studies),
                start_id=args.start_id,
                existing_ids={s["id"] for s in studies},
            )
            studies.extend(fallback_studies)
            skipped += fallback_skipped
    finally:
        session.close()

    save_studies(studies, RAW_DATA_PATH)
    logger.info(
        "Done. Fetched: %d | Skipped: %d | Saved to: %s",
        len(studies),
        skipped,
        RAW_DATA_PATH,
    )


if __name__ == "__main__":
    main()
