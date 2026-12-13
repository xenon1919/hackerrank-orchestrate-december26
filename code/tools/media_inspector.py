"""Multimodal Gemini VLM inspector and cache for ad images (.jpg) and videos (.mp4)."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from config import CACHE_DIR, DATASET_DIR, MEDIA_MODEL, get_genai_client
from tools.usage_tracker import UsageTracker

MEDIA_CACHE_PATH = CACHE_DIR / "media_insights.json"
_CACHE_LOCK = threading.Lock()


def _get_client() -> genai.Client:
    return get_genai_client()


def _load_cache() -> dict[str, Any]:
    if not MEDIA_CACHE_PATH.exists():
        return {}
    return json.loads(MEDIA_CACHE_PATH.read_text(encoding="utf-8"))


def _save_cache(cache: dict[str, Any]) -> None:
    MEDIA_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    MEDIA_CACHE_PATH.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )


def _mime_type_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".mp4":
        return "video/mp4"
    return "application/octet-stream"


def _split_media_paths(media_path: str) -> list[str]:
    """A carousel ad's media_path holds several newline-separated image paths."""
    return [p.strip() for p in media_path.splitlines() if p.strip()]


def _inspect_single_asset(
    client: genai.Client,
    media_path: str,
    question: str | None = None,
    usage_tracker: UsageTracker | None = None,
    case_id: str = "media_prewarm",
) -> dict[str, Any]:
    sub_paths = _split_media_paths(media_path)
    full_paths = [DATASET_DIR / p for p in sub_paths]
    missing = [str(fp) for fp in full_paths if not fp.exists()]
    if missing:
        return {"media_path": media_path, "error": f"File(s) not found: {', '.join(missing)}"}

    is_carousel = len(full_paths) > 1
    mime = _mime_type_for(full_paths[0])
    is_video = mime.startswith("video/")
    asset_parts = [
        types.Part.from_bytes(data=fp.read_bytes(), mime_type=_mime_type_for(fp)) for fp in full_paths
    ]
    carousel_note = (
        f"This ad has {len(full_paths)} carousel images, shown in this exact order. "
        if is_carousel
        else ""
    )

    if question:
        prompt = (
            f"Inspect this creative asset (`{media_path}`) carefully to answer the following specific question:\n"
            f"{carousel_note}{question}\n\n"
            "Cite exact visible text, product counts/details, spoken words, and exact MM:SS–MM:SS timestamps "
            "(for video) that you directly observe."
        )
        response = client.models.generate_content(
            model=MEDIA_MODEL,
            contents=[*asset_parts, prompt],
            config=types.GenerateContentConfig(temperature=0.1),
        )
        if usage_tracker and getattr(response, "usage_metadata", None):
            usage_tracker.record(
                phase="media_inspection_live",
                model=MEDIA_MODEL,
                case_id=case_id,
                usage_metadata=response.usage_metadata,
                note=media_path,
            )
        return {"media_path": media_path, "question": question, "answer": response.text or ""}

    if is_video:
        prompt = (
            f"Analyze this video ad (`{media_path}`) thoroughly for a marketing media-buying & creative audit.\n"
            "Return STRICT JSON with these keys:\n"
            "- media_type: 'video'\n"
            "- summary: concise 2-3 sentence overview of the video ad\n"
            "- visual_elements: list of notable products, UI screens, people, scenes, counts, and settings\n"
            "- on_screen_text: list of ALL exact text overlays, captions, headlines, prices, offers, and CTA labels\n"
            "- audio_transcript: concise summary/transcript of spoken audio or voiceover (or 'none / music only')\n"
            "- timeline_segments: list of objects {timestamp: 'MM:SS–MM:SS', scene: string, on_screen_text: string, audio: string} "
            "covering the entire video chronologically so any opening shot, product demo, app UI shot, or CTA timestamp is precisely located\n"
            "- creative_notes: notable creative details (e.g., when the product demo or CTA appears, whether opening is slow/generic, bundled offers, or potential issues)\n"
        )
    else:
        prompt = (
            f"Analyze this image ad (`{media_path}`) thoroughly for a marketing media-buying & creative audit.\n"
            f"{carousel_note}"
            "Return STRICT JSON with these keys:\n"
            "- media_type: 'image'\n"
            "- summary: concise 2-3 sentence overview of the image ad"
            + (" (or carousel, covering all images in order)" if is_carousel else "") + "\n"
            "- visual_elements: list of notable products, quantities/counts (e.g. number of cups/items), people, background, and composition\n"
            "- on_screen_text: list of ALL exact text overlays, headlines, prices, offers/discounts, disclaimers, and CTA buttons visible"
            + (" across the carousel, in image order" if is_carousel else " in the image") + "\n"
            "- creative_notes: notable creative details (offer bundling, framing, flavor/model shown, legibility, or alignment cues)\n"
        )

    response = client.models.generate_content(
        model=MEDIA_MODEL,
        contents=[*asset_parts, prompt],
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )
    if usage_tracker and getattr(response, "usage_metadata", None):
        usage_tracker.record(
            phase="media_inspection",
            model=MEDIA_MODEL,
            case_id=case_id,
            usage_metadata=response.usage_metadata,
            note=media_path,
        )

    text = response.text or "{}"
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = {"media_type": "video" if is_video else "image", "raw_description": text}
    parsed["media_path"] = media_path
    return parsed


def inspect_media(
    media_path: str,
    question: str | None = None,
    usage_tracker: UsageTracker | None = None,
    case_id: str = "agent",
) -> dict[str, Any]:
    """Return cached VLM creative analysis for media_path, or inspect live via Gemini if uncached or questioned."""
    if not media_path:
        return {"note": "Text-only ad (no attached media_path)."}

    if question:
        client = _get_client()
        return _inspect_single_asset(
            client, media_path, question=question, usage_tracker=usage_tracker, case_id=case_id
        )

    with _CACHE_LOCK:
        cache = _load_cache()
        if media_path in cache:
            return cache[media_path]

    client = _get_client()
    result = _inspect_single_asset(
        client, media_path, question=None, usage_tracker=usage_tracker, case_id=case_id
    )
    if "error" not in result:
        with _CACHE_LOCK:
            cache = _load_cache()
            cache[media_path] = result
            _save_cache(cache)
    return result


def get_all_unique_media_paths() -> list[str]:
    """List all distinct non-empty media_path values referenced in ads.sqlite."""
    with sqlite3.connect(str(DATASET_DIR / "ads.sqlite")) as conn:
        rows = conn.execute(
            "SELECT DISTINCT media_path FROM ads WHERE media_path != '' ORDER BY media_path"
        ).fetchall()
    return [r[0] for r in rows]


def prewarm_media_cache(usage_tracker: UsageTracker | None = None, force: bool = False) -> dict[str, Any]:
    """Inspect all unique ad media files with Gemini VLM and persist to cache/media_insights.json."""
    paths = get_all_unique_media_paths()
    with _CACHE_LOCK:
        cache = {} if force else _load_cache()

    missing = [p for p in paths if p not in cache]
    if not missing:
        return {"total_assets": len(paths), "newly_inspected": 0, "cached": len(cache)}

    client = _get_client()
    inspected = 0
    errors: list[dict[str, str]] = []
    for mp in missing:
        res = _inspect_single_asset(
            client, mp, question=None, usage_tracker=usage_tracker, case_id="media_prewarm"
        )
        if "error" in res:
            errors.append({"media_path": mp, "error": res["error"]})
        else:
            with _CACHE_LOCK:
                cache = _load_cache()
                cache[mp] = res
                _save_cache(cache)
            inspected += 1
    return {
        "total_assets": len(paths),
        "newly_inspected": inspected,
        "cached": len(paths) - len(errors),
        "errors": errors,
    }
