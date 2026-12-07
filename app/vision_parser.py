from __future__ import annotations

import asyncio
import base64
import json
import re
import time
import uuid
from typing import Any, Optional

import httpx
from google import genai
from google.genai import types
from PIL import Image

from .image_ops import crop_block_highres, prepare_for_fast_vision
from .schemas import (
    ParseResponse,
    RawExtractionResponse,
    RawLotteryBlock,
    ValidatedLotteryBlock,
)
from .validator import apply_stock_matching, build_summary, cross_check_image_blocks, validate_block

FULL_IMAGE_PROMPT = """You are a precision optical parser for physical lottery ticket blocks (such as Nagaland State Lotteries DEAR tickets).

In the photo, tickets are arranged in stapled blocks/bundles. Each block has:
1. A FRONT ticket (fully visible) — this is the FIRST (FROM) ticket of the block.
   - Its serial number (e.g., "69G 24330") is printed TWICE on the front ticket: once at TOP-RIGHT and once at BOTTOM-LEFT.
   - Read BOTH `front_top_right_raw` and `front_bottom_left_raw` carefully.
2. A BACK (LAST) ticket peeking out right behind/above the front ticket in the SAME block — this is the LAST (TO) ticket of the block.
   - Read its serial number into `back_last_raw` (e.g., "69G 24345").
   - Notice the front and back tickets in the same block almost always share the same 3-character prefix (e.g., "69G") and `back_last_raw >= front`.
   - IMPORTANT: If NO peeking back ticket is visible behind the front ticket, or its digits are hidden/unreadable, set `back_last_raw` to `null` (and `back_phonetic_words` to `null`) and set `model_confidence` to `"low"`. NEVER copy the front ticket number into `back_last_raw` when no separate peeking ticket is visible.

CRITICAL ACCURACY RULE — PHONETIC MICRO-WORDS:
Printed directly next to or underneath every digit on these tickets is a 3-letter phonetic word:
ZRO=0, ONE=1, TWO=2, THR=3, FOR=4, FVE=5, SIX=6, SVN=7, EGT=8, NIN=9.
ALWAYS read these phonetic micro-words alongside the digits so you NEVER confuse 3 vs 8, 5 vs 6, 1 vs 7, or 2 vs 4!
Put the phonetic words you read in `front_phonetic_words` and `back_phonetic_words`.

For EVERY block in the image (ordered cleanly top-to-bottom, left column then right column):
- Extract `lottery_name`, `draw_time` (e.g., "1.00 P.M.", "6.00 P.M.", "8.00 P.M."), `draw_date`, `draw_number`, `mrp`.
- Extract `front_top_right_raw`, `front_bottom_left_raw`, `front_phonetic_words`.
- Extract `back_last_raw`, `back_phonetic_words`.
- Provide `bbox`: [ymin, xmin, ymax, xmax] normalized 0..1000 enclosing the ENTIRE block (both the peeking back ticket strip and the front ticket).
- Set `model_confidence` to "high", "medium", or "low" honestly based on glare, blur, or staple occlusion.

Return ONLY valid JSON matching the schema."""

SINGLE_CROP_PROMPT = """You are verifying ONE zoomed-in physical lottery ticket block.
Look very closely at:
1. The FRONT ticket serial number at TOP-RIGHT (`front_top_right_raw`) and BOTTOM-LEFT (`front_bottom_left_raw`).
2. The BACK (LAST) ticket peeking behind/above the front ticket (`back_last_raw`).
   - If NO separate peeking back ticket is visible or its digits are obscured, set `back_last_raw` to `null` and `model_confidence` to `"low"` — do NOT copy the front number.
3. The tiny 3-letter phonetic micro-words next to every digit:
   ZRO=0, ONE=1, TWO=2, THR=3, FOR=4, FVE=5, SIX=6, SVN=7, EGT=8, NIN=9.

Read every digit and phonetic micro-word with extreme care. Return JSON with a single block in `blocks` (block_index=1)."""


def _extract_json_dict(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


_MODEL_CACHE: dict[str, tuple[float, list[str]]] = {}
_EXCLUDED_MODEL_TOKENS = (
    "tts",
    "audio",
    "image",
    "embedding",
    "robotics",
    "computer-use",
    "veo",
    "imagen",
    "aqa",
    "bisect",
    "learnlm",
)


def _rank_gemini_model(name: str) -> tuple[int, float, int]:
    """Higher score = better fit for fast Vision JSON extraction."""
    low = name.lower()
    if any(tok in low for tok in _EXCLUDED_MODEL_TOKENS):
        tier = -1
    elif "flash" in low and "lite" not in low:
        tier = 3
    elif "flash" in low:
        tier = 2
    elif "pro" in low:
        tier = 1
    else:
        tier = 0

    m = re.search(r"gemini-(\d+(?:\.\d+)?)", low)
    ver = float(m.group(1)) if m else 0.0
    non_preview = 1 if "preview" not in low and "exp" not in low else 0
    return (tier, ver, non_preview)


def _make_gemini_client(api_key: str, timeout_ms: int = 15000) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


async def discover_gemini_vision_models(api_key: str, include_all: bool = False) -> list[str]:
    """List live generateContent-capable Gemini models available to this API key."""
    cache_key = f"{api_key[-12:] if api_key else 'default'}:{'all' if include_all else 'vis'}"
    now = time.time()
    cached = _MODEL_CACHE.get(cache_key)
    if cached and (now - cached[0]) < 300:
        return cached[1]

    client = _make_gemini_client(api_key, timeout_ms=10000)
    found: list[str] = []
    pager = await asyncio.wait_for(client.aio.models.list(), timeout=10.0)
    excluded = ("embedding", "aqa", "imagen", "veo", "tts") if include_all else _EXCLUDED_MODEL_TOKENS
    async for m in pager:
        raw_name = getattr(m, "name", "") or ""
        short = raw_name.removeprefix("models/")
        low = short.lower()
        if "gemini" not in low:
            continue
        if any(tok in low for tok in excluded):
            continue
        actions = getattr(m, "supported_actions", None) or []
        if actions and "generateContent" not in actions:
            continue
        found.append(short)

    found.sort(key=_rank_gemini_model, reverse=True)
    if found:
        _MODEL_CACHE[cache_key] = (now, found)
    return found


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(tok in msg for tok in ("503", "429", "500", "502", "504", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "OVERLOADED", "TIMEOUT"))


def _is_model_not_found(exc: Exception) -> bool:
    msg = str(exc).upper()
    return "404" in msg or "NOT_FOUND" in msg or "NO LONGER AVAILABLE" in msg


async def _call_gemini_once(
    client: genai.Client,
    image_part: types.Part,
    prompt: str,
    model: str,
    fast_mode: bool,
) -> RawExtractionResponse:
    config_kwargs: dict[str, Any] = {
        "temperature": 0.0,
        "response_mime_type": "application/json",
        "response_schema": RawExtractionResponse,
    }
    if fast_mode:
        if "2.5" in model:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        elif hasattr(types, "ThinkingLevel"):
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL
            )

    try:
        response = await client.aio.models.generate_content(
            model=model,
            contents=[image_part, prompt],
            config=types.GenerateContentConfig(**config_kwargs),
        )
    except Exception as exc:
        msg = str(exc).upper()
        if "thinking_config" in config_kwargs and ("400" in msg or "INVALID_ARGUMENT" in msg or "THINKING" in msg):
            config_kwargs.pop("thinking_config", None)
            response = await client.aio.models.generate_content(
                model=model,
                contents=[image_part, prompt],
                config=types.GenerateContentConfig(**config_kwargs),
            )
        else:
            raise

    if getattr(response, "parsed", None) is not None and isinstance(
        response.parsed, RawExtractionResponse
    ):
        return response.parsed

    data = _extract_json_dict(response.text or '{"blocks": []}')
    return RawExtractionResponse.model_validate(data)


async def _call_gemini(
    image_bytes: bytes,
    prompt: str,
    api_key: str,
    model: str,
    fast_mode: bool = True,
    request_timeout_sec: int = 120,
) -> tuple[RawExtractionResponse, str]:
    attempt_sec = max(30, min(int(request_timeout_sec), 120))
    client = _make_gemini_client(api_key, timeout_ms=attempt_sec * 1000)
    image_part = types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")

    async def _try_model(cand: str) -> RawExtractionResponse:
        return await asyncio.wait_for(
            _call_gemini_once(
                client=client,
                image_part=image_part,
                prompt=prompt,
                model=cand,
                fast_mode=fast_mode,
            ),
            timeout=float(attempt_sec + 2),
        )

    tried: list[str] = []
    last_exc: Optional[Exception] = None

    # 1. Try user's selected model immediately (no 60s SDK backoff stall)
    try:
        tried.append(model)
        return await _try_model(model), model
    except Exception as exc:
        last_exc = exc
        if not (_is_transient_error(exc) or _is_model_not_found(exc) or isinstance(exc, asyncio.TimeoutError)):
            raise

    # 2. Discover live available models (excluding image-gen/tts/audio) and try up to 8 diverse models
    try:
        live_models = await discover_gemini_vision_models(api_key, include_all=False)
    except Exception:
        live_models = []

    fallback_cands = [m for m in live_models if m not in tried][:8]
    for cand in fallback_cands:
        tried.append(cand)
        try:
            return await _try_model(cand), cand
        except Exception as exc:
            last_exc = exc
            if _is_transient_error(exc) or _is_model_not_found(exc) or isinstance(exc, asyncio.TimeoutError):
                continue
            raise

    # 3. One quick retry on primary model only if it wasn't a hard quota exhaustion (limit: 0)
    last_msg = str(last_exc or "").upper()
    if last_exc and _is_transient_error(last_exc) and "429" not in last_msg and "QUOTA" not in last_msg:
        await asyncio.sleep(0.5)
        try:
            return await _try_model(model), model
        except Exception as exc:
            last_exc = exc

    if "429" in last_msg or "RESOURCE_EXHAUSTED" in last_msg or "QUOTA" in last_msg:
        raise RuntimeError(
            f"Gemini quota exhausted across {', '.join(tried)}. Try picking a different Gemini model (e.g. flash-lite/pro), wait for quota reset, or switch Engine to OpenRouter / OpenAI / Groq."
        )

    raise RuntimeError(
        f"Gemini models unavailable/busy across {', '.join(tried)}: {last_exc}"
    )


async def _call_openai_compatible(
    image_bytes: bytes,
    prompt: str,
    api_key: str,
    model: str,
    base_url: str = "https://api.openai.com/v1",
    request_timeout_sec: int = 120,
) -> RawExtractionResponse:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    schema_hint = (
        "\nReturn ONLY a valid JSON object matching this exact structure (no markdown or extra prose): "
        '{"blocks": [{"block_index": 1, "lottery_name": "DEAR", "draw_time": "1.00 P.M.", '
        '"draw_date": "01-12-2026", "draw_number": "57TH", "mrp": 7, '
        '"front_top_right_raw": "69G 24330", "front_bottom_left_raw": "69G 24330", '
        '"front_phonetic_words": "SIX NIN TWO FOR THR THR ZRO", '
        '"back_last_raw": "69G 24345", "back_phonetic_words": "SIX NIN TWO FOR THR FOR FVE", '
        '"bbox": [140, 60, 340, 520], "model_confidence": "high", "notes": null}], "image_notes": null}'
    )
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt + schema_hint},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
                    },
                ],
            }
        ],
    }
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if "openrouter.ai" in url:
        headers["X-Title"] = "DEARScan Lottery Parser"

    async with httpx.AsyncClient(timeout=float(max(30, request_timeout_sec))) as client:
        resp = await client.post(url, json=payload, headers=headers)
        if resp.status_code == 400 and "response_format" in payload:
            # Some OpenRouter/open-weight vision models reject response_format json_object
            payload.pop("response_format", None)
            resp = await client.post(url, json=payload, headers=headers)
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code} from {url}: {resp.text[:400]}")
        body = resp.json()

    content = body["choices"][0]["message"]["content"]
    data = _extract_json_dict(content)
    return RawExtractionResponse.model_validate(data)


async def _run_vision(
    image_bytes: bytes,
    prompt: str,
    provider: str,
    api_key: str,
    model: str,
    base_url: str,
    fast_mode: bool,
    request_timeout_sec: int = 120,
) -> tuple[RawExtractionResponse, str]:
    if provider == "gemini":
        return await _call_gemini(
            image_bytes=image_bytes,
            prompt=prompt,
            api_key=api_key,
            model=model,
            fast_mode=fast_mode,
            request_timeout_sec=request_timeout_sec,
        )
    res = await _call_openai_compatible(
        image_bytes=image_bytes,
        prompt=prompt,
        api_key=api_key,
        model=model,
        base_url=base_url,
        request_timeout_sec=request_timeout_sec,
    )
    return res, model


async def parse_lottery_image(
    original_img: Image.Image,
    provider: str,
    api_key: str,
    model: str,
    base_url: str = "https://api.openai.com/v1",
    enhance_contrast: bool = True,
    auto_crop_verify: bool = True,
    verify_all_crops: bool = False,
    fast_mode: bool = True,
    active_draw_date: str = "",
    request_timeout_sec: int = 120,
) -> ParseResponse:
    """
    Two-stage ultra-accurate, low-latency lottery block extraction pipeline:
    1. Preprocess & resize image for fast (~1.5-2.5s) full-image extraction.
    2. Deterministic rule validation on every block.
    3. Parallel high-res crop re-verification ONLY on flagged blocks (or all if verify_all_crops).
    """
    t0 = time.perf_counter()
    if provider == "local":
        try:
            from .local_ocr import extract_blocks_local_ocr
        except ImportError as exc:
            raise RuntimeError(
                "Local Offline OCR (rapidocr-onnxruntime / opencv) is not installed in this cloud environment. "
                "Select Gemini, Groq, OpenRouter, or OpenAI, or run DEARScan locally with `pip install -r requirements-local.txt`."
            ) from exc

        proc_w, proc_h = original_img.size
        raw_resp, used_model = await asyncio.to_thread(
            extract_blocks_local_ocr,
            original_img,
            active_draw_date,
            enhance_contrast,
        )
        effective_auto_crop = False
    else:
        fast_bytes, proc_w, proc_h = prepare_for_fast_vision(
            original_img,
            max_edge=1920,
            enhance_contrast=enhance_contrast,
        )

        raw_resp, used_model = await _run_vision(
            image_bytes=fast_bytes,
            prompt=FULL_IMAGE_PROMPT,
            provider=provider,
            api_key=api_key,
            model=model,
            base_url=base_url,
            fast_mode=fast_mode,
            request_timeout_sec=request_timeout_sec,
        )
        effective_auto_crop = auto_crop_verify

    validated: list[ValidatedLotteryBlock] = [
        validate_block(rb, crop_verified=False) for rb in raw_resp.blocks
    ]
    warnings = cross_check_image_blocks(validated)
    if provider != "local" and used_model != model:
        warnings.append(f"Primary model '{model}' was busy; parsed using '{used_model}'")

    # Identify blocks needing Stage-2 high-res crop verification
    crop_indices: list[int] = []
    if effective_auto_crop:
        for idx, vb in enumerate(validated):
            if vb.bbox and (verify_all_crops or vb.status in ("needs_review", "error")):
                crop_indices.append(idx)

    pass_count = 1
    crop_verifications = 0

    if crop_indices:
        pass_count = 2

        async def _verify_one(idx: int) -> tuple[int, Optional[ValidatedLotteryBlock]]:
            vb = validated[idx]
            if not vb.bbox:
                return idx, None
            crop_bytes = crop_block_highres(original_img, vb.bbox)
            if not crop_bytes:
                return idx, None
            try:
                crop_resp, _ = await _run_vision(
                    image_bytes=crop_bytes,
                    prompt=SINGLE_CROP_PROMPT,
                    provider=provider,
                    api_key=api_key,
                    model=used_model,
                    base_url=base_url,
                    fast_mode=False,  # Use full clarity on targeted crop
                    request_timeout_sec=min(60, request_timeout_sec),
                )
                if not crop_resp.blocks:
                    return idx, None
                rb_crop: RawLotteryBlock = crop_resp.blocks[0]
                rb_crop.block_index = vb.block_index
                rb_crop.bbox = vb.bbox
                # Inherit metadata if omitted in crop
                if not rb_crop.draw_time:
                    rb_crop.draw_time = vb.draw_time
                if not rb_crop.draw_date:
                    rb_crop.draw_date = vb.draw_date
                if not rb_crop.draw_number:
                    rb_crop.draw_number = vb.draw_number
                if not rb_crop.mrp:
                    rb_crop.mrp = vb.mrp
                if not rb_crop.lottery_name:
                    rb_crop.lottery_name = vb.lottery_name
                return idx, validate_block(rb_crop, crop_verified=True)
            except Exception as exc:
                vb.issues.append(f"Crop re-verify failed: {exc}")
                return idx, None

        results = await asyncio.gather(*(_verify_one(i) for i in crop_indices))
        for idx, new_vb in results:
            if new_vb is not None:
                crop_verifications += 1
                old_vb = validated[idx]
                # Keep crop result if it improved status/confidence or was explicitly requested
                if new_vb.confidence_score >= old_vb.confidence_score or verify_all_crops:
                    validated[idx] = new_vb
                else:
                    old_vb.crop_verified = True

        # Re-run image-level cross-check after crop updates
        warnings = cross_check_image_blocks(validated)

    apply_stock_matching(validated, active_draw_date=active_draw_date)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    summary = build_summary(validated)

    return ParseResponse(
        request_id=uuid.uuid4().hex[:10],
        provider=provider,
        model=used_model,
        elapsed_ms=elapsed_ms,
        pass_count=pass_count,
        crop_verifications=crop_verifications,
        image_width=proc_w,
        image_height=proc_h,
        blocks=validated,
        summary=summary,
        warnings=warnings,
    )
