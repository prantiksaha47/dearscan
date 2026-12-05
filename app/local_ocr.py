"""100% Offline local OCR extraction for DEAR lottery ticket blocks.

Uses RapidOCR (ONNXRuntime CPU PP-OCRv4) + rotated 2D card-local (u, v)
geometry + batched native-resolution crop re-recognition + purchase-stock
constrained confusable-digit repair with zero external API calls.
"""
from __future__ import annotations

import logging
import math
import re
import threading
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .schemas import RawExtractionResponse, RawLotteryBlock
from .storage import list_purchase_stock
from .validator import normalize_draw_date, normalize_draw_time

logger = logging.getLogger(__name__)

_OCR_LOCK = threading.Lock()
_OCR_ENGINE: Any = None

LOCAL_MODEL_ID = "rapidocr-onnx-v4"

# Noise words frequently concatenated onto serial or header lines by OCR
_HEADER_NOISE_RE = re.compile(
    r"(?:NAGALAND|WAGALAND|HAGALAND|MAGALAND|SIKKIM|STATELOTTERIES|STATELOTTISE|"
    r"LOTTERIES|STATE|DEAR|MORNING|EVENING|NIGHT|PRESTIGE|DESTINY|SHINE|SPARK|"
    r"DREAM|VISION|CRORE|TICKET|SCHEME|MRP|FIRST|PRIZE|WEEKLY|ONWARDS)",
    re.IGNORECASE,
)
_DATE_TOKEN_RE = re.compile(r"(?<!\d)(\d{1,2}[-/.]\d{1,2}[-/.]20\d{2})(?!\d)")
_TIME_TOKEN_RE = re.compile(
    r"(1[.:]?00\s*P\.?M|6[.:]?00\s*P\.?M|8[.:]?00\s*P\.?M)",
    re.IGNORECASE,
)
_PREFIX_ONLY_RE = re.compile(r"^[O0-9]{2}[A-Z]$")

_CONFUSABLE_CHAR_GROUPS = (
    {"3", "8", "5", "0"},
    {"1", "7", "3", "4"},
    {"4", "8"},
    {"5", "6", "8"},
    {"0", "8", "6", "9", "3"},
    {"2", "7"},
    {"G", "I", "C", "O", "Q", "6"},
    {"A", "R", "H"},
    {"B", "E", "8"},
)

# Visual digit-confusion map ordered from most likely to least likely
_CONFUSABLE_DIGITS: dict[str, tuple[str, ...]] = {
    "0": ("8", "6", "9"),
    "1": ("7", "4"),
    "2": ("7", "3"),
    "3": ("8", "5", "2"),
    "4": ("1", "9"),
    "5": ("6", "8", "3"),
    "6": ("5", "8", "0", "9"),
    "7": ("1", "2"),
    "8": ("3", "5", "6", "0", "9"),
    "9": ("8", "0", "4", "6"),
}


@dataclass
class _OcrBox:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    score: float
    img_w: int
    img_h: int
    poly: list[tuple[float, float]] = field(default_factory=list)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    @property
    def w(self) -> float:
        return max(1.0, self.x1 - self.x0)

    @property
    def h(self) -> float:
        return max(1.0, self.y1 - self.y0)

    def local_basis(self) -> tuple[float, float, float, float]:
        """Return (ux, uy, vx, vy) unit vectors along top edge and downward normal."""
        if len(self.poly) >= 4:
            dx = self.poly[1][0] - self.poly[0][0]
            dy = self.poly[1][1] - self.poly[0][1]
            mag = math.hypot(dx, dy)
            if mag > 4.0 and abs(dy) <= abs(dx) * 0.7:
                ux, uy = dx / mag, dy / mag
                return ux, uy, -uy, ux
        return 1.0, 0.0, 0.0, 1.0


@dataclass
class _SerialCandidate:
    box: _OcrBox
    raw_cleaned: str
    prefix: str  # e.g. '86A'
    alt_prefixes: list[str]
    tail: str  # e.g. '50550' or '214345' or '1412'
    score: float
    repaired_from: str = ""
    repair_note: str = ""
    ambiguous_repair: bool = False

    @property
    def full(self) -> str:
        return f"{self.prefix}{self.tail}"


def _get_ocr_engine() -> Any:
    """Thread-safe singleton loader for RapidOCR ONNXRuntime engine."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        with _OCR_LOCK:
            if _OCR_ENGINE is None:
                from rapidocr_onnxruntime import RapidOCR

                _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _run_rapidocr(img_bgr: np.ndarray) -> list[_OcrBox]:
    """Run RapidOCR on a BGR numpy image and convert results to _OcrBox objects."""
    h, w = img_bgr.shape[:2]
    engine = _get_ocr_engine()
    result, _ = engine(img_bgr)
    boxes: list[_OcrBox] = []
    if not result:
        return boxes
    for item in result:
        if not item or len(item) < 3:
            continue
        poly_raw, text, score = item[0], str(item[1] or ""), float(item[2] or 0.0)
        pts = [(float(p[0]), float(p[1])) for p in poly_raw]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        boxes.append(
            _OcrBox(
                x0=min(xs),
                y0=min(ys),
                x1=max(xs),
                y1=max(ys),
                text=text.strip(),
                score=score,
                img_w=w,
                img_h=h,
                poly=pts,
            )
        )
    return boxes


def _pil_to_bgr_pair(
    img: Image.Image,
    enhance_contrast: bool = True,
    min_long_edge: int = 1536,
    max_edge: int = 1920,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (inference_bgr, native_orig_bgr, scale_from_orig_to_inf).

    Upscales compact (<1300px) WhatsApp/compressed photos to ~1536px long edge
    so dense 12/13-block & tilted grids retain clear ~16px+ serial characters.
    """
    rgb_orig = img.convert("RGB")
    orig_w, orig_h = rgb_orig.size
    orig_bgr = cv2.cvtColor(np.array(rgb_orig), cv2.COLOR_RGB2BGR)

    longest = max(orig_w, orig_h)
    if longest > max_edge:
        scale = max_edge / float(longest)
        inf_bgr = cv2.resize(orig_bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    elif longest < 1300:
        scale = min_long_edge / float(longest)
        inf_bgr = cv2.resize(orig_bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    else:
        scale = 1.0
        inf_bgr = orig_bgr.copy()

    if enhance_contrast:
        lab = cv2.cvtColor(inf_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        if float(np.mean(l_ch)) < 95.0:
            clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
            l_ch = clahe.apply(l_ch)
            inf_bgr = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return inf_bgr, orig_bgr, scale


def _is_date_or_non_serial(raw_text: str) -> bool:
    """Reject draw date, draw number ('61ST DRAW ON'), and weekday boxes."""
    up = raw_text.upper()
    if _DATE_TOKEN_RE.search(up) or any(
        tok in up for tok in ("DRAW", "ONWARDS", "CRORE", "WEEKLY", "TUESDAY", "WEDNESDAY", "THURSDAY", "MONDAY", "FRIDAY", "SATURDAY", "SUNDAY")
    ):
        return True
    # Preserve serial boxes that only touch the trailing draw year ('37A114:12026' -> '37A11412026')
    cleaned_no_sep = _clean_text_for_serial(up)
    if re.match(r"^[0-9O]{2}[A-Z][0-9O]{5,}(?:025|026|027|028)$", cleaned_no_sep):
        return False
    digits_only = re.sub(r"[^0-9]", "", raw_text)
    cleaned_digits = _clean_tail_digits(up)
    if (len(digits_only) >= 5 and re.search(r"202[4-9]", digits_only)) or (
        len(cleaned_digits) >= 6 and re.search(r"202[4-9]", cleaned_digits)
    ):
        return True
    return False


def _clean_text_for_serial(text: str) -> str:
    """Strip OCR punctuation/header noise while keeping alphanumeric structure."""
    up = text.upper()
    up = _HEADER_NOISE_RE.sub(" ", up)
    up = re.sub(r"[:=.,/~|\\_\-\s]+", "", up)
    return up


def _clean_tail_digits(raw_tail: str) -> str:
    """Normalize digit tail and strip spurious phonetic watermark letters."""
    mapped = (
        raw_tail.upper()
        .replace("O", "0")
        .replace("Q", "0")
        .replace("I", "1")
        .replace("L", "1")
        .replace("Z", "2")
        .replace("S", "5")
        .replace("B", "8")
    )
    return re.sub(r"[^0-9]", "", mapped)


def _extract_serial_from_string(cleaned: str) -> tuple[str, list[str], str] | None:
    """Find (primary_prefix, alt_prefixes, digits_tail) inside cleaned uppercase text."""
    if re.search(r"^\d{2}ST", cleaned):
        return None
    # Normalize leading OCR lookalikes before digit+letter prefix (e.g. 'S5A' -> '85A')
    norm = cleaned
    if len(norm) >= 8 and norm[0] == "S" and norm[1].isdigit() and norm[2].isalpha():
        norm = "8" + norm[1:]

    m = re.search(r"([0-9O]?)([0-9O]{2})([A-Z])([0-9A-Z]{3,12})", norm)
    extra = ""
    p_digits = ""
    p_letter = ""
    raw_tail = ""
    clipped_1 = False
    if m:
        extra = m.group(1).replace("O", "0")
        p_digits = m.group(2).replace("O", "0")
        p_letter = m.group(3)
        raw_tail = m.group(4)
    else:
        # Handle 'G' misread as '0'/'6'/'8' inside pure-digit OCR reads like '690505001' or '62686200'
        m_num = re.search(r"^(69|62|82)[068O]([0-9]{5,8})$", norm)
        # Handle spurious 'Q'/'O' between the 2 prefix digits like 'M8Q5A6139983' -> '85A6139983'
        m_inter = re.search(r"([0-9O])[QO]([0-9O])([AG])([0-9A-Z]{5,9})", norm)
        if m_num:
            p_digits = m_num.group(1)
            p_letter = "G"
            raw_tail = m_num.group(2)
        elif m_inter:
            p_digits = (m_inter.group(1) + m_inter.group(2)).replace("O", "0")
            p_letter = m_inter.group(3)
            raw_tail = m_inter.group(4)
        else:
            # Handle 1-digit clipped prefix like '9G5051215' (69G) or '2G863010' (62G)
            m_clip = re.search(r"^([0-9O])([GA])([0-9A-Z]{5,9})$", norm)
            if m_clip:
                p_digits = "0" + m_clip.group(1).replace("O", "0")
                p_letter = m_clip.group(2)
                raw_tail = m_clip.group(3)
                clipped_1 = True
            else:
                return None

    if p_letter == "0":
        p_letter = "G"
    tail = _clean_tail_digits(raw_tail)
    # Strip fused draw-year suffix ('026' from '01-12-2026' touching end of serial, e.g. '37A11412026' -> '11412')
    if len(tail) >= 8 and tail.endswith(("025", "026", "027", "028")):
        tail = tail[:-3]
    if len(tail) < 3 or len(tail) > 9 or re.search(r"202[4-9]", tail):
        return None
    if p_letter in ("T", "S", "N", "D") and len(tail) <= 3:
        return None

    primary = f"{p_digits}{p_letter}"
    alts: list[str] = []
    if clipped_1:
        second_d = p_digits[1]
        for lead_d in ("6", "8", "5", "7", "3", "4", "9", "2", "1"):
            cand_p = f"{lead_d}{second_d}{p_letter}"
            if cand_p not in alts:
                alts.append(cand_p)
    if p_letter == "I":
        for l_alt in ("G", "A"):
            alt = f"{p_digits}{l_alt}"
            if alt not in alts:
                alts.append(alt)
    if extra:
        letters = ("G", "A") if p_letter == "I" else (p_letter,)
        for lt in letters:
            for alt in (f"{extra}{p_digits[1]}{lt}", f"{extra}{p_digits[0]}{lt}"):
                if alt != primary and alt not in alts:
                    alts.append(alt)
    return primary, alts, tail


def _find_serial_candidates(boxes: list[_OcrBox]) -> list[_SerialCandidate]:
    """Extract serial candidates from single OCR boxes and horizontally adjacent pairs."""
    candidates: list[_SerialCandidate] = []
    used_indices: set[int] = set()

    # Pass 1: horizontally adjacent box pairs like '69G' + '24330' or '90A 83' + '112'
    for i, b1 in enumerate(boxes):
        if _is_date_or_non_serial(b1.text):
            continue
        c1 = _clean_text_for_serial(b1.text)
        if _PREFIX_ONLY_RE.match(c1):
            best_j = -1
            best_dist = 1e9
            for j, b2 in enumerate(boxes):
                if i == j or j in used_indices or _is_date_or_non_serial(b2.text):
                    continue
                if abs(b1.cy - b2.cy) <= max(b1.h, b2.h) * 0.9:
                    gap = b2.x0 - b1.x1
                    if -b1.w * 0.35 <= gap <= b1.w * 2.0 and gap < best_dist:
                        c2 = _clean_tail_digits(_clean_text_for_serial(b2.text))
                        if 3 <= len(c2) <= 7:
                            best_j = j
                            best_dist = gap
            if best_j >= 0:
                b2 = boxes[best_j]
                tail = _clean_tail_digits(_clean_text_for_serial(b2.text))
                merged = _OcrBox(
                    x0=min(b1.x0, b2.x0),
                    y0=min(b1.y0, b2.y0),
                    x1=max(b1.x1, b2.x1),
                    y1=max(b1.y1, b2.y1),
                    text=f"{b1.text} {b2.text}",
                    score=min(b1.score, b2.score),
                    img_w=b1.img_w,
                    img_h=b1.img_h,
                )
                prefix = c1.replace("O", "0")
                alts = [f"{prefix[:2]}G", f"{prefix[:2]}A"] if prefix[2] == "I" else []
                candidates.append(
                    _SerialCandidate(
                        box=merged,
                        raw_cleaned=f"{prefix}{tail}",
                        prefix=prefix,
                        alt_prefixes=alts,
                        tail=tail,
                        score=merged.score,
                    )
                )
                used_indices.add(i)
                used_indices.add(best_j)

    # Pass 2: single-box serial extraction (plus rubber-band split merge if trailing 2-digit + 3-digit)
    for i, b in enumerate(boxes):
        if i in used_indices or _is_date_or_non_serial(b.text):
            continue
        cleaned = _clean_text_for_serial(b.text)
        ext = _extract_serial_from_string(cleaned)
        if not ext:
            continue
        prefix, alts, tail = ext
        candidates.append(
            _SerialCandidate(
                box=b,
                raw_cleaned=f"{prefix}{tail}",
                prefix=prefix,
                alt_prefixes=alts,
                tail=tail,
                score=b.score,
            )
        )

    return candidates


def _build_stock_lookup(active_draw_date: str) -> dict[str, list[dict[str, Any]]]:
    """Load imported purchase stock indexed by group_prefix for constraint repair."""
    norm_date = normalize_draw_date(active_draw_date) if active_draw_date else ""
    if not norm_date:
        return {}
    try:
        rows = list_purchase_stock(norm_date)
    except Exception:
        return {}
    by_prefix: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        gp = str(row.get("group_prefix") or "").upper()
        if gp:
            by_prefix.setdefault(gp, []).append(row)
    return by_prefix


def _stock_contains(
    stock_by_prefix: dict[str, list[dict[str, Any]]],
    prefix: str,
    num: int,
) -> list[dict[str, Any]]:
    """Return matching stock rows where prefix & integer num fall within [from_num, to_num]."""
    return [
        row
        for row in stock_by_prefix.get(prefix, [])
        if int(row["from_num"]) <= num <= int(row["to_num"])
    ]


def _prefixes_similar(p1: str, p2: str) -> bool:
    """Return True if two 3-char prefixes match directly or via visual char confusions."""
    if p1 == p2:
        return True
    if len(p1) != 3 or len(p2) != 3:
        return False
    # Check per-character compatibility (allow 1 confusable diff, or 2 if both are confusable like 17I vs 87A)
    diffs = [i for i in range(3) if p1[i] != p2[i]]
    if len(diffs) > 2:
        return False
    for i in diffs:
        ok = any(p1[i] in grp and p2[i] in grp for grp in _CONFUSABLE_CHAR_GROUPS)
        if not ok:
            return False
    return True


def _delete_k_digit_variants(tail: str, target_len: int = 5) -> list[tuple[tuple[int, ...], str]]:
    """Drop 1–4 spurious digits from a 6- to 9-digit tail to reach target_len=5."""
    k = len(tail) - target_len
    if k == 1:
        seen: set[str] = set()
        out: list[tuple[tuple[int, ...], str]] = []
        for idx in range(len(tail)):
            cand = tail[:idx] + tail[idx + 1 :]
            if cand not in seen:
                seen.add(cand)
                out.append(((idx,), cand))
        return out
    if k == 2:
        seen2: set[str] = set()
        out2: list[tuple[tuple[int, ...], str]] = []
        for i in range(len(tail)):
            for j in range(i + 1, len(tail)):
                cand = tail[:i] + tail[i + 1 : j] + tail[j + 1 :]
                if cand not in seen2:
                    seen2.add(cand)
                    out2.append(((i, j), cand))
        return out2
    if k in (3, 4) and len(tail) <= 9:
        # Focus on removing spurious '1'/'7'/trailing glyphs from noisy 8/9-digit OCR strings like '214130101'
        removable = [i for i, ch in enumerate(tail) if ch in ("1", "7", "0", "5") or i >= len(tail) - 2]
        if len(removable) < k:
            removable = list(range(len(tail)))
        from itertools import combinations

        seen_m: set[str] = set()
        out_m: list[tuple[tuple[int, ...], str]] = []
        for idxs in combinations(removable, k):
            idx_set = set(idxs)
            cand = "".join(ch for pos, ch in enumerate(tail) if pos not in idx_set)
            if len(cand) == target_len and cand not in seen_m:
                seen_m.add(cand)
                out_m.append((idxs, cand))
        return out_m
    return []


def _insert_digits_to_five(tail: str) -> list[str]:
    """Generate candidate 5-digit tails from a 3-digit or 4-digit tail."""
    if len(tail) == 4:
        seen: list[str] = []
        for idx in range(len(tail)):
            cand = tail[:idx] + tail[idx] + tail[idx:]
            if cand not in seen:
                seen.append(cand)
        for ch in ("1", "0", "7", "4", "8", "2", "3", "5", "6", "9"):
            for idx in range(len(tail) + 1):
                cand = tail[:idx] + ch + tail[idx:]
                if cand not in seen:
                    seen.append(cand)
        return seen
    if len(tail) == 3:
        seen3: list[str] = []
        for lead in ("11", "10", "01", "21", "12", "71", "17", "22", "31", "41", "51", "61", "70", "81"):
            cand = lead + tail
            if cand not in seen3:
                seen3.append(cand)
        for idx in range(1, len(tail) + 1):
            for ch in ("11", "1", "0"):
                c = tail[:idx] + ch + tail[idx:]
                if len(c) == 5 and c not in seen3:
                    seen3.append(c)
        return seen3
    return []


def _repair_5digit_confusable(
    prefix: str,
    tail: str,
    peer_cands: list[_SerialCandidate],
    stock_by_prefix: dict[str, list[dict[str, Any]]],
    role: str,
) -> tuple[str, str, str, bool] | None:
    """Attempt 1-digit visual confusion repair on a 5-digit tail ONLY when invalid/conflicting.

    Note: for front roles, peer_cands must ONLY contain the sibling front print (never back_last).
    An already in-stock 5-digit front is ONLY changed if a 1-digit edit exact-matches its sibling front.
    """
    clean_peers = [p for p in peer_cands if len(p.tail) == 5]
    num = int(tail)
    in_stk_now = bool(stock_by_prefix and _stock_contains(stock_by_prefix, prefix, num))
    peer_same_prefix = [p for p in clean_peers if p.prefix == prefix]

    back_below_front = role == "back" and any(int(p.tail) > num for p in peer_same_prefix)
    front_conflict = role != "back" and any(
        p.tail != tail and _stock_contains(stock_by_prefix, p.prefix, int(p.tail))
        for p in clean_peers
    )
    if in_stk_now and not back_below_front and not front_conflict:
        return None

    cand_prefixes = [prefix]
    if stock_by_prefix and (prefix not in stock_by_prefix or not in_stk_now):
        for gp in stock_by_prefix:
            if gp != prefix and _prefixes_similar(prefix, gp):
                cand_prefixes.append(gp)

    for cp in cand_prefixes:
        scored: list[tuple[int, str, str]] = []
        for idx, ch in enumerate(tail):
            alts = _CONFUSABLE_DIGITS.get(ch, ())
            for rank, alt_ch in enumerate(alts):
                cand_tail = tail[:idx] + alt_ch + tail[idx + 1 :]
                cand_num = int(cand_tail)
                stk_rows = _stock_contains(stock_by_prefix, cp, cand_num) if stock_by_prefix else []
                if stock_by_prefix and not stk_rows:
                    continue

                score = (100 if cp == prefix else 65) - rank * 5
                exact_front_peer = False
                for p in clean_peers:
                    p_num = int(p.tail)
                    if role != "back":
                        if cand_tail == p.tail and cp == p.prefix:
                            score += 180
                            exact_front_peer = True
                    else:
                        to_off = int(stk_rows[0].get("to_offset", 0)) if stk_rows else 0
                        in_range_to = (not stk_rows) or (cand_num + to_off <= int(stk_rows[0]["to_num"]))
                        if in_range_to and 1 <= cand_num - p_num <= 45:
                            score += 140
                        elif in_range_to and cand_num >= p_num:
                            score += 40

                # Never overwrite an already in-stock front print unless it aligns identically with sibling front!
                if role != "back" and in_stk_now and not exact_front_peer:
                    continue
                scored.append((score, cand_tail, f"{tail}->{cand_tail}"))

        if scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            best_s, best_v, desc = scored[0]
            ties = {x[1] for x in scored if x[0] == best_s}
            if best_s >= 120 or (not in_stk_now and best_s >= 90 and len(ties) == 1):
                ambiguous = len(ties) > 1
                return cp, best_v, f"1-digit visual repair ({desc})", ambiguous

    return None


def _repair_serial(
    cand: _SerialCandidate,
    peer_cands: list[_SerialCandidate],
    stock_by_prefix: dict[str, list[dict[str, Any]]],
    role: str,
) -> _SerialCandidate:
    """Repair prefix & digit-length/confusable glitches using block peers and imported stock."""
    prefix = cand.prefix
    tail = cand.tail
    clean_peers = [p for p in peer_cands if len(p.tail) == 5]

    # Step 1: Resolve 3-digit / 'I' OCR prefix glitches ('876A' -> '86A', '62I' -> '62G')
    for alt_p in cand.alt_prefixes:
        if any(p.prefix == alt_p for p in peer_cands) or (
            stock_by_prefix and alt_p in stock_by_prefix and prefix not in stock_by_prefix
        ):
            old_full = cand.full
            old_p = prefix
            prefix = alt_p
            cand = _SerialCandidate(
                box=cand.box,
                raw_cleaned=cand.raw_cleaned,
                prefix=prefix,
                alt_prefixes=cand.alt_prefixes,
                tail=tail,
                score=cand.score,
                repaired_from=old_full,
                repair_note=f"Prefix {old_p}->{prefix}",
                ambiguous_repair=cand.ambiguous_repair,
            )
            break

    # Resolve confusable prefix mismatch against block peer or stock ('17A'->'37A', '51A'->'85A')
    peer_prefixes_match = [
        p.prefix for p in clean_peers if p.prefix != prefix and _prefixes_similar(prefix, p.prefix)
    ]
    if peer_prefixes_match and (
        not stock_by_prefix
        or len(tail) != 5
        or not _stock_contains(stock_by_prefix, prefix, int(tail))
    ):
        for pp in peer_prefixes_match:
            if not stock_by_prefix or pp in stock_by_prefix:
                old_full = cand.repaired_from or cand.full
                old_p = prefix
                prefix = pp
                cand = _SerialCandidate(
                    box=cand.box,
                    raw_cleaned=cand.raw_cleaned,
                    prefix=prefix,
                    alt_prefixes=cand.alt_prefixes,
                    tail=tail,
                    score=cand.score,
                    repaired_from=old_full,
                    repair_note=f"Confusable prefix {old_p}->{prefix}",
                    ambiguous_repair=cand.ambiguous_repair,
                )
                break

    # Step 2: 5 digits — check confusable prefix in stock, then 1-digit confusable repair if invalid
    if len(tail) == 5:
        if stock_by_prefix and not _stock_contains(stock_by_prefix, prefix, int(tail)):
            num = int(tail)
            hits = [
                gp
                for gp in stock_by_prefix
                if _prefixes_similar(prefix, gp) and _stock_contains(stock_by_prefix, gp, num)
            ]
            if len(hits) == 1:
                new_p = hits[0]
                return _SerialCandidate(
                    box=cand.box,
                    raw_cleaned=cand.raw_cleaned,
                    prefix=new_p,
                    alt_prefixes=[],
                    tail=tail,
                    score=cand.score,
                    repaired_from=cand.repaired_from or cand.full,
                    repair_note=f"Prefix {prefix}->{new_p} via stock",
                    ambiguous_repair=cand.ambiguous_repair,
                )

        if stock_by_prefix:
            conf_fix = _repair_5digit_confusable(prefix, tail, peer_cands, stock_by_prefix, role=role)
            if conf_fix is not None:
                new_p, new_t, note, amb = conf_fix
                return _SerialCandidate(
                    box=cand.box,
                    raw_cleaned=cand.raw_cleaned,
                    prefix=new_p,
                    alt_prefixes=[],
                    tail=new_t,
                    score=cand.score * 0.92,
                    repaired_from=cand.repaired_from or cand.full,
                    repair_note=note,
                    ambiguous_repair=amb,
                )
            # Out-of-stock 5-digit ending in border/barcode glyph (e.g. '14148' -> '1414' -> '11414')
            if not _stock_contains(stock_by_prefix, prefix, int(tail)):
                cand_ps = [prefix] if prefix in stock_by_prefix else [gp for gp in stock_by_prefix if _prefixes_similar(prefix, gp)]
                sub_hits: list[tuple[int, str, str]] = []
                peer_nums = [int(p.tail) for p in clean_peers]
                for cp in cand_ps:
                    for r_idx, v in enumerate(_insert_digits_to_five(tail[:4])):
                        vn = int(v)
                        rows = _stock_contains(stock_by_prefix, cp, vn)
                        if rows:
                            sc_hit = (120 if cp == prefix else 90) + max(0, 20 - r_idx)
                            if peer_nums and role == "back":
                                to_off = int(rows[0].get("to_offset", 0))
                                if any(1 <= vn - pn <= 45 and vn + to_off <= int(rows[0]["to_num"]) for pn in peer_nums):
                                    sc_hit += 80
                            sub_hits.append((sc_hit, cp, v))
                if sub_hits:
                    sub_hits.sort(key=lambda x: x[0], reverse=True)
                    top_s = sub_hits[0][0]
                    uniq = {(x[1], x[2]) for x in sub_hits if x[0] == top_s}
                    if len(uniq) == 1:
                        best_cp, best_v = next(iter(uniq))
                        return _SerialCandidate(
                            box=cand.box,
                            raw_cleaned=cand.raw_cleaned,
                            prefix=best_cp,
                            alt_prefixes=[],
                            tail=best_v,
                            score=cand.score * 0.88,
                            repaired_from=cand.repaired_from or cand.full,
                            repair_note=f"Trimmed trailing glyph & stock repair ({tail}->{best_v})",
                        )
        return cand

    # Step 3: 6–9 digits -> drop spurious phonetic/glyph chars
    if len(tail) in (6, 7, 8, 9):
        variants = _delete_k_digit_variants(tail, target_len=5)
        for p in clean_peers:
            for _, v in variants:
                if v == p.tail and role != "back":
                    return _SerialCandidate(
                        box=cand.box,
                        raw_cleaned=cand.raw_cleaned,
                        prefix=prefix,
                        alt_prefixes=[],
                        tail=v,
                        score=cand.score,
                        repaired_from=cand.repaired_from or cand.full,
                        repair_note=f"{len(tail)}->5 matched front peer ({tail}->{v})",
                    )

        candidate_prefixes = [prefix]
        if stock_by_prefix and prefix not in stock_by_prefix:
            candidate_prefixes = [gp for gp in stock_by_prefix if _prefixes_similar(prefix, gp)] or [prefix]

        scored: list[tuple[int, str, str, str]] = []
        front_tails = {int(p.tail) for p in clean_peers}
        for cp in candidate_prefixes:
            for del_indices, v in variants:
                v_num = int(v)
                s = 0 if cp == prefix else -15
                reasons: list[str] = []
                stk_rows = _stock_contains(stock_by_prefix, cp, v_num) if stock_by_prefix else []
                if stock_by_prefix and not stk_rows:
                    continue
                if stk_rows:
                    s += 220
                    reasons.append("in stock")
                if role == "back" and del_indices[-1] == len(tail) - 1:
                    s += 45
                    reasons.append("trimmed trailing artifact")
                if any(tail[di] in ("1", "7") for di in del_indices):
                    s += 15
                    reasons.append("dropped spurious '1'/'7'")
                if role == "back" and v_num in front_tails:
                    s -= 40
                elif role != "back":
                    for ft in front_tails:
                        diff = abs(v_num - ft)
                        if diff <= 100:
                            s += 100 - diff
                            reasons.append("near peer")
                elif front_tails:
                    min_pos = min((v_num - ft for ft in front_tails if v_num > ft), default=999)
                    if 1 <= min_pos <= 45:
                        to_off = int(stk_rows[0].get("to_offset", 0)) if stk_rows else 0
                        if not stk_rows or v_num + to_off <= int(stk_rows[0]["to_num"]):
                            s += 30
                            reasons.append(f"+{min_pos} above front")
                if s > 0:
                    scored.append((s, cp, v, ", ".join(reasons)))
        if scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            best_s, best_p, best_v, best_reason = scored[0]
            if best_s >= 55:
                ties = {x[2] for x in scored if x[0] == best_s}
                return _SerialCandidate(
                    box=cand.box,
                    raw_cleaned=cand.raw_cleaned,
                    prefix=best_p,
                    alt_prefixes=[],
                    tail=best_v,
                    score=cand.score,
                    repaired_from=cand.repaired_from or cand.full,
                    repair_note=f"{len(tail)}->5 repair ({tail}->{best_v}: {best_reason})",
                    ambiguous_repair=len(ties) > 1,
                )

    # Step 4: 3 or 4 digits -> insert/duplicate collapsed '1' strokes using peers & stock
    if len(tail) in (3, 4):
        variants = _insert_digits_to_five(tail)
        if role != "back":
            for p in clean_peers:
                if p.tail in variants:
                    return _SerialCandidate(
                        box=cand.box,
                        raw_cleaned=cand.raw_cleaned,
                        prefix=p.prefix or prefix,
                        alt_prefixes=[],
                        tail=p.tail,
                        score=cand.score,
                        repaired_from=cand.repaired_from or cand.full,
                        repair_note=f"{len(tail)}->5 matched block peer ({tail}->{p.tail})",
                    )

        candidate_prefixes = [prefix]
        if stock_by_prefix and prefix not in stock_by_prefix:
            candidate_prefixes = [gp for gp in stock_by_prefix if _prefixes_similar(prefix, gp)] or [prefix]

        peer_nums = [int(p.tail) for p in clean_peers]
        hits: list[tuple[int, str, str]] = []
        for cp in candidate_prefixes:
            for rank_idx, v in enumerate(variants):
                v_num = int(v)
                stk_rows = _stock_contains(stock_by_prefix, cp, v_num) if stock_by_prefix else []
                if stk_rows:
                    sc = 120 if cp == prefix else 80
                    sc += max(0, 30 - rank_idx)
                    if peer_nums:
                        if role == "back":
                            to_off = int(stk_rows[0].get("to_offset", 0))
                            pos_diffs = [
                                v_num - pn
                                for pn in peer_nums
                                if 1 <= v_num - pn <= 45 and v_num + to_off <= int(stk_rows[0]["to_num"])
                            ]
                            if pos_diffs:
                                sc += 80
                        else:
                            if v_num in peer_nums:
                                sc += 150
                            elif min(abs(v_num - pn) for pn in peer_nums) <= 45:
                                sc += 60
                    hits.append((sc, cp, v))
        if hits:
            hits.sort(key=lambda x: x[0], reverse=True)
            best_s, best_p, best_v = hits[0]
            top_unique = {x[2] for x in hits if x[0] == best_s}
            if len(top_unique) == 1:
                return _SerialCandidate(
                    box=cand.box,
                    raw_cleaned=cand.raw_cleaned,
                    prefix=best_p,
                    alt_prefixes=[],
                    tail=best_v,
                    score=cand.score * 0.9,
                    repaired_from=cand.repaired_from or cand.full,
                    repair_note=f"{len(tail)}->5 stock repair ({cand.full}->{best_p}{best_v})",
                )

    return cand


def _project_uv(
    px: float,
    py: float,
    ox: float,
    oy: float,
    basis: tuple[float, float, float, float],
    w_card: float,
    h_card: float,
) -> tuple[float, float]:
    """Project image point (px, py) into normalized card-local (u, v) coordinates."""
    ux, uy, vx, vy = basis
    dx = px - ox
    dy = py - oy
    return (dx * ux + dy * uy) / max(1.0, w_card), (dx * vx + dy * vy) / max(1.0, h_card)


def _cluster_cards_from_boxes(
    boxes: list[_OcrBox],
    serials: list[_SerialCandidate],
    img_w: int,
    img_h: int,
) -> list[dict[str, Any]]:
    """Build 2D tilted card frames anchored by horizontal DEAR & CRORE headers.

    Works seamlessly across 1/2/3-column layouts AND 15-degree diagonally tilted photos
    because each card defines its own local (u_hat, v_hat) frame scaled by DEAR width.
    """
    dear_boxes = [
        b
        for b in boxes
        if b.w >= b.h * 0.9 and "DEAR" in b.text.upper() and not re.search(r"202\d", b.text)
    ]
    merged_dear_boxes = [
        b
        for b in boxes
        if b.w >= b.h * 0.9 and "DEAR" in b.text.upper()
    ]
    crore_boxes = [b for b in boxes if b.w >= b.h * 0.8 and "CRORE" in b.text.upper()]
    date_boxes = [b for b in boxes if b.w >= b.h * 0.9 and _DATE_TOKEN_RE.search(b.text)]

    if not merged_dear_boxes and not crore_boxes and not date_boxes and not serials:
        return []

    # Estimate canonical DEAR logo width (note: merged 'DEAR01-12-2026' is wider, so prefer short boxes)
    short_dear_ws = [b.w for b in dear_boxes if len(b.text.strip()) <= 7]
    if short_dear_ws:
        dear_w = float(np.percentile(short_dear_ws, 45))
    elif merged_dear_boxes:
        dear_w = min(float(np.percentile([b.w for b in merged_dear_boxes], 30)), img_w * 0.30)
    else:
        dear_w = img_w * 0.16

    w_card = max(img_w * 0.22, min(img_w * 0.70, dear_w * 2.25))
    h_card = w_card * 0.56

    # Global fallback basis from median horizontal DEAR edge
    bases = [b.local_basis() for b in dear_boxes]
    if bases:
        ux_g = float(np.median([t[0] for t in bases]))
        uy_g = float(np.median([t[1] for t in bases]))
        mag_g = math.hypot(ux_g, uy_g) or 1.0
        global_basis = (ux_g / mag_g, uy_g / mag_g, -uy_g / mag_g, ux_g / mag_g)
    else:
        global_basis = (1.0, 0.0, 0.0, 1.0)

    cards: list[dict[str, Any]] = []

    def _near_existing_card(px: float, py: float, u_tol: float = 0.45, v_tol: float = 0.45) -> bool:
        for c in cards:
            du, dv = _project_uv(px, py, c["cx"], c["cy"], c["basis"], w_card, h_card)
            if abs(du) <= u_tol and abs(dv) <= v_tol:
                return True
        return False

    # Step 1: Seed from clean 'DEAR' header boxes (deduplicating closely adjacent fragments)
    for b in sorted(merged_dear_boxes, key=lambda x: (x.cy, x.cx)):
        # For merged 'DEAR 01-12-2026', shift X center left onto the DEAR half
        est_cx = b.x0 + dear_w * 0.5 if b.w > dear_w * 1.45 else b.cx
        est_cy = b.cy
        if not _near_existing_card(est_cx, est_cy, u_tol=0.45, v_tol=0.45):
            basis = b.local_basis() if len(b.text.strip()) <= 7 else global_basis
            cards.append(
                {
                    "cx": est_cx,
                    "cy": est_cy,
                    "basis": basis,
                    "w_card": w_card,
                    "h_card": h_card,
                    "anchors": [b],
                }
            )

    # Step 2: Any CRORE box not belonging to an existing card spawns a missing-DEAR card
    # CRORE sits at roughly (+0.52 * w_card, +0.42 * h_card) relative to DEAR center
    ux_g, uy_g, vx_g, vy_g = global_basis
    for cr in sorted(crore_boxes, key=lambda x: (x.cy, x.cx)):
        inferred_cx = cr.cx - 0.52 * w_card * ux_g - 0.42 * h_card * vx_g
        inferred_cy = cr.cy - 0.52 * w_card * uy_g - 0.42 * h_card * vy_g
        if not _near_existing_card(inferred_cx, inferred_cy, u_tol=0.60, v_tol=0.62):
            cards.append(
                {
                    "cx": inferred_cx,
                    "cy": inferred_cy,
                    "basis": global_basis,
                    "w_card": w_card,
                    "h_card": h_card,
                    "anchors": [cr],
                }
            )

    # Step 3: Uncovered left-side DATE boxes (~ -0.04 * w_card, +0.26 * h_card relative to DEAR)
    for dt in sorted(date_boxes, key=lambda x: (x.cy, x.cx)):
        # Check if inside ANY existing card's front bounds [-0.30..+0.90, -0.25..+0.80]
        covered = False
        for c in cards:
            du, dv = _project_uv(dt.cx, dt.cy, c["cx"], c["cy"], c["basis"], w_card, h_card)
            if -0.32 <= du <= 0.90 and -0.25 <= dv <= 0.85:
                covered = True
                c["anchors"].append(dt)
                break
        if not covered:
            # Left-middle date is usually under DEAR (~ +0.26 * h_card); upper-right date sits beside DEAR
            inferred_cx = dt.cx + 0.04 * w_card * ux_g - 0.25 * h_card * vx_g
            inferred_cy = dt.cy + 0.04 * w_card * uy_g - 0.25 * h_card * vy_g
            if not _near_existing_card(inferred_cx, inferred_cy, u_tol=0.55, v_tol=0.55):
                cards.append(
                    {
                        "cx": inferred_cx,
                        "cy": inferred_cy,
                        "basis": global_basis,
                        "w_card": w_card,
                        "h_card": h_card,
                        "anchors": [dt],
                    }
                )

    if not cards:
        return []

    # Sort cards in visual row-major order (using global v_hat row bands & u_hat left->right)
    row_band = max(h_card * 0.72, img_h * 0.07)
    for idx_c, c in enumerate(cards):
        u_pos = c["cx"] * ux_g + c["cy"] * uy_g
        v_pos = c["cx"] * vx_g + c["cy"] * vy_g
        c["_u_pos"] = u_pos
        c["_v_pos"] = v_pos
        c["front_tr"] = None
        c["front_bl"] = None
        c["back_last"] = None
        c["all_boxes"] = []

    cards.sort(key=lambda c: (int(round(c["_v_pos"] / row_band)), c["_u_pos"]))

    # Assign general OCR boxes within expanded card bounds for date/draw_time/bbox extraction
    for b in boxes:
        best_c = None
        best_d2 = 1e9
        for c in cards:
            du, dv = _project_uv(b.cx, b.cy, c["cx"], c["cy"], c["basis"], w_card, h_card)
            if -0.35 <= du <= 0.95 and -0.75 <= dv <= 0.90:
                d2 = du * du + dv * dv
                if d2 < best_d2:
                    best_d2 = d2
                    best_c = c
        if best_c is not None:
            best_c["all_boxes"].append(b)

    # Assign serial candidates globally by role affinity in card-local rotated (du, dv) space!
    # Claim order matters so adjacent stacked cards never steal neighbors' serials:
    # 1. Assign front_tr first (tight right-beside DEAR: du in [0.02, 0.88], dv in [-0.36, 0.16])
    # 2. Assign front_bl second (tight bottom-left of own card: du in [-0.36, 0.42], dv in [0.28, 0.96])
    # 3. Assign back_last LAST from remaining upper-right strips (du in [0.02, 0.88], dv in [-0.95, -0.26])
    claimed_cand_ids: set[int] = set()

    # Pass 1: front_tr (target center ~ (du=+0.36, dv=-0.12))
    ftr_pairs: list[tuple[float, int, int]] = []
    for c_idx, c in enumerate(cards):
        for s_idx, sc in enumerate(serials):
            du, dv = _project_uv(sc.box.cx, sc.box.cy, c["cx"], c["cy"], c["basis"], w_card, h_card)
            if 0.02 <= du <= 0.88 and -0.25 <= dv <= 0.16:
                dist = math.hypot((du - 0.36) * 1.1, (dv + 0.12) * 1.8)
                ftr_pairs.append((dist, c_idx, s_idx))
    for _dist, c_idx, s_idx in sorted(ftr_pairs):
        if s_idx not in claimed_cand_ids and cards[c_idx]["front_tr"] is None:
            cards[c_idx]["front_tr"] = serials[s_idx]
            claimed_cand_ids.add(s_idx)

    def _prefixes_compatible(cand: _SerialCandidate, ref: _SerialCandidate | None) -> bool:
        if ref is None:
            return True
        c_all = [cand.prefix] + cand.alt_prefixes
        r_all = [ref.prefix] + ref.alt_prefixes
        return any(_prefixes_similar(cp, rp) or cp[:2] == rp[:2] for cp in c_all for rp in r_all)

    # Pass 2: front_bl (target center ~ (du=+0.02, dv=+0.56))
    fbl_pairs: list[tuple[float, int, int]] = []
    for c_idx, c in enumerate(cards):
        ref_ftr = c["front_tr"]
        for s_idx, sc in enumerate(serials):
            if s_idx in claimed_cand_ids:
                continue
            if not _prefixes_compatible(sc, ref_ftr):
                continue
            du, dv = _project_uv(sc.box.cx, sc.box.cy, c["cx"], c["cy"], c["basis"], w_card, h_card)
            if -0.36 <= du <= 0.44 and 0.32 <= dv <= 0.78:
                dist = math.hypot(du - 0.02, (dv - 0.56) * 1.5)
                fbl_pairs.append((dist, c_idx, s_idx))
    for _dist, c_idx, s_idx in sorted(fbl_pairs):
        if s_idx not in claimed_cand_ids and cards[c_idx]["front_bl"] is None:
            cards[c_idx]["front_bl"] = serials[s_idx]
            claimed_cand_ids.add(s_idx)

    # Pass 3: back_last from remaining unclaimed strips directly above each card's top-right
    # Target center ~ (du=+0.36, dv=-0.50); take highest-up strip (smallest dv) if 3-layer stack!
    for c_idx, c in enumerate(cards):
        ref = c["front_tr"] or c["front_bl"]
        max_dv = (
            _project_uv(c["front_tr"].box.cx, c["front_tr"].box.cy, c["cx"], c["cy"], c["basis"], w_card, h_card)[1] - 0.14
            if c["front_tr"]
            else -0.26
        )
        best_s = -1
        best_dv = 1e9
        for s_idx, sc in enumerate(serials):
            if s_idx in claimed_cand_ids:
                continue
            du, dv = _project_uv(sc.box.cx, sc.box.cy, c["cx"], c["cy"], c["basis"], w_card, h_card)
            # Align horizontally with card top-right / front_tr
            u_target = (
                _project_uv(c["front_tr"].box.cx, c["front_tr"].box.cy, c["cx"], c["cy"], c["basis"], w_card, h_card)[0]
                if c["front_tr"]
                else 0.36
            )
            if -0.05 <= du <= 0.90 and abs(du - u_target) <= 0.32 and -0.95 <= dv <= max_dv:
                if not _prefixes_compatible(sc, ref):
                    continue
                if dv < best_dv:
                    best_dv = dv
                    best_s = s_idx
        if best_s >= 0:
            c["back_last"] = serials[best_s]
            claimed_cand_ids.add(best_s)

    return cards


def _split_front_and_back_serials(
    card: dict[str, Any],
) -> tuple[_SerialCandidate | None, _SerialCandidate | None, _SerialCandidate | None]:
    """Return assigned (front_tr, front_bl, back_last) for a clustered 2D card."""
    return card.get("front_tr"), card.get("front_bl"), card.get("back_last")


def _prepare_sharp_crop(
    orig_bgr: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    basis: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
    target_h: int = 56,
) -> np.ndarray | None:
    """Slice a native-resolution ROI, de-tilt along card basis if angled, and sharpen."""
    h, w = orig_bgr.shape[:2]
    ux, uy, _vx, _vy = basis
    if abs(uy) > 0.06:
        # Extract rotated rectangular patch deskewed so tilted serial text reads flat horizontal
        cx_crop = 0.5 * (x0 + x1)
        cy_crop = 0.5 * (y0 + y1)
        patch_w = max(12.0, float(x1 - x0))
        patch_h = max(8.0, float(y1 - y0))
        angle_deg = math.degrees(math.atan2(uy, ux))
        pad_r = int(round(0.6 * math.hypot(patch_w, patch_h))) + 6
        rx0 = max(0, int(round(cx_crop)) - pad_r)
        ry0 = max(0, int(round(cy_crop)) - pad_r)
        rx1 = min(w, int(round(cx_crop)) + pad_r)
        ry1 = min(h, int(round(cy_crop)) + pad_r)
        if rx1 - rx0 < 16 or ry1 - ry0 < 12:
            return None
        sub = orig_bgr[ry0:ry1, rx0:rx1]
        mat = cv2.getRotationMatrix2D((cx_crop - rx0, cy_crop - ry0), angle_deg, 1.0)
        rot = cv2.warpAffine(sub, mat, (sub.shape[1], sub.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        px0 = max(0, int(round((cx_crop - rx0) - 0.5 * patch_w)))
        py0 = max(0, int(round((cy_crop - ry0) - 0.5 * patch_h)))
        px1 = min(rot.shape[1], int(round((cx_crop - rx0) + 0.5 * patch_w)))
        py1 = min(rot.shape[0], int(round((cy_crop - ry0) + 0.5 * patch_h)))
        if px1 - px0 < 12 or py1 - py0 < 8:
            return None
        crop = rot[py0:py1, px0:px1]
    else:
        cx0 = max(0, x0)
        cy0 = max(0, y0)
        cx1 = min(w, x1)
        cy1 = min(h, y1)
        if cx1 - cx0 < 12 or cy1 - cy0 < 8:
            return None
        crop = orig_bgr[cy0:cy1, cx0:cx1]

    ch = crop.shape[0]
    if ch < target_h:
        fx = min(3.2, target_h / float(ch))
        crop = cv2.resize(crop, None, fx=fx, fy=fx, interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(crop, (0, 0), 1.0)
    return cv2.addWeighted(crop, 1.45, blur, -0.45, 0)


def _refine_flagged_slots_with_batch_crops(
    slots_per_card: list[list[Any]],
    cards: list[dict[str, Any]],
    orig_bgr: np.ndarray,
    scale_to_inf: float,
    stock_by_prefix: dict[str, list[dict[str, Any]]],
) -> None:
    """Run one fast batched text_recognizer call (~150ms/crop) on flagged or missing slots."""
    orig_h, orig_w = orig_bgr.shape[:2]
    inv_scale = 1.0 / max(1e-6, scale_to_inf)

    crop_jobs: list[tuple[int, int, _OcrBox, np.ndarray]] = []

    for c_idx, (card, trio) in enumerate(zip(cards, slots_per_card)):
        front_tr, front_bl, back_last = trio
        basis = card["basis"]
        ux, uy, vx, vy = basis
        wc, hc = card["w_card"], card["h_card"]

        for s_idx, sc in enumerate(trio):
            if sc is None:
                continue
            valid_len = len(sc.tail) == 5
            in_stk = (not stock_by_prefix) or (
                valid_len and bool(_stock_contains(stock_by_prefix, sc.prefix, int(sc.tail)))
            )
            disagrees = (
                s_idx in (0, 1)
                and front_tr is not None
                and front_bl is not None
                and front_tr.full != front_bl.full
            )
            back_invalid = (
                s_idx == 2
                and valid_len
                and any(
                    f is not None and len(f.tail) == 5 and int(sc.tail) < int(f.tail)
                    for f in (front_tr, front_bl)
                )
            )
            if (not valid_len) or (sc.score < 0.70) or (not in_stk) or disagrees or back_invalid:
                b = sc.box
                ox0 = int(round((b.x0 - 4) * inv_scale))
                oy0 = int(round((b.y0 - 2) * inv_scale))
                ox1 = int(round((b.x1 + 4) * inv_scale))
                oy1 = int(round((b.y1 + 2) * inv_scale))
                crop = _prepare_sharp_crop(orig_bgr, ox0, oy0, ox1, oy1, basis=basis)
                if crop is not None:
                    crop_jobs.append((c_idx, s_idx, b, crop))

        def _add_card_probe(slot_i: int, du_c: float, dv_c: float, half_w_u: float, half_h_v: float) -> None:
            px = card["cx"] + du_c * wc * ux + dv_c * hc * vx
            py = card["cy"] + du_c * wc * uy + dv_c * hc * vy
            hw = half_w_u * wc * inv_scale
            hh = half_h_v * hc * inv_scale
            cx_o, cy_o = px * inv_scale, py * inv_scale
            sx0 = max(0, int(round(cx_o - hw)))
            sx1 = min(orig_w, int(round(cx_o + hw)))
            sy0 = max(0, int(round(cy_o - hh)))
            sy1 = min(orig_h, int(round(cy_o + hh)))
            crop = _prepare_sharp_crop(orig_bgr, sx0, sy0, sx1, sy1, basis=basis)
            if crop is not None:
                synth_box = _OcrBox(
                    x0=sx0 * scale_to_inf,
                    y0=sy0 * scale_to_inf,
                    x1=sx1 * scale_to_inf,
                    y1=sy1 * scale_to_inf,
                    text="",
                    score=0.0,
                    img_w=int(orig_w * scale_to_inf),
                    img_h=int(orig_h * scale_to_inf),
                )
                crop_jobs.append((c_idx, slot_i, synth_box, crop))

        # Probe missing front_tr using local rotated card geometry
        if front_tr is None:
            _add_card_probe(0, du_c=0.38, dv_c=-0.12, half_w_u=0.28, half_h_v=0.12)

        # Probe missing Back strip directly above front_tr (or card header) along -v_hat
        if back_last is None:
            if front_tr is not None:
                fb = front_tr.box
                bh = fb.h
                for step_mult in (1.45, 2.30):
                    shift_x = -vx * bh * step_mult
                    shift_y = -vy * bh * step_mult
                    sx0 = max(0, int(round((fb.x0 + shift_x - 10) * inv_scale)))
                    sx1 = min(orig_w, int(round((fb.x1 + shift_x + 10) * inv_scale)))
                    sy0 = max(0, int(round((fb.y0 + shift_y - 3) * inv_scale)))
                    sy1 = min(orig_h, int(round((fb.y1 + shift_y + 3) * inv_scale)))
                    if sy1 < int(round(fb.y0 * inv_scale)):
                        crop = _prepare_sharp_crop(orig_bgr, sx0, sy0, sx1, sy1, basis=basis)
                        if crop is not None:
                            synth_box = _OcrBox(
                                x0=sx0 * scale_to_inf,
                                y0=sy0 * scale_to_inf,
                                x1=sx1 * scale_to_inf,
                                y1=sy1 * scale_to_inf,
                                text="",
                                score=0.0,
                                img_w=fb.img_w,
                                img_h=fb.img_h,
                            )
                            crop_jobs.append((c_idx, 2, synth_box, crop))
            else:
                _add_card_probe(2, du_c=0.38, dv_c=-0.48, half_w_u=0.28, half_h_v=0.12)

    if not crop_jobs:
        return

    engine = _get_ocr_engine()
    try:
        rec_results, _ = engine.text_recognizer([job[3] for job in crop_jobs])
    except Exception as exc:
        logger.debug("Batch crop recognition skipped: %s", exc)
        return

    role_names = ("front_tr", "front_bl", "back")
    for (c_idx, s_idx, ref_box, _crop), rec in zip(crop_jobs, rec_results):
        if not rec or len(rec) < 2:
            continue
        raw_text = str(rec[0] or "").strip()
        rec_score = float(rec[1] or 0.0)
        if not raw_text or _is_date_or_non_serial(raw_text):
            continue
        ext = _extract_serial_from_string(_clean_text_for_serial(raw_text))
        if not ext:
            continue
        prefix, alts, tail = ext
        cand_box = _OcrBox(
            x0=ref_box.x0,
            y0=ref_box.y0,
            x1=ref_box.x1,
            y1=ref_box.y1,
            text=raw_text,
            score=max(rec_score, 0.75),
            img_w=ref_box.img_w,
            img_h=ref_box.img_h,
        )
        new_cand = _SerialCandidate(
            box=cand_box,
            raw_cleaned=f"{prefix}{tail}",
            prefix=prefix,
            alt_prefixes=alts,
            tail=tail,
            score=cand_box.score,
            repaired_from=ref_box.text,
            repair_note=f"Native crop re-OCR -> {prefix}{tail}",
        )
        trio = slots_per_card[c_idx]
        if s_idx == 0:
            peers = [trio[1]] if trio[1] is not None else []
        elif s_idx == 1:
            peers = [trio[0]] if trio[0] is not None else []
        else:
            peers = [p for p in (trio[0], trio[1]) if p is not None]
        repaired_new = _repair_serial(new_cand, peers, stock_by_prefix, role=role_names[s_idx])

        # Enforce same-pack prefix guard for probed Back strips
        if s_idx == 2 and trio[0] is not None:
            ref_p = trio[0].prefix
            if not _prefixes_similar(repaired_new.prefix, ref_p) and repaired_new.prefix[:2] != ref_p[:2]:
                continue

        cur = trio[s_idx]
        if cur is None:
            if len(repaired_new.tail) == 5 and (
                not stock_by_prefix or _stock_contains(stock_by_prefix, repaired_new.prefix, int(repaired_new.tail))
            ):
                if s_idx == 2 and trio[0] is not None and len(trio[0].tail) == 5:
                    if int(repaired_new.tail) < int(trio[0].tail):
                        continue
                trio[s_idx] = repaired_new
            continue

        cur_stk = len(cur.tail) == 5 and (
            not stock_by_prefix or bool(_stock_contains(stock_by_prefix, cur.prefix, int(cur.tail)))
        )
        new_stk = len(repaired_new.tail) == 5 and (
            not stock_by_prefix or bool(_stock_contains(stock_by_prefix, repaired_new.prefix, int(repaired_new.tail)))
        )
        if (new_stk and not cur_stk) or (
            len(repaired_new.tail) == 5
            and len(cur.tail) != 5
            and (not stock_by_prefix or new_stk)
        ):
            trio[s_idx] = repaired_new


def _reconcile_card_slots(
    front_tr: _SerialCandidate | None,
    front_bl: _SerialCandidate | None,
    back_last: _SerialCandidate | None,
    stock_by_prefix: dict[str, list[dict[str, Any]]],
) -> tuple[_SerialCandidate | None, _SerialCandidate | None, _SerialCandidate | None]:
    """Run final 2-pass peer + stock repair and align disagreeing front prints when verified."""
    for _pass in range(2):
        if front_tr:
            front_tr = _repair_serial(front_tr, [front_bl] if front_bl else [], stock_by_prefix, role="front_tr")
        if front_bl:
            front_bl = _repair_serial(front_bl, [front_tr] if front_tr else [], stock_by_prefix, role="front_bl")
        if back_last:
            back_last = _repair_serial(back_last, [s for s in (front_tr, front_bl) if s], stock_by_prefix, role="back")

    # Enforce cross-slot sanity when stock is loaded: reject a Back serial that is from a different item_code
    if back_last and (front_tr or front_bl) and stock_by_prefix:
        f_ref = front_tr or front_bl
        if f_ref and len(f_ref.tail) == 5 and len(back_last.tail) == 5:
            f_rows = _stock_contains(stock_by_prefix, f_ref.prefix, int(f_ref.tail))
            b_rows = _stock_contains(stock_by_prefix, back_last.prefix, int(back_last.tail))
            if f_rows and b_rows:
                f_codes = {str(r.get("item_code") or "") for r in f_rows}
                b_codes = {str(r.get("item_code") or "") for r in b_rows}
                if not (f_codes & b_codes):
                    back_last = None

    if front_tr and front_bl and front_tr.full != front_bl.full and stock_by_prefix:
        tr_ok = len(front_tr.tail) == 5 and bool(_stock_contains(stock_by_prefix, front_tr.prefix, int(front_tr.tail)))
        bl_ok = len(front_bl.tail) == 5 and bool(_stock_contains(stock_by_prefix, front_bl.prefix, int(front_bl.tail)))
        if tr_ok and not bl_ok:
            front_bl = _SerialCandidate(
                box=front_bl.box,
                raw_cleaned=front_bl.raw_cleaned,
                prefix=front_tr.prefix,
                alt_prefixes=[],
                tail=front_tr.tail,
                score=front_bl.score,
                repaired_from=front_bl.full,
                repair_note=f"Aligned to stock-verified TR ({front_tr.full})",
            )
        elif bl_ok and not tr_ok:
            front_tr = _SerialCandidate(
                box=front_tr.box,
                raw_cleaned=front_tr.raw_cleaned,
                prefix=front_bl.prefix,
                alt_prefixes=[],
                tail=front_bl.tail,
                score=front_tr.score,
                repaired_from=front_tr.full,
                repair_note=f"Aligned to stock-verified BL ({front_bl.full})",
            )
        elif tr_ok and bl_ok:
            # Both valid in stock yet disagree (e.g. heavy 8->5 deletion vs clean 5-digit raw read):
            # Prefer whichever needed fewer raw-digit edits from its clean raw string.
            tr_raw_digits = len(re.sub(r"[^0-9]", "", front_tr.raw_cleaned[3:]))
            bl_raw_digits = len(re.sub(r"[^0-9]", "", front_bl.raw_cleaned[3:]))
            tr_ed = abs(tr_raw_digits - 5) + (1 if front_tr.repaired_from else 0)
            bl_ed = abs(bl_raw_digits - 5) + (1 if front_bl.repaired_from else 0)
            if bl_ed < tr_ed:
                front_tr = _SerialCandidate(
                    box=front_tr.box,
                    raw_cleaned=front_tr.raw_cleaned,
                    prefix=front_bl.prefix,
                    alt_prefixes=[],
                    tail=front_bl.tail,
                    score=front_tr.score,
                    repaired_from=front_tr.full,
                    repair_note=f"Aligned to cleaner BL ({front_bl.full})",
                )
            elif tr_ed < bl_ed:
                front_bl = _SerialCandidate(
                    box=front_bl.box,
                    raw_cleaned=front_bl.raw_cleaned,
                    prefix=front_tr.prefix,
                    alt_prefixes=[],
                    tail=front_tr.tail,
                    score=front_bl.score,
                    repaired_from=front_bl.full,
                    repair_note=f"Aligned to cleaner TR ({front_tr.full})",
                )

    return front_tr, front_bl, back_last


def extract_blocks_local_ocr(
    img: Image.Image,
    active_draw_date: str = "",
    enhance_contrast: bool = True,
) -> tuple[RawExtractionResponse, str]:
    """Extract DEAR lottery ticket blocks offline using RapidOCR + 2D geometry + crop refinement."""
    inf_bgr, orig_bgr, scale_to_inf = _pil_to_bgr_pair(img, enhance_contrast=enhance_contrast)
    img_h, img_w = inf_bgr.shape[:2]

    boxes = _run_rapidocr(inf_bgr)
    serials = _find_serial_candidates(boxes)

    detected_dates: list[str] = []
    for b in boxes:
        dm = _DATE_TOKEN_RE.search(b.text)
        if dm:
            nd = normalize_draw_date(dm.group(1))
            if nd:
                detected_dates.append(nd)
    effective_date = normalize_draw_date(active_draw_date) if active_draw_date else ""
    if not effective_date and detected_dates:
        effective_date = max(set(detected_dates), key=detected_dates.count)

    stock_by_prefix = _build_stock_lookup(effective_date)
    cards = _cluster_cards_from_boxes(boxes, serials, img_w=img_w, img_h=img_h)

    if not cards:
        return (
            RawExtractionResponse(
                blocks=[],
                image_notes="Local RapidOCR could not detect DEAR ticket card anchors in the image.",
            ),
            LOCAL_MODEL_ID,
        )

    slots_per_card: list[list[Any]] = []
    for card in cards:
        ftr, fbl, blst = _split_front_and_back_serials(card)
        ftr, fbl, blst = _reconcile_card_slots(ftr, fbl, blst, stock_by_prefix)
        slots_per_card.append([ftr, fbl, blst])

    _refine_flagged_slots_with_batch_crops(
        slots_per_card=slots_per_card,
        cards=cards,
        orig_bgr=orig_bgr,
        scale_to_inf=scale_to_inf,
        stock_by_prefix=stock_by_prefix,
    )

    raw_blocks: list[RawLotteryBlock] = []
    block_num = 0
    for card, trio in zip(cards, slots_per_card):
        front_tr, front_bl, back_last = _reconcile_card_slots(
            trio[0], trio[1], trio[2], stock_by_prefix
        )
        # Drop phantom glass-table reflections that yielded zero valid serial numbers
        if front_tr is None and front_bl is None and back_last is None:
            continue
        block_num += 1

        card_date = effective_date
        card_time = ""
        card_text_joined = " ".join(b.text for b in card.get("all_boxes", []))
        dm = _DATE_TOKEN_RE.search(card_text_joined)
        if dm:
            nd = normalize_draw_date(dm.group(1))
            if nd:
                card_date = nd
        tm = _TIME_TOKEN_RE.search(card_text_joined)
        if tm:
            card_time = normalize_draw_time(tm.group(1))

        if not card_time and stock_by_prefix:
            ref = front_tr or front_bl or back_last
            if ref and len(ref.tail) == 5:
                hits = _stock_contains(stock_by_prefix, ref.prefix, int(ref.tail))
                if len(hits) == 1:
                    ic = str(hits[0].get("item_code") or "").upper()
                    if ic.startswith("M"):
                        card_time = "1.00 P.M."
                    elif ic.startswith("D"):
                        card_time = "6.00 P.M."
                    elif ic.startswith("E"):
                        card_time = "8.00 P.M."

        slot_boxes = [s.box for s in (front_tr, front_bl, back_last) if s]
        all_card_boxes = card.get("all_boxes", []) + card.get("anchors", []) + slot_boxes
        bx0 = min(b.x0 for b in all_card_boxes)
        bx1 = max(b.x1 for b in all_card_boxes)
        by0 = min(b.y0 for b in all_card_boxes)
        by1 = max(b.y1 for b in all_card_boxes)
        bbox = [
            max(0, min(1000, int(round(by0 * 1000.0 / max(1, img_h))))),
            max(0, min(1000, int(round(bx0 * 1000.0 / max(1, img_w))))),
            max(0, min(1000, int(round(by1 * 1000.0 / max(1, img_h))))),
            max(0, min(1000, int(round(bx1 * 1000.0 / max(1, img_w))))),
        ]

        notes_parts: list[str] = ["Offline RapidOCR"]
        for label, s in (("TR", front_tr), ("BL", front_bl), ("Back", back_last)):
            if s and s.repair_note:
                notes_parts.append(f"{label}: {s.repair_note}")

        front_ok = (
            front_tr is not None
            and front_bl is not None
            and len(front_tr.tail) == 5
            and front_tr.full == front_bl.full
            and not front_tr.ambiguous_repair
            and not front_bl.ambiguous_repair
        )
        back_ok = (
            back_last is not None
            and len(back_last.tail) == 5
            and not back_last.ambiguous_repair
            and (front_tr is None or int(back_last.tail) >= int(front_tr.tail))
        )
        stock_ok = True
        if stock_by_prefix and front_tr and len(front_tr.tail) == 5:
            stock_ok = bool(_stock_contains(stock_by_prefix, front_tr.prefix, int(front_tr.tail)))
            if back_last and len(back_last.tail) == 5:
                stock_ok = stock_ok and bool(
                    _stock_contains(stock_by_prefix, back_last.prefix, int(back_last.tail))
                )

        scores = [s.score for s in (front_tr, front_bl, back_last) if s]
        avg_score = sum(scores) / len(scores) if scores else 0.0
        if front_ok and back_ok and stock_ok and avg_score >= 0.65:
            conf = "high"
        elif scores:
            conf = "medium"
        else:
            conf = "low"

        raw_blocks.append(
            RawLotteryBlock(
                block_index=block_num,
                lottery_name="DEAR",
                draw_time=card_time,
                draw_date=card_date,
                draw_number="",
                mrp=7.0,
                front_top_right_raw=front_tr.full if front_tr else "",
                front_bottom_left_raw=front_bl.full if front_bl else "",
                front_phonetic_words=None,
                back_last_raw=back_last.full if back_last else "",
                back_phonetic_words=None,
                bbox=bbox,
                model_confidence=conf,
                notes="; ".join(notes_parts),
            )
        )

    return (
        RawExtractionResponse(
            blocks=raw_blocks,
            image_notes=f"Local RapidOCR detected {len(raw_blocks)} blocks from {len(boxes)} text regions.",
        ),
        LOCAL_MODEL_ID,
    )
