from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ItemRule:
    item_code: str
    draw_time: str
    to_offset: int
    multiplier: int
    label: str


def infer_draw_time_from_code(item_code: str) -> str:
    code = (item_code or "").strip().upper()
    if code.startswith("M"):
        return "1.00 P.M."
    if code.startswith("D"):
        return "6.00 P.M."
    if code.startswith("E"):
        return "8.00 P.M."
    return "Unknown"


def infer_code_prefix_from_draw_time(draw_time: Optional[str]) -> str:
    s = (draw_time or "").upper()
    if "1" in s and ("PM" in s or "P.M" in s):
        return "M"
    if "6" in s and ("PM" in s or "P.M" in s):
        return "D"
    if "8" in s and ("PM" in s or "P.M" in s):
        return "E"
    return ""


def get_item_rule(item_code: str, explicit_multiplier: Optional[int] = None) -> ItemRule:
    """
    Derive bundle adjustment (+4 for *5, +1 for *10, +0 for others) and ticket
    multiplier from an item code such as M5, E5, D5, M10, E10, M30, M501, M502, E504.
    """
    code = re.sub(r"\s+", "", (item_code or "").upper())
    draw_time = infer_draw_time_from_code(code)

    m = re.match(r"^[A-Z]+(\d+)$", code)
    suffix = m.group(1) if m else ""

    if suffix == "5":
        to_offset = 4
        mult = 5
        label = "5-Same (+4 end)"
    elif suffix == "10":
        to_offset = 1
        mult = 10
        label = "10-Same (+1 end)"
    elif suffix == "30":
        to_offset = 0
        mult = 30
        label = "30-Same (exact)"
    elif suffix == "501":
        to_offset = 0
        mult = 50
        label = "501 / 50-Pack (exact)"
    elif suffix == "502":
        to_offset = 0
        mult = 100
        label = "502 / 100-Pack (exact)"
    elif suffix == "504":
        to_offset = 0
        mult = 200
        label = "504 / 200-Pack (exact)"
    elif suffix.startswith("50") and len(suffix) == 3 and suffix[2].isdigit():
        # Generic 50x packs (e.g. 503 -> 150)
        to_offset = 0
        mult = 50 * int(suffix[2])
        label = f"{suffix} Pack (exact)"
    elif suffix.isdigit() and int(suffix) > 0:
        to_offset = 0
        mult = int(suffix)
        label = f"{mult}-Pack (exact)"
    else:
        to_offset = 0
        mult = 1
        label = "Single (exact)"

    if explicit_multiplier and explicit_multiplier > 0:
        mult = explicit_multiplier

    return ItemRule(
        item_code=code,
        draw_time=draw_time,
        to_offset=to_offset,
        multiplier=mult,
        label=label,
    )


def format_serial_num(num: int, width: int = 5) -> str:
    return str(num).zfill(width)


def subtract_intervals(
    base_intervals: list[tuple[int, int]],
    used_intervals: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """
    Subtract closed integer intervals [u_start, u_end] from [b_start, b_end].
    Returns sorted, merged remaining closed intervals.
    """
    if not base_intervals:
        return []

    # Merge base intervals first
    sorted_base = sorted(base_intervals)
    merged_base: list[tuple[int, int]] = []
    for s, e in sorted_base:
        if s > e:
            continue
        if not merged_base or s > merged_base[-1][1] + 1:
            merged_base.append((s, e))
        else:
            merged_base[-1] = (merged_base[-1][0], max(merged_base[-1][1], e))

    # Merge used intervals
    sorted_used = sorted((s, e) for s, e in used_intervals if s <= e)
    merged_used: list[tuple[int, int]] = []
    for s, e in sorted_used:
        if not merged_used or s > merged_used[-1][1] + 1:
            merged_used.append((s, e))
        else:
            merged_used[-1] = (merged_used[-1][0], max(merged_used[-1][1], e))

    remaining: list[tuple[int, int]] = []
    for bs, be in merged_base:
        cur = bs
        for us, ue in merged_used:
            if ue < cur:
                continue
            if us > be:
                break
            if us > cur:
                remaining.append((cur, min(be, us - 1)))
            cur = max(cur, ue + 1)
            if cur > be:
                break
        if cur <= be:
            remaining.append((cur, be))

    return remaining
