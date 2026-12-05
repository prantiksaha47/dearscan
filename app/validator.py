from __future__ import annotations

import re
from typing import Optional

from .item_rules import format_serial_num, get_item_rule
from .schemas import (
    ParseSummary,
    RawLotteryBlock,
    ValidatedLotteryBlock,
)
from .storage import match_block_to_stock

PHONETIC_TO_DIGIT = {
    "ZRO": "0",
    "ZERO": "0",
    "ONE": "1",
    "TWO": "2",
    "THR": "3",
    "THREE": "3",
    "FOR": "4",
    "FOUR": "4",
    "FVE": "5",
    "FIVE": "5",
    "FIV": "5",
    "SIX": "6",
    "SVN": "7",
    "SEV": "7",
    "SEVEN": "7",
    "EGT": "8",
    "EIGHT": "8",
    "NIN": "9",
    "NINE": "9",
}

DIGIT_OCR_FIX = str.maketrans({
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "|": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
})

LETTER_OCR_FIX = {
    "0": "D",
    "4": "A",
    "6": "G",
    "8": "B",
    "1": "J",
}


def decode_phonetic_words(raw: Optional[str]) -> str:
    """Convert phonetic micro-words like 'SIX NIN TWO FOR THR THR ZRO' into digits '6924330'."""
    if not raw:
        return ""
    tokens = re.findall(r"[A-Za-z]+", raw.upper())
    digits: list[str] = []
    for tok in tokens:
        if tok in PHONETIC_TO_DIGIT:
            digits.append(PHONETIC_TO_DIGIT[tok])
    return "".join(digits)


def parse_serial(raw: Optional[str]) -> tuple[Optional[str], Optional[str], list[str]]:
    """
    Parse a ticket serial into (prefix, 5-digit_number, repairs).
    Primary format: Nagaland DEAR '69G 24330' -> ('69G', '24330').
    Supports arbitrary prefix+digits fallback for other regional lottery formats.
    """
    if not raw:
        return None, None, []

    cleaned = re.sub(r"[^A-Za-z0-9]", "", raw.upper())
    repairs: list[str] = []

    if not cleaned:
        return None, None, []

    if len(cleaned) == 8:
        d_prefix = cleaned[:2]
        letter = cleaned[2]
        d_num = cleaned[3:]

        fixed_prefix = d_prefix.translate(DIGIT_OCR_FIX)
        if fixed_prefix != d_prefix:
            repairs.append(f"Normalized prefix digits '{d_prefix}' -> '{fixed_prefix}'")

        fixed_letter = letter
        if letter.isdigit() and letter in LETTER_OCR_FIX:
            fixed_letter = LETTER_OCR_FIX[letter]
            repairs.append(f"Normalized series letter '{letter}' -> '{fixed_letter}'")

        fixed_num = d_num.translate(DIGIT_OCR_FIX)
        if fixed_num != d_num:
            repairs.append(f"Normalized serial digits '{d_num}' -> '{fixed_num}'")

        if fixed_prefix.isdigit() and fixed_letter.isalpha() and fixed_num.isdigit():
            return f"{fixed_prefix}{fixed_letter}", fixed_num, repairs

    m = re.match(r"^([0-9]{1,3}[A-Z])([0-9A-Z]{4,7})$", cleaned)
    if m:
        p, n = m.group(1), m.group(2)
        n_fixed = n.translate(DIGIT_OCR_FIX)
        if n_fixed.isdigit():
            if n_fixed != n:
                repairs.append(f"Normalized serial digits '{n}' -> '{n_fixed}'")
            return p, n_fixed, repairs

    if cleaned.translate(DIGIT_OCR_FIX).isdigit() and len(cleaned) >= 4:
        fixed = cleaned.translate(DIGIT_OCR_FIX)
        return "", fixed, repairs

    return None, None, []


def normalize_draw_time(raw: Optional[str]) -> str:
    if not raw:
        return "Unknown"
    s = raw.upper().strip()
    if "1" in s and ("PM" in s or "P.M" in s):
        return "1.00 P.M."
    if "6" in s and ("PM" in s or "P.M" in s):
        return "6.00 P.M."
    if "8" in s and ("PM" in s or "P.M" in s):
        return "8.00 P.M."
    return raw.strip()


def normalize_draw_date(raw: Optional[str]) -> str:
    if not raw:
        return ""
    m = re.search(r"(\d{1,2})[-./](\d{1,2})[-./](\d{2,4})", raw.strip())
    if not m:
        return raw.strip()
    dd, mm, yyyy = m.group(1).zfill(2), m.group(2).zfill(2), m.group(3)
    if len(yyyy) == 2:
        yyyy = "20" + yyyy
    return f"{dd}-{mm}-{yyyy}"


def _check_phonetic_agreement(
    prefix: Optional[str],
    number: Optional[str],
    phonetic_raw: Optional[str],
) -> tuple[bool, Optional[str]]:
    p_digits = decode_phonetic_words(phonetic_raw)
    if not p_digits or not number:
        return True, None

    prefix_digits = re.sub(r"[^0-9]", "", prefix or "")
    full_digits = prefix_digits + number

    if len(p_digits) == len(full_digits):
        if p_digits != full_digits:
            return False, f"Digits '{full_digits}' differ from phonetic code '{p_digits}'"
        return True, None

    if len(p_digits) == len(number):
        if p_digits != number:
            return False, f"Number '{number}' differs from phonetic code '{p_digits}'"
        return True, None

    return True, None


def validate_block(raw: RawLotteryBlock, crop_verified: bool = False) -> ValidatedLotteryBlock:
    """Validate and enrich a single extracted lottery block using domain invariants."""
    issues: list[str] = []
    repairs: list[str] = []

    top_p, top_n, top_repairs = parse_serial(raw.front_top_right_raw)
    bot_p, bot_n, bot_repairs = parse_serial(raw.front_bottom_left_raw)
    repairs.extend(top_repairs)
    repairs.extend(bot_repairs)

    front_top_str = f"{top_p} {top_n}".strip() if top_n else raw.front_top_right_raw
    front_bot_str = f"{bot_p} {bot_n}".strip() if bot_n else raw.front_bottom_left_raw

    from_prefix: Optional[str] = None
    from_number: Optional[str] = None

    if top_n and bot_n:
        if top_p == bot_p and top_n == bot_n:
            from_prefix, from_number = top_p, top_n
        else:
            top_ok, _ = _check_phonetic_agreement(top_p, top_n, raw.front_phonetic_words)
            bot_ok, _ = _check_phonetic_agreement(bot_p, bot_n, raw.front_phonetic_words)
            p_digits = decode_phonetic_words(raw.front_phonetic_words)
            if p_digits and top_ok and not bot_ok:
                from_prefix, from_number = top_p, top_n
                repairs.append(
                    f"Resolved front mismatch ({front_top_str} vs {front_bot_str}) using phonetic code -> {front_top_str}"
                )
            elif p_digits and bot_ok and not top_ok:
                from_prefix, from_number = bot_p, bot_n
                repairs.append(
                    f"Resolved front mismatch ({front_top_str} vs {front_bot_str}) using phonetic code -> {front_bot_str}"
                )
            else:
                from_prefix, from_number = top_p, top_n
                issues.append(
                    f"Front dual-print mismatch: top-right '{front_top_str}' vs bottom-left '{front_bot_str}'"
                )
    elif top_n:
        from_prefix, from_number = top_p, top_n
    elif bot_n:
        from_prefix, from_number = bot_p, bot_n
    else:
        issues.append("Could not parse front ticket number")

    if from_number:
        ok, msg = _check_phonetic_agreement(from_prefix, from_number, raw.front_phonetic_words)
        if not ok and msg:
            issues.append(f"Front {msg}")

    back_p, back_n, back_repairs = parse_serial(raw.back_last_raw)
    repairs.extend(back_repairs)
    back_str = f"{back_p} {back_n}".strip() if back_n else raw.back_last_raw

    to_prefix = back_p
    visible_to_number = back_n

    if visible_to_number:
        ok_b, msg_b = _check_phonetic_agreement(to_prefix, visible_to_number, raw.back_phonetic_words)
        if not ok_b and msg_b:
            issues.append(f"Back {msg_b}")
    else:
        if raw.back_last_raw:
            issues.append(f"Could not parse back ticket number '{raw.back_last_raw}'")
        else:
            issues.append("Back (last) ticket number not visible or missing")

    if from_prefix and to_prefix and from_prefix != to_prefix:
        issues.append(f"Prefix mismatch within block: front '{from_prefix}' vs back '{to_prefix}'")

    unique_nos = 0
    mrp = float(raw.mrp) if raw.mrp and raw.mrp > 0 else 7.0

    if from_number and visible_to_number:
        if len(from_number) != len(visible_to_number):
            issues.append(f"Digit length mismatch: '{from_number}' vs '{visible_to_number}'")
        else:
            f_int = int(from_number)
            t_int = int(visible_to_number)
            if t_int < f_int:
                issues.append(f"Invalid range: end '{visible_to_number}' < start '{from_number}'")
            else:
                unique_nos = t_int - f_int + 1
                if unique_nos > 150:
                    issues.append(
                        f"Large range ({unique_nos} unique nos): verify leading digits of {from_number}..{visible_to_number}"
                    )
    elif from_number and not raw.back_last_raw:
        unique_nos = 0
        visible_to_number = ""
        to_prefix = from_prefix

    if raw.model_confidence == "low":
        issues.append("Model reported low visual clarity on this block")
    elif raw.model_confidence == "medium" and not issues:
        issues.append("Model reported medium clarity — quick check advised")

    if not from_number:
        status = "error"
        confidence_score = 0.25
    elif issues:
        status = "needs_review"
        confidence_score = 0.72 if len(issues) == 1 else 0.55
    elif repairs:
        status = "repaired"
        confidence_score = 0.97
    else:
        status = "verified"
        confidence_score = 0.995 if (top_n and bot_n and visible_to_number) else 0.97

    prefix = from_prefix or to_prefix or ""
    to_number = visible_to_number or ""
    from_full = f"{prefix} {from_number}".strip() if from_number else ""
    to_full = f"{to_prefix or prefix} {to_number}".strip() if to_number else ""

    return ValidatedLotteryBlock(
        block_index=raw.block_index,
        lottery_name=(raw.lottery_name or "DEAR").strip().upper(),
        draw_time=normalize_draw_time(raw.draw_time),
        draw_date=normalize_draw_date(raw.draw_date),
        draw_number=(raw.draw_number or "").strip().upper(),
        mrp=mrp,
        item_code="",
        prefix=prefix,
        from_number=from_number or "",
        visible_to_number=visible_to_number or "",
        to_number=to_number,
        to_offset=0,
        multiplier=1,
        from_full=from_full,
        to_full=to_full,
        unique_nos=unique_nos,
        ticket_count=unique_nos,
        total_amount=round(unique_nos * mrp, 2),
        front_top_right=front_top_str,
        front_bottom_left=front_bot_str,
        back_last=back_str,
        status=status,
        confidence_score=confidence_score,
        stock_status="no_stock_loaded",
        stock_message="",
        issues=issues,
        repairs=repairs,
        crop_verified=crop_verified,
        bbox=raw.bbox,
    )


def apply_stock_matching(
    blocks: list[ValidatedLotteryBlock],
    active_draw_date: str = "",
    preserve_explicit_item_code: bool = False,
) -> None:
    """
    Match each block against imported purchase stock (for active_draw_date or block's draw_date),
    assign its Item Code, apply bundle end-number offset (+4 for 5-same, +1 for 10-same),
    compute unique_nos & qty, and flag any out-of-stock or duplicate-despatch overlaps.
    Respects manual overrides (manual_to, manual_qty, manual_approved).
    """
    for b in blocks:
        target_date = normalize_draw_date(active_draw_date) or b.draw_date or "ACTIVE"
        from_int = int(b.from_number) if b.from_number.isdigit() else None
        vis_str = b.visible_to_number or ""
        vis_int = int(vis_str) if vis_str.isdigit() else None
        to_str = b.to_number or ""
        to_int_existing = int(to_str) if to_str.isdigit() else None
        width = max(len(b.from_number), len(vis_str), len(to_str), 5)

        rule_hint = get_item_rule(b.item_code) if (preserve_explicit_item_code and b.item_code) else None
        is_single_default_candidate = (
            vis_int is None
            and from_int is not None
            and not b.manual_to
            and (rule_hint is None or rule_hint.to_offset == 0)
        )
        effective_vis_for_stock = (
            to_int_existing
            if (b.manual_to and to_int_existing is not None)
            else (vis_int if vis_int is not None else (from_int if is_single_default_candidate else None))
        )
        explicit_code = b.item_code if (preserve_explicit_item_code and b.item_code) else None
        match = match_block_to_stock(
            draw_date=target_date,
            group_prefix=b.prefix,
            from_num=from_int,
            visible_to_num=effective_vis_for_stock,
            draw_time=b.draw_time,
            explicit_item_code=explicit_code,
        )

        if not (preserve_explicit_item_code and b.item_code):
            b.item_code = match["item_code"]
        rule = get_item_rule(b.item_code) if b.item_code else get_item_rule("")
        b.to_offset = int(match["to_offset"] if not (preserve_explicit_item_code and b.item_code) else rule.to_offset)
        b.multiplier = int(match["multiplier"] if not (preserve_explicit_item_code and b.item_code) else rule.multiplier)
        b.stock_status = match["stock_status"]
        b.stock_message = match["stock_message"]

        # Remove old auto-generated stock/bundle issues before re-applying
        b.issues = [
            i for i in b.issues
            if not i.startswith("Stock:") and not i.startswith("Bundle:") and not i.startswith("Back number")
        ]

        same_kind = "5-same" if b.to_offset == 4 else ("10-same" if b.to_offset == 1 else "")

        if b.manual_to and to_int_existing is not None:
            true_to_int: Optional[int] = to_int_existing
            b.to_number = format_serial_num(true_to_int, width)
            b.to_full = f"{b.prefix} {b.to_number}".strip()
        elif same_kind and (not vis_str or vis_int is None) and not b.manual_approved:
            true_to_int = None
            b.to_number = ""
            b.to_full = ""
            b.unique_nos = 0
            if not b.manual_qty:
                b.ticket_count = 0
                b.total_amount = 0.0
            b.issues.append(
                f"Back number not visible for {same_kind} ({b.item_code}) — check ticket and enter Visible To"
            )
            b.status = "needs_review"
            b.confidence_score = min(b.confidence_score, 0.50)
        elif not same_kind and (not vis_str or vis_int is None) and from_int is not None:
            # 30, 50, 100, 200-same (and other exact-end types): default To = From and flag for quick verification
            true_to_int = from_int
            b.to_number = format_serial_num(true_to_int, width)
            b.to_full = f"{b.prefix} {b.to_number}".strip()
            if not b.manual_approved:
                b.issues = [
                    i for i in b.issues
                    if "Back (last) ticket number not visible" not in i
                ]
                pack_label = f"{b.multiplier}-same" if b.multiplier >= 30 else (b.item_code or "ticket")
                b.issues.append(
                    f"Back number not detected for {pack_label} ({b.item_code or 'exact'}) — defaulted To = From ({b.from_number})"
                )
                b.status = "needs_review"
                b.confidence_score = min(b.confidence_score, 0.70)
        elif vis_int is not None:
            true_to_int = vis_int + b.to_offset
            b.to_number = format_serial_num(true_to_int, width)
            b.to_full = f"{b.prefix} {b.to_number}".strip()

            if not b.manual_approved:
                if same_kind and not preserve_explicit_item_code and from_int is not None and vis_int == from_int:
                    b.issues.append(
                        f"Back number equals Front ({vis_str}) for {same_kind} ({b.item_code}) — verify back ticket isn't hidden"
                    )
                    b.status = "needs_review"
                    b.confidence_score = min(b.confidence_score, 0.65)

                if b.to_offset == 4 and vis_int % 5 != 0:
                    b.issues.append(
                        f"Bundle: 5-same visible end '{vis_str}' usually ends in 0 or 5 (adjusted +4 -> {b.to_number})"
                    )
                    if b.status == "verified":
                        b.status = "needs_review"
                        b.confidence_score = min(b.confidence_score, 0.75)
                elif b.to_offset == 1 and vis_int % 2 != 0:
                    b.issues.append(
                        f"Bundle: 10-same visible end '{vis_str}' is usually even (adjusted +1 -> {b.to_number})"
                    )
                    if b.status == "verified":
                        b.status = "needs_review"
                        b.confidence_score = min(b.confidence_score, 0.75)
        else:
            true_to_int = to_int_existing

        if true_to_int is not None and from_int is not None:
            if true_to_int >= from_int:
                b.unique_nos = true_to_int - from_int + 1
                if not b.manual_qty:
                    b.ticket_count = b.unique_nos * b.multiplier
                b.total_amount = round(b.ticket_count * b.mrp, 2)
            else:
                b.unique_nos = 0
                if not b.manual_qty:
                    b.ticket_count = 0
                    b.total_amount = 0.0
                b.status = "needs_review"
                b.issues.append(f"Invalid range: True To '{b.to_number}' < From '{b.from_number}'")

        if b.stock_status in ("out_of_stock", "overlap") and not b.manual_approved:
            b.issues.append(f"Stock: {b.stock_message}")
            if b.status == "verified":
                b.status = "needs_review"
                b.confidence_score = min(b.confidence_score, 0.75)

        if b.manual_approved:
            b.issues = []
            b.status = "verified"
            b.confidence_score = 1.0

        if b.item_code and b.stock_status == "no_stock_loaded":
            rule = get_item_rule(b.item_code)
            if rule.draw_time != "Unknown" and b.draw_time == "Unknown":
                b.draw_time = rule.draw_time


def cross_check_image_blocks(blocks: list[ValidatedLotteryBlock]) -> list[str]:
    warnings: list[str] = []
    dates = [b.draw_date for b in blocks if b.draw_date]
    if len(dates) >= 3:
        majority_date = max(set(dates), key=dates.count)
        if dates.count(majority_date) >= len(dates) - 1:
            for b in blocks:
                if b.draw_date and b.draw_date != majority_date:
                    b.issues.append(f"Draw date '{b.draw_date}' differs from majority '{majority_date}'")
                    if b.status == "verified":
                        b.status = "needs_review"
                        b.confidence_score = min(b.confidence_score, 0.80)
                    warnings.append(
                        f"Block #{b.block_index} has outlier draw date {b.draw_date} (others: {majority_date})"
                    )
    return warnings


def build_summary(blocks: list[ValidatedLotteryBlock]) -> ParseSummary:
    by_draw: dict[str, dict[str, float | int]] = {}
    for b in blocks:
        dt = b.draw_time or "Unknown"
        if dt not in by_draw:
            by_draw[dt] = {"blocks": 0, "unique_nos": 0, "tickets": 0, "amount": 0.0}
        by_draw[dt]["blocks"] += 1
        by_draw[dt]["unique_nos"] += b.unique_nos
        by_draw[dt]["tickets"] += b.ticket_count
        by_draw[dt]["amount"] = round(float(by_draw[dt]["amount"]) + b.total_amount, 2)

    verified = sum(1 for b in blocks if b.status in ("verified", "repaired"))
    needs_review = sum(1 for b in blocks if b.status in ("needs_review", "error"))
    matched = sum(1 for b in blocks if b.stock_status == "matched")
    flagged = sum(1 for b in blocks if b.stock_status in ("out_of_stock", "overlap"))

    return ParseSummary(
        total_blocks=len(blocks),
        verified_blocks=verified,
        needs_review_blocks=needs_review,
        stock_matched_blocks=matched,
        stock_flagged_blocks=flagged,
        total_unique_nos=sum(b.unique_nos for b in blocks),
        total_tickets=sum(b.ticket_count for b in blocks),
        total_amount=round(sum(b.total_amount for b in blocks), 2),
        by_draw_time=by_draw,
    )
