from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from .item_rules import format_serial_num, get_item_rule, infer_code_prefix_from_draw_time, subtract_intervals

if os.getenv("DEARSCAN_DB_PATH"):
    DB_PATH = Path(os.getenv("DEARSCAN_DB_PATH", ""))
elif os.getenv("VERCEL"):
    # Vercel serverless /var/task is read-only; /tmp is writable
    DB_PATH = Path("/tmp/dearscan.db")
else:
    DB_PATH = Path(__file__).resolve().parent.parent / "data" / "dearscan.db"


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sellers (
                seller_code TEXT PRIMARY KEY,
                stockist_name TEXT NOT NULL,
                sort_order INTEGER NOT NULL DEFAULT 100
            );

            CREATE TABLE IF NOT EXISTS purchase_stock (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                draw_date TEXT NOT NULL,
                item_code TEXT NOT NULL,
                group_prefix TEXT NOT NULL,
                from_num INTEGER NOT NULL,
                to_num INTEGER NOT NULL,
                num_width INTEGER NOT NULL DEFAULT 5,
                qty INTEGER NOT NULL,
                multiplier INTEGER NOT NULL,
                to_offset INTEGER NOT NULL DEFAULT 0,
                source_file TEXT DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_purchase_date_group
            ON purchase_stock (draw_date, group_prefix);

            CREATE TABLE IF NOT EXISTS despatches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                draw_date TEXT NOT NULL,
                seller_code TEXT NOT NULL,
                item_code TEXT NOT NULL,
                group_prefix TEXT NOT NULL,
                from_num INTEGER NOT NULL,
                visible_to_num INTEGER NOT NULL,
                to_num INTEGER NOT NULL,
                num_width INTEGER NOT NULL DEFAULT 5,
                unique_nos INTEGER NOT NULL,
                qty INTEGER NOT NULL,
                draw_time TEXT DEFAULT '',
                status TEXT DEFAULT 'verified',
                notes TEXT DEFAULT '',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE INDEX IF NOT EXISTS idx_despatch_date_seller
            ON despatches (draw_date, seller_code);
            """
        )


init_db()


# ---------------- Sellers ----------------

def list_sellers() -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT seller_code, stockist_name, sort_order FROM sellers ORDER BY sort_order ASC, seller_code ASC"
        ).fetchall()
        return [dict(r) for r in rows]


def upsert_seller(seller_code: str, stockist_name: str, sort_order: Optional[int] = None) -> dict[str, Any]:
    code = seller_code.strip().upper()
    name = stockist_name.strip().upper()
    if not code:
        raise ValueError("Seller code is required")
    if not name:
        name = code
    elif not name.startswith(code + " ") and name != code:
        # Keep user's exact name, or allow clean display
        pass

    with _connect() as conn:
        if sort_order is None:
            cur = conn.execute("SELECT sort_order FROM sellers WHERE seller_code = ?", (code,)).fetchone()
            if cur:
                sort_order = int(cur["sort_order"])
            else:
                mx = conn.execute("SELECT COALESCE(MAX(sort_order), 0) FROM sellers").fetchone()[0]
                sort_order = int(mx) + 10
        conn.execute(
            """
            INSERT INTO sellers (seller_code, stockist_name, sort_order)
            VALUES (?, ?, ?)
            ON CONFLICT(seller_code) DO UPDATE SET
                stockist_name = excluded.stockist_name,
                sort_order = excluded.sort_order
            """,
            (code, name, sort_order),
        )
        conn.commit()
    return {"seller_code": code, "stockist_name": name, "sort_order": sort_order}


def bulk_upsert_sellers(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    saved = []
    for idx, it in enumerate(items, start=1):
        saved.append(
            upsert_seller(
                it["seller_code"],
                it.get("stockist_name") or it["seller_code"],
                sort_order=it.get("sort_order") or idx * 10,
            )
        )
    return saved


def delete_seller(seller_code: str) -> None:
    code = seller_code.strip().upper()
    with _connect() as conn:
        conn.execute("DELETE FROM sellers WHERE seller_code = ?", (code,))
        conn.commit()


# ---------------- Purchase Stock ----------------

def replace_purchase_stock(
    draw_date: str,
    rows: list[dict[str, Any]],
    source_file: str = "",
    append: bool = False,
) -> int:
    with _connect() as conn:
        if not append:
            conn.execute("DELETE FROM purchase_stock WHERE draw_date = ?", (draw_date,))
        for r in rows:
            rule = get_item_rule(r["item_code"], r.get("multiplier"))
            f_num = int(r["from_num"])
            t_num = int(r["to_num"])
            width = int(r.get("num_width") or 5)
            unique_nos = max(0, t_num - f_num + 1)
            qty = int(r.get("qty") or (unique_nos * rule.multiplier))
            # If CSV provides Qty and unique_nos > 0, infer exact multiplier if consistent
            if unique_nos > 0 and qty > 0 and qty % unique_nos == 0:
                inferred_mult = qty // unique_nos
                rule = get_item_rule(r["item_code"], explicit_multiplier=inferred_mult)
            conn.execute(
                """
                INSERT INTO purchase_stock
                (draw_date, item_code, group_prefix, from_num, to_num, num_width, qty, multiplier, to_offset, source_file)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    draw_date,
                    rule.item_code,
                    r["group_prefix"].strip().upper(),
                    f_num,
                    t_num,
                    width,
                    qty,
                    rule.multiplier,
                    rule.to_offset,
                    source_file,
                ),
            )
        conn.commit()
    return len(rows)


def list_purchase_dates() -> list[str]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT DISTINCT draw_date FROM purchase_stock UNION SELECT DISTINCT draw_date FROM despatches ORDER BY draw_date DESC"
        ).fetchall()
        return [r[0] for r in rows if r[0]]


def list_dates_summary() -> list[dict[str, Any]]:
    from datetime import datetime

    dates = list_purchase_dates()
    items: list[dict[str, Any]] = []
    with _connect() as conn:
        for dt in dates:
            s_qty = conn.execute(
                "SELECT COALESCE(SUM(qty), 0) FROM purchase_stock WHERE draw_date = ?", (dt,)
            ).fetchone()[0]
            d_qty = conn.execute(
                "SELECT COALESCE(SUM(qty), 0) FROM despatches WHERE draw_date = ?", (dt,)
            ).fetchone()[0]
            try:
                parsed = datetime.strptime(dt, "%d-%m-%Y")
                sort_key = parsed.strftime("%Y-%m-%d")
                day_short = parsed.strftime("%a")
                day_full = parsed.strftime("%A")
            except ValueError:
                sort_key = dt
                day_short = ""
                day_full = ""
            items.append({
                "draw_date": dt,
                "day_short": day_short,
                "day_full": day_full,
                "stock_qty": int(s_qty),
                "dispatched_qty": int(d_qty),
                "remaining_qty": max(0, int(s_qty) - int(d_qty)),
                "_sort": sort_key,
            })
    items.sort(key=lambda x: x["_sort"])
    for it in items:
        it.pop("_sort", None)
    return items


def list_purchase_stock(draw_date: str) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM purchase_stock WHERE draw_date = ? ORDER BY id ASC",
            (draw_date,),
        ).fetchall()
        return [dict(r) for r in rows]


def clear_purchase_stock(draw_date: str) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM purchase_stock WHERE draw_date = ?", (draw_date,))
        conn.commit()


def clear_day_data(draw_date: str) -> None:
    """Clear imported purchase stock and saved despatches for a day without touching sellers."""
    with _connect() as conn:
        conn.execute("DELETE FROM purchase_stock WHERE draw_date = ?", (draw_date,))
        conn.execute("DELETE FROM despatches WHERE draw_date = ?", (draw_date,))
        conn.commit()


# ---------------- Stock Matching & Validation ----------------

def match_block_to_stock(
    draw_date: str,
    group_prefix: str,
    from_num: Optional[int],
    visible_to_num: Optional[int],
    draw_time: Optional[str] = None,
    explicit_item_code: Optional[str] = None,
) -> dict[str, Any]:
    """
    Match a parsed lottery block against imported purchase_stock for `draw_date`
    and check for overlaps against already-saved despatches.
    """
    prefix = (group_prefix or "").strip().upper()
    stock_rows = list_purchase_stock(draw_date) if draw_date else []

    if not stock_rows and draw_date:
        # Also allow matching against "ACTIVE" stock if user imported without a date
        stock_rows = list_purchase_stock("ACTIVE")
        effective_date = "ACTIVE" if stock_rows else draw_date
    else:
        effective_date = draw_date

    # Filter matching prefix
    prefix_matches = [r for r in stock_rows if r["group_prefix"] == prefix]
    time_letter = infer_code_prefix_from_draw_time(draw_time)

    chosen_stock: Optional[dict[str, Any]] = None
    if explicit_item_code:
        ec = explicit_item_code.strip().upper()
        for r in prefix_matches:
            if r["item_code"] == ec and from_num is not None and r["from_num"] <= from_num <= r["to_num"]:
                chosen_stock = r
                break

    if not chosen_stock and from_num is not None:
        # Prefer stock rows whose item_code matches draw_time (M/D/E)
        ordered = sorted(
            prefix_matches,
            key=lambda r: (0 if (time_letter and r["item_code"].startswith(time_letter)) else 1, r["id"]),
        )
        for r in ordered:
            if r["from_num"] <= from_num <= r["to_num"]:
                chosen_stock = r
                break

    if chosen_stock:
        item_code = chosen_stock["item_code"]
        rule = get_item_rule(item_code, chosen_stock["multiplier"])
        true_to = (visible_to_num + rule.to_offset) if visible_to_num is not None else None
        in_range = true_to is not None and (chosen_stock["from_num"] <= true_to <= chosen_stock["to_num"])

        overlaps = find_despatch_overlaps(
            draw_date=draw_date,
            item_code=item_code,
            group_prefix=prefix,
            from_num=from_num,
            to_num=true_to,
        )
        if overlaps:
            ov = overlaps[0]
            return {
                "item_code": item_code,
                "to_offset": rule.to_offset,
                "multiplier": rule.multiplier,
                "true_to_num": true_to,
                "stock_status": "overlap",
                "stock_message": (
                    f"Overlaps Seller {ov['seller_code']} ({ov['item_code']} {ov['group_prefix']} "
                    f"{format_serial_num(ov['from_num'], ov['num_width'])}-{format_serial_num(ov['to_num'], ov['num_width'])})"
                ),
                "matched_stock_id": chosen_stock["id"],
            }

        if not in_range and true_to is not None:
            return {
                "item_code": item_code,
                "to_offset": rule.to_offset,
                "multiplier": rule.multiplier,
                "true_to_num": true_to,
                "stock_status": "out_of_stock",
                "stock_message": (
                    f"Adjusted end {format_serial_num(true_to, chosen_stock['num_width'])} exceeds stock "
                    f"{format_serial_num(chosen_stock['from_num'], chosen_stock['num_width'])}-"
                    f"{format_serial_num(chosen_stock['to_num'], chosen_stock['num_width'])}"
                ),
                "matched_stock_id": chosen_stock["id"],
            }

        return {
            "item_code": item_code,
            "to_offset": rule.to_offset,
            "multiplier": rule.multiplier,
            "true_to_num": true_to,
            "stock_status": "matched",
            "stock_message": (
                f"Stock {item_code} ({format_serial_num(chosen_stock['from_num'], chosen_stock['num_width'])}-"
                f"{format_serial_num(chosen_stock['to_num'], chosen_stock['num_width'])})"
            ),
            "matched_stock_id": chosen_stock["id"],
        }

    # No stock match found
    fallback_code = (explicit_item_code or "").strip().upper()
    if not fallback_code and prefix_matches:
        fallback_code = prefix_matches[0]["item_code"]
    rule = get_item_rule(fallback_code) if fallback_code else get_item_rule(f"{time_letter}1" if time_letter else "")
    true_to = (visible_to_num + rule.to_offset) if (visible_to_num is not None) else None

    if not stock_rows:
        return {
            "item_code": fallback_code,
            "to_offset": rule.to_offset,
            "multiplier": rule.multiplier,
            "true_to_num": true_to,
            "stock_status": "no_stock_loaded",
            "stock_message": f"No purchase stock imported for {effective_date or 'this date'}",
            "matched_stock_id": None,
        }

    return {
        "item_code": fallback_code,
        "to_offset": rule.to_offset,
        "multiplier": rule.multiplier,
        "true_to_num": true_to,
        "stock_status": "out_of_stock",
        "stock_message": f"{prefix} {from_num or ''} not found in purchase stock for {effective_date}",
        "matched_stock_id": None,
    }


# ---------------- Despatches & Sweep ----------------

def find_despatch_overlaps(
    draw_date: str,
    item_code: str,
    group_prefix: str,
    from_num: Optional[int],
    to_num: Optional[int],
    exclude_id: Optional[int] = None,
) -> list[dict[str, Any]]:
    if from_num is None or to_num is None:
        return []
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT * FROM despatches
            WHERE draw_date = ? AND group_prefix = ?
              AND (? = '' OR item_code = ?)
              AND from_num <= ? AND to_num >= ?
            """,
            (draw_date, group_prefix.upper(), item_code.upper(), item_code.upper(), to_num, from_num),
        ).fetchall()
        out = [dict(r) for r in rows]
        if exclude_id is not None:
            out = [r for r in out if r["id"] != exclude_id]
        return out


def list_despatches(draw_date: str, seller_code: Optional[str] = None) -> list[dict[str, Any]]:
    with _connect() as conn:
        if seller_code:
            rows = conn.execute(
                "SELECT * FROM despatches WHERE draw_date = ? AND seller_code = ? ORDER BY id ASC",
                (draw_date, seller_code.strip().upper()),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM despatches WHERE draw_date = ? ORDER BY id ASC",
                (draw_date,),
            ).fetchall()
        return [dict(r) for r in rows]


def save_despatch_lines(
    draw_date: str,
    seller_code: str,
    lines: list[dict[str, Any]],
) -> dict[str, Any]:
    sc = seller_code.strip().upper()
    if not sc:
        raise ValueError("Seller code is required")

    # Ensure seller exists in directory
    with _connect() as conn:
        exists = conn.execute("SELECT 1 FROM sellers WHERE seller_code = ?", (sc,)).fetchone()
    if not exists:
        upsert_seller(sc, sc)

    saved_ids: list[int] = []
    warnings: list[str] = []

    with _connect() as conn:
        for ln in lines:
            item_code = (ln.get("item_code") or "").strip().upper()
            prefix = (ln.get("group_prefix") or ln.get("prefix") or "").strip().upper()
            f_num = int(ln["from_num"])
            vis_to = int(ln.get("visible_to_num") if ln.get("visible_to_num") is not None else ln["to_num"])
            t_num = int(ln["to_num"])
            width = int(ln.get("num_width") or 5)
            rule = get_item_rule(item_code, ln.get("multiplier"))
            unique_nos = max(0, t_num - f_num + 1)
            qty = int(ln.get("qty") or (unique_nos * rule.multiplier))

            overlaps = find_despatch_overlaps(draw_date, item_code, prefix, f_num, t_num)
            if overlaps:
                warnings.append(
                    f"{item_code} {prefix} {f_num}-{t_num} overlaps existing despatch for {overlaps[0]['seller_code']}"
                )

            cur = conn.execute(
                """
                INSERT INTO despatches
                (draw_date, seller_code, item_code, group_prefix, from_num, visible_to_num, to_num, num_width, unique_nos, qty, draw_time, status, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    draw_date,
                    sc,
                    item_code,
                    prefix,
                    f_num,
                    vis_to,
                    t_num,
                    width,
                    unique_nos,
                    qty,
                    ln.get("draw_time") or rule.draw_time,
                    ln.get("status") or "verified",
                    ln.get("notes") or "",
                ),
            )
            saved_ids.append(int(cur.lastrowid))
        conn.commit()

    return {"saved_count": len(saved_ids), "saved_ids": saved_ids, "warnings": warnings}


def delete_despatch_line(line_id: int) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM despatches WHERE id = ?", (line_id,))
        conn.commit()


def update_despatch_line(
    line_id: int,
    item_code: str,
    group_prefix: str,
    from_num: int,
    to_num: int,
    qty: Optional[int] = None,
    notes: Optional[str] = None,
) -> None:
    if to_num < from_num:
        raise ValueError(f"To ({to_num}) cannot be less than From ({from_num})")
    code = item_code.strip().upper()
    prefix = group_prefix.strip().upper()
    rule = get_item_rule(code)
    unique_nos = to_num - from_num + 1
    final_qty = int(qty) if (qty is not None and qty > 0) else (unique_nos * rule.multiplier)
    width = max(5, len(str(from_num)), len(str(to_num)))

    with _connect() as conn:
        conn.execute(
            """
            UPDATE despatches
            SET item_code = ?, group_prefix = ?, from_num = ?, visible_to_num = ?, to_num = ?,
                num_width = ?, unique_nos = ?, qty = ?, draw_time = ?,
                notes = COALESCE(?, notes)
            WHERE id = ?
            """,
            (
                code,
                prefix,
                from_num,
                to_num,
                to_num,
                width,
                unique_nos,
                final_qty,
                rule.draw_time,
                notes,
                line_id,
            ),
        )
        conn.commit()


def clear_seller_despatch(draw_date: str, seller_code: str) -> None:
    with _connect() as conn:
        conn.execute(
            "DELETE FROM despatches WHERE draw_date = ? AND seller_code = ?",
            (draw_date, seller_code.strip().upper()),
        )
        conn.commit()


def compute_remaining_stock(draw_date: str) -> list[dict[str, Any]]:
    """
    Subtract all assigned despatch ranges from the day's purchase_stock ranges,
    grouped by (item_code, group_prefix). Returns remaining sub-ranges ready for
    preview or sweeping to a target seller.
    """
    stock_rows = list_purchase_stock(draw_date)
    if not stock_rows:
        return []

    desp_rows = list_despatches(draw_date)

    # Group purchase intervals by (item_code, group_prefix) preserving first-seen order
    grouped_stock: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for s in stock_rows:
        key = (s["item_code"], s["group_prefix"])
        grouped_stock.setdefault(key, []).append(s)

    grouped_used: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for d in desp_rows:
        key = (d["item_code"], d["group_prefix"])
        grouped_used.setdefault(key, []).append((int(d["from_num"]), int(d["to_num"])))

    remaining_items: list[dict[str, Any]] = []
    for (item_code, prefix), s_list in grouped_stock.items():
        base_ivs = [(int(s["from_num"]), int(s["to_num"])) for s in s_list]
        used_ivs = grouped_used.get((item_code, prefix), [])
        rem_ivs = subtract_intervals(base_ivs, used_ivs)
        mult = int(s_list[0]["multiplier"])
        width = int(s_list[0]["num_width"])
        rule = get_item_rule(item_code, explicit_multiplier=mult)
        for rs, re_ in rem_ivs:
            uniq = re_ - rs + 1
            remaining_items.append(
                {
                    "item_code": item_code,
                    "group_prefix": prefix,
                    "from_num": rs,
                    "to_num": re_,
                    "from_str": format_serial_num(rs, width),
                    "to_str": format_serial_num(re_, width),
                    "num_width": width,
                    "unique_nos": uniq,
                    "multiplier": rule.multiplier,
                    "qty": uniq * rule.multiplier,
                    "draw_time": rule.draw_time,
                }
            )
    return remaining_items


def sweep_remaining_stock(draw_date: str, target_seller_code: str) -> dict[str, Any]:
    """Assign all remaining unassigned stock for `draw_date` to `target_seller_code`."""
    remaining = compute_remaining_stock(draw_date)
    if not remaining:
        return {"swept_lines": 0, "swept_unique_nos": 0, "swept_qty": 0, "items": []}

    lines = [
        {
            "item_code": r["item_code"],
            "group_prefix": r["group_prefix"],
            "from_num": r["from_num"],
            "visible_to_num": r["to_num"],
            "to_num": r["to_num"],
            "num_width": r["num_width"],
            "qty": r["qty"],
            "multiplier": r["multiplier"],
            "draw_time": r["draw_time"],
            "status": "swept",
            "notes": "Auto-swept remaining stock",
        }
        for r in remaining
    ]
    res = save_despatch_lines(draw_date, target_seller_code, lines)
    return {
        "swept_lines": res["saved_count"],
        "swept_unique_nos": sum(r["unique_nos"] for r in remaining),
        "swept_qty": sum(r["qty"] for r in remaining),
        "items": remaining,
    }


def get_day_overview(draw_date: str) -> dict[str, Any]:
    sellers = list_sellers()
    despatches = list_despatches(draw_date)
    stock = list_purchase_stock(draw_date)
    remaining = compute_remaining_stock(draw_date)

    by_seller: dict[str, list[dict[str, Any]]] = {}
    for d in despatches:
        by_seller.setdefault(d["seller_code"], []).append(d)

    # Ensure any seller code present in despatches appears even if removed from directory
    seller_map = {s["seller_code"]: s for s in sellers}
    ordered_codes = [s["seller_code"] for s in sellers]
    for code in by_seller:
        if code not in seller_map:
            ordered_codes.append(code)
            seller_map[code] = {"seller_code": code, "stockist_name": code, "sort_order": 999}

    seller_summaries: list[dict[str, Any]] = []
    for code in ordered_codes:
        s_info = seller_map[code]
        rows = by_seller.get(code, [])
        seller_summaries.append(
            {
                "seller_code": code,
                "stockist_name": s_info["stockist_name"],
                "lines": len(rows),
                "unique_nos": sum(int(r["unique_nos"]) for r in rows),
                "qty": sum(int(r["qty"]) for r in rows),
                "items": [
                    {
                        **r,
                        "from_str": format_serial_num(int(r["from_num"]), int(r["num_width"])),
                        "to_str": format_serial_num(int(r["to_num"]), int(r["num_width"])),
                    }
                    for r in rows
                ],
            }
        )

    stock_total_qty = sum(int(s["qty"]) for s in stock)
    stock_total_unique = sum(int(s["to_num"]) - int(s["from_num"]) + 1 for s in stock)
    rem_qty = sum(int(r["qty"]) for r in remaining)
    rem_unique = sum(int(r["unique_nos"]) for r in remaining)

    return {
        "draw_date": draw_date,
        "stock_lines": len(stock),
        "stock_unique_nos": stock_total_unique,
        "stock_qty": stock_total_qty,
        "dispatched_lines": len(despatches),
        "dispatched_unique_nos": sum(s["unique_nos"] for s in seller_summaries),
        "dispatched_qty": sum(s["qty"] for s in seller_summaries),
        "remaining_lines": len(remaining),
        "remaining_unique_nos": rem_unique,
        "remaining_qty": rem_qty,
        "sellers": seller_summaries,
        "remaining_items": remaining,
    }
