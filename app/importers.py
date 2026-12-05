from __future__ import annotations

import csv
import io
import re
from typing import Any, Optional

from openpyxl import load_workbook
from pypdf import PdfReader

from .item_rules import get_item_rule
from .validator import normalize_draw_date, parse_serial


def _norm_header(h: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(h or "").strip().lower())


def _find_col(headers: list[str], candidates: tuple[str, ...]) -> Optional[int]:
    normed = [_norm_header(h) for h in headers]
    for cand in candidates:
        for idx, nh in enumerate(normed):
            if nh == cand:
                return idx
    for cand in candidates:
        for idx, nh in enumerate(normed):
            if cand in nh:
                return idx
    return None


def _read_rows_from_bytes(file_bytes: bytes, filename: str) -> list[list[str]]:
    lower = (filename or "").lower()
    if lower.endswith(".xlsx") or lower.endswith(".xlsm"):
        wb = load_workbook(io.BytesIO(file_bytes), data_only=True)
        ws = wb.active
        return [
            ["" if cell is None else str(cell).strip() for cell in row]
            for row in ws.iter_rows(values_only=True)
        ]

    text: str
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = file_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = file_bytes.decode("utf-8", errors="replace")

    reader = csv.reader(io.StringIO(text))
    return [[c.strip() for c in row] for row in reader]


def erp_code_to_item_code(erp_code: str, multiplier: int) -> str:
    """
    Convert ERP purchase codes (e.g. 'WY2', '1WX2', '6SC2') + pack multiplier
    into standard despatch item codes (e.g. 'M5', 'E10', 'D30', 'M501', 'M502', 'E504').
    If `erp_code` is already a standard code (e.g. 'M5', 'E501'), return it unchanged.
    """
    raw = re.sub(r"\s+", "", (erp_code or "").upper())
    if re.match(r"^[MDE](5|10|30|50\d)$", raw):
        return raw

    if "WY" in raw:
        prefix = "M"
    elif "SC" in raw:
        prefix = "D"
    elif "WX" in raw:
        prefix = "E"
    else:
        return raw or f"X{multiplier}"

    if multiplier in (5, 10, 30):
        suffix = str(multiplier)
    elif multiplier == 50:
        suffix = "501"
    elif multiplier == 100:
        suffix = "502"
    elif multiplier == 200:
        suffix = "504"
    elif multiplier > 0 and multiplier % 50 == 0:
        suffix = f"50{multiplier // 50}"
    else:
        suffix = str(multiplier) if multiplier > 0 else "1"

    return f"{prefix}{suffix}"


def _is_erp_sm_row(row: list[str]) -> bool:
    """
    Detect headerless ERP purchase rows like:
    SM,115739,20,27/11/2026,WY2,D057,01/12/2026,57,69G,69,GHJKL,24000,24499,2500,5,7.000000,17500.000000,,,,,
    """
    if len(row) < 15:
        return False
    col4 = row[4].strip().upper()
    col8 = row[8].strip().upper()
    col11 = row[11].strip()
    col12 = row[12].strip()
    return (
        bool(re.search(r"(WY|WX|SC)", col4))
        and bool(re.match(r"^\d{1,3}[A-Z]$", col8))
        and col11.isdigit()
        and col12.isdigit()
    )


def _parse_erp_sm_rows(all_rows: list[list[str]], default_draw_date: str) -> dict[str, Any]:
    parsed_rows: list[dict[str, Any]] = []
    skipped_rows: list[str] = []

    for r_idx, row in enumerate(all_rows, start=1):
        if not any(c.strip() for c in row):
            continue
        if len(row) < 15:
            skipped_rows.append(f"Row {r_idx}: too few columns ({len(row)})")
            continue

        erp_code = row[4].strip().upper()
        raw_draw_date = row[6].strip()
        group_prefix = row[8].strip().upper()
        from_digits = re.sub(r"\D", "", row[11].strip())
        to_digits = re.sub(r"\D", "", row[12].strip())
        qty_digits = re.sub(r"\D", "", row[13].strip())
        mult_digits = re.sub(r"\D", "", row[14].strip())

        if not group_prefix or not from_digits or not to_digits:
            skipped_rows.append(f"Row {r_idx}: missing group/from/to")
            continue

        from_num = int(from_digits)
        to_num = int(to_digits)
        if to_num < from_num:
            skipped_rows.append(f"Row {r_idx}: To ({to_num}) < From ({from_num})")
            continue

        mult = int(mult_digits) if mult_digits else 1
        qty_val = int(qty_digits) if qty_digits else (to_num - from_num + 1) * mult
        item_code = erp_code_to_item_code(erp_code, mult)
        rule = get_item_rule(item_code, explicit_multiplier=mult)
        row_date = normalize_draw_date(raw_draw_date) or normalize_draw_date(default_draw_date) or "ACTIVE"

        parsed_rows.append({
            "draw_date": row_date,
            "item_code": rule.item_code,
            "group_prefix": group_prefix,
            "from_num": from_num,
            "to_num": to_num,
            "num_width": max(len(from_digits), len(to_digits), 5),
            "qty": qty_val,
            "multiplier": rule.multiplier,
        })

    if not parsed_rows:
        raise ValueError("No valid ERP stock rows found in purchase file")

    return {
        "rows": parsed_rows,
        "skipped": skipped_rows,
        "dates": sorted({r["draw_date"] for r in parsed_rows}),
    }


def parse_purchase_pdf(file_bytes: bytes, default_draw_date: str = "") -> dict[str, Any]:
    """
    Parse Stock Details PDF (e.g. 'Lottery : M5 DEAR WISH ... Draw Date :-29/11/2026'
    followed by multi-column 'Grp From No. To No. Qty.' rows like '69G 13600 13609 50').
    """
    reader = PdfReader(io.BytesIO(file_bytes))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    full_text = "\n".join(pages_text)

    if not full_text.strip():
        raise ValueError(
            "PDF contains no extractable text (scanned image PDF). Export text PDF or CSV from your software."
        )

    period_match = re.search(
        r"Period\s+(\d{1,2}[-./]\d{1,2}[-./]\d{2,4})",
        full_text,
        flags=re.IGNORECASE,
    )
    fallback_date = (
        normalize_draw_date(period_match.group(1))
        if period_match
        else (normalize_draw_date(default_draw_date) or "ACTIVE")
    )

    parsed_rows: list[dict[str, Any]] = []
    skipped_rows: list[str] = []
    current_item_code: Optional[str] = None
    current_draw_date: str = fallback_date

    header_re = re.compile(
        r"Lottery\s*:\s*([A-Za-z0-9]+)\b.*?(?:Draw\s*Date\s*:?-?\s*(\d{1,2}[-./]\d{1,2}[-./]\d{2,4}))?",
        flags=re.IGNORECASE,
    )
    tuple_re = re.compile(r"\b(\d{1,3}[A-Z])\s+(\d{4,7})\s+(\d{4,7})\s+(\d+)\b")

    for line_no, raw_line in enumerate(full_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        hm = header_re.search(line)
        if hm:
            current_item_code = hm.group(1).strip().upper()
            if hm.group(2):
                current_draw_date = normalize_draw_date(hm.group(2)) or fallback_date
            continue

        low = line.lower()
        if low.startswith("total") or low.startswith("grand total") or "from no." in low:
            continue

        if current_item_code:
            matches = tuple_re.findall(line.upper())
            if not matches:
                continue
            for group_prefix, from_digits, to_digits, qty_str in matches:
                from_num = int(from_digits)
                to_num = int(to_digits)
                if to_num < from_num:
                    skipped_rows.append(
                        f"Line {line_no}: To ({to_num}) < From ({from_num}) in {group_prefix}"
                    )
                    continue
                qty_val = int(qty_str)
                uniq = to_num - from_num + 1
                rule = get_item_rule(current_item_code)
                if uniq > 0 and qty_val > 0 and qty_val % uniq == 0:
                    rule = get_item_rule(current_item_code, explicit_multiplier=qty_val // uniq)
                parsed_rows.append(
                    {
                        "draw_date": current_draw_date,
                        "item_code": rule.item_code,
                        "group_prefix": group_prefix,
                        "from_num": from_num,
                        "to_num": to_num,
                        "num_width": max(len(from_digits), len(to_digits), 5),
                        "qty": qty_val,
                        "multiplier": rule.multiplier,
                    }
                )

    if not parsed_rows:
        raise ValueError(
            "Could not find any 'Lottery : <ItemCode>' stock ranges inside the PDF."
        )

    return {
        "rows": parsed_rows,
        "skipped": skipped_rows,
        "dates": sorted({r["draw_date"] for r in parsed_rows}),
    }


def parse_purchase_file(
    file_bytes: bytes,
    filename: str,
    default_draw_date: str = "",
) -> dict[str, Any]:
    """
    Parse purchase.csv / purchase.pdf into normalized purchase_stock rows.
    Supports:
    1) Text-based Stock Details PDF ('Lottery : M5 ... Draw Date :-29/11/2026' + multi-column 'Grp From To Qty')
    2) Headerless ERP purchase CSV exports (SM,...,WY2/WX2/SC2,...,Group,...,From,To,Qty,Mult)
    3) Standard headered CSV files (Item Code/Type, Group, From, To, Qty, Draw Date).
    """
    if (filename or "").lower().endswith(".pdf") or file_bytes[:4] == b"%PDF":
        return parse_purchase_pdf(file_bytes, default_draw_date=default_draw_date)

    all_rows = _read_rows_from_bytes(file_bytes, filename)
    if not all_rows:
        raise ValueError("Purchase file is empty")

    # 1. Check if this is the headerless ERP SM purchase format
    non_empty = [r for r in all_rows if any(c.strip() for c in r)]
    if non_empty and any(_is_erp_sm_row(r) for r in non_empty[:5]):
        return _parse_erp_sm_rows(non_empty, default_draw_date=default_draw_date)

    # 2. Otherwise look for a standard header row
    header_idx: Optional[int] = None
    for idx, row in enumerate(all_rows[:20]):
        joined = " ".join(_norm_header(c) for c in row)
        if ("from" in joined or "start" in joined) and (
            "item" in joined or "type" in joined or "code" in joined or "group" in joined or "to" in joined
        ):
            header_idx = idx
            break

    if header_idx is None:
        raise ValueError(
            "Could not detect columns in purchase file. Expected either ERP purchase rows (SM,...,WY2/WX2/SC2,...,Group,...,From,To,Qty,Mult) or headers (Item Code, Group, From, To, Qty)."
        )

    headers = all_rows[header_idx]
    col_item = _find_col(headers, ("itemcode", "item", "type", "code", "tickettype", "product", "scheme"))
    col_group = _find_col(headers, ("group", "series", "prefix", "grp"))
    col_from = _find_col(headers, ("from", "fromno", "fromnumber", "start", "fromserial"))
    col_to = _find_col(headers, ("to", "tono", "tonumber", "end", "toserial"))
    col_qty = _find_col(headers, ("qty", "quantity", "tickets", "pcs", "totalqty"))
    col_date = _find_col(headers, ("drawdate", "date", "billdate"))

    if col_from is None or col_to is None:
        raise ValueError("Purchase file must include 'From' and 'To' columns")

    parsed_rows: list[dict[str, Any]] = []
    skipped_rows: list[str] = []

    for r_idx, row in enumerate(all_rows[header_idx + 1 :], start=header_idx + 2):
        if not any(c.strip() for c in row):
            continue

        first_cell = (row[0] if row else "").strip().lower()
        if first_cell in ("total", "grand total", "subtotal", "type", "item code"):
            continue

        raw_item = row[col_item].strip().upper() if (col_item is not None and col_item < len(row)) else ""
        raw_group = row[col_group].strip().upper() if (col_group is not None and col_group < len(row)) else ""
        raw_from = row[col_from].strip() if col_from < len(row) else ""
        raw_to = row[col_to].strip() if col_to < len(row) else ""
        raw_qty = row[col_qty].strip() if (col_qty is not None and col_qty < len(row)) else ""
        raw_date = row[col_date].strip() if (col_date is not None and col_date < len(row)) else ""

        if not raw_from and not raw_to:
            continue

        fp, fn, _ = parse_serial(raw_from)
        tp, tn, _ = parse_serial(raw_to)

        group_prefix = raw_group or fp or tp or ""
        from_digits = fn or re.sub(r"\D", "", raw_from)
        to_digits = tn or re.sub(r"\D", "", raw_to)

        if not group_prefix or not from_digits or not to_digits:
            skipped_rows.append(f"Row {r_idx}: missing group/from/to ({raw_group} {raw_from}..{raw_to})")
            continue

        from_num = int(from_digits)
        to_num = int(to_digits)
        if to_num < from_num:
            skipped_rows.append(f"Row {r_idx}: To ({to_num}) < From ({from_num})")
            continue

        num_width = max(len(from_digits), len(to_digits), 5)
        item_code = raw_item or "UNKNOWN"
        rule = get_item_rule(item_code)

        qty_clean = re.sub(r"[^\d]", "", raw_qty)
        qty_val = int(qty_clean) if qty_clean else (to_num - from_num + 1) * rule.multiplier
        if (to_num - from_num + 1) > 0 and qty_val > 0 and qty_val % (to_num - from_num + 1) == 0:
            mult = qty_val // (to_num - from_num + 1)
            item_code = erp_code_to_item_code(item_code, mult)
            rule = get_item_rule(item_code, explicit_multiplier=mult)

        row_date = normalize_draw_date(raw_date) if raw_date else normalize_draw_date(default_draw_date)
        if not row_date:
            row_date = "ACTIVE"

        parsed_rows.append(
            {
                "draw_date": row_date,
                "item_code": item_code,
                "group_prefix": group_prefix,
                "from_num": from_num,
                "to_num": to_num,
                "num_width": num_width,
                "qty": qty_val,
                "multiplier": rule.multiplier,
            }
        )

    if not parsed_rows:
        raise ValueError("No valid stock rows found in purchase file")

    return {
        "rows": parsed_rows,
        "skipped": skipped_rows,
        "dates": sorted({r["draw_date"] for r in parsed_rows}),
    }


def parse_sellers_file(file_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    """
    Import seller codes from a CSV/XLSX (supports 'Seller Code, Stockist Name' format).
    """
    all_rows = _read_rows_from_bytes(file_bytes, filename)
    if not all_rows:
        raise ValueError("Seller file is empty")

    header_idx: Optional[int] = None
    for idx, row in enumerate(all_rows[:10]):
        joined = " ".join(_norm_header(c) for c in row)
        if "seller" in joined or "code" in joined or "stockist" in joined:
            header_idx = idx
            break

    start_idx = (header_idx + 1) if header_idx is not None else 0
    headers = all_rows[header_idx] if header_idx is not None else ["seller_code", "stockist_name"]
    col_code = _find_col(headers, ("sellercode", "code", "seller")) or 0
    col_name = _find_col(headers, ("stockistname", "name", "sellername", "party"))
    if col_name is None:
        col_name = 1 if len(headers) > 1 else 0

    sellers: list[dict[str, Any]] = []
    for idx, row in enumerate(all_rows[start_idx:], start=1):
        if not any(c.strip() for c in row):
            continue
        code = (row[col_code] if col_code < len(row) else "").strip().upper()
        if not code or code in ("TOTAL", "TYPE", "SELLER CODE"):
            if code == "TYPE":
                break
            continue
        name = (row[col_name] if col_name < len(row) else "").strip().upper() or code
        sellers.append({"seller_code": code, "stockist_name": name, "sort_order": idx * 10})

    if not sellers:
        raise ValueError("No seller rows found in file")
    return sellers
