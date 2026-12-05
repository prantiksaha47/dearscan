from __future__ import annotations

import csv
import io
from typing import Any
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from .schemas import ValidatedLotteryBlock
from .validator import build_summary


def export_csv_bytes(blocks: list[ValidatedLotteryBlock]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Block #",
        "Item Code",
        "Draw Time",
        "Draw Date",
        "Group",
        "From",
        "Visible To",
        "True To",
        "Unique Nos.",
        "Qty",
        "MRP (INR)",
        "Amount (INR)",
        "Stock Status",
        "Status",
        "Issues",
    ])
    for b in blocks:
        writer.writerow([
            b.block_index,
            b.item_code,
            b.draw_time,
            b.draw_date,
            b.prefix,
            b.from_number,
            b.visible_to_number,
            b.to_number,
            b.unique_nos,
            b.ticket_count,
            b.mrp,
            b.total_amount,
            b.stock_status,
            b.status,
            "; ".join(b.issues),
        ])
    return buf.getvalue().encode("utf-8-sig")


def export_xlsx_bytes(blocks: list[ValidatedLotteryBlock], title: str = "Lottery Block Report") -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Parsed Blocks"

    header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    warn_fill = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
    ok_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")

    headers = [
        "Block #",
        "Type",
        "Draw Time",
        "Draw Date",
        "Group",
        "From",
        "Visible To",
        "To",
        "Unique Nos.",
        "Qty",
        "MRP",
        "Amount (INR)",
        "Stock",
        "Status",
        "Notes / Issues",
    ]
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for b in blocks:
        ws.append([
            b.block_index,
            b.item_code,
            b.draw_time,
            b.draw_date,
            b.prefix,
            b.from_number,
            b.visible_to_number,
            b.to_number,
            b.unique_nos,
            b.ticket_count,
            b.mrp,
            b.total_amount,
            b.stock_status.upper(),
            b.status.upper(),
            "; ".join(b.issues) if b.issues else "OK",
        ])
        row_idx = ws.max_row
        status_cell = ws.cell(row=row_idx, column=14)
        status_cell.fill = ok_fill if b.status in ("verified", "repaired") else warn_fill

    summary = build_summary(blocks)
    ws.append([
        "TOTAL",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        summary.total_unique_nos,
        summary.total_tickets,
        "",
        summary.total_amount,
        "",
        f"{summary.verified_blocks}/{summary.total_blocks} OK",
        "",
    ])
    total_row = ws.max_row
    for col_idx in range(1, len(headers) + 1):
        ws.cell(row=total_row, column=col_idx).font = Font(bold=True)

    for col in ws.columns:
        max_len = max((len(str(c.value or "")) for c in col), default=8)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 34)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_whatsapp_text(blocks: list[ValidatedLotteryBlock]) -> str:
    summary = build_summary(blocks)
    grouped: dict[str, list[ValidatedLotteryBlock]] = {}
    for b in blocks:
        grouped.setdefault(b.draw_time or "Unknown", []).append(b)

    lines: list[str] = []
    dates = sorted({b.draw_date for b in blocks if b.draw_date})
    header_date = ", ".join(dates) if dates else "Report"
    lines.append(f"*LOTTERY BLOCK PARSE — {header_date}*")
    lines.append("")

    for dt, items in grouped.items():
        dt_tickets = sum(i.ticket_count for i in items)
        dt_uniq = sum(i.unique_nos for i in items)
        lines.append(f"*{dt}* ({len(items)} blocks | {dt_uniq} nos | {dt_tickets} qty)")
        for item in items:
            code = f"[{item.item_code}] " if item.item_code else ""
            flag = " [!]" if item.status in ("needs_review", "error") else ""
            lines.append(
                f"  {code}{item.prefix} {item.from_number} - {item.to_number} ({item.ticket_count}){flag}"
            )
        lines.append("")

    lines.append(
        f"*TOTAL: {summary.total_blocks} blocks | {summary.total_unique_nos} nos | {summary.total_tickets} qty*"
    )
    return "\n".join(lines)


def _excel_serial_val(s: str) -> int | str:
    if s.isdigit() and (len(s) == 1 or not s.startswith("0")):
        return int(s)
    return s


def export_despatch_csv_bytes(overview: dict[str, Any]) -> bytes:
    """
    Export the EXACT CSV format matching the user's attached sheet:
    Top Summary (Seller Code, Stockist Name, Lines, Unique Nos., Qty) + Total row,
    followed by each seller's (Type, Group, From, To, Qty) blocks with blank separator rows.
    """
    buf = io.StringIO()
    writer = csv.writer(buf)

    writer.writerow(["Seller Code", "Stockist Name", "Lines", "Unique Nos.", "Qty"])
    for s in overview["sellers"]:
        writer.writerow([s["seller_code"], s["stockist_name"], s["lines"], s["unique_nos"], s["qty"]])
    writer.writerow(["", "", "", "", ""])
    writer.writerow([
        "Total",
        "",
        overview["dispatched_lines"],
        overview["dispatched_unique_nos"],
        overview["dispatched_qty"],
    ])

    for s in overview["sellers"]:
        writer.writerow(["Type", "Group", "From", "To", "Qty"])
        for it in s["items"]:
            writer.writerow([
                it["item_code"],
                it["group_prefix"],
                it["from_str"],
                it["to_str"],
                it["qty"],
            ])
            writer.writerow(["", "", "", "", ""])
        writer.writerow(["Total", "", "", "", s["qty"]])

    return buf.getvalue().encode("utf-8-sig")


def _safe_sheet_title(raw: str, existing: set[str]) -> str:
    cleaned = "".join("_" if ch in r':\/?*[]' else ch for ch in (raw or "Sheet").strip())
    cleaned = (cleaned or "Sheet")[:31]
    base = cleaned
    idx = 2
    while cleaned in existing:
        suffix = f"_{idx}"
        cleaned = base[: 31 - len(suffix)] + suffix
        idx += 1
    existing.add(cleaned)
    return cleaned


def export_despatch_xlsx_bytes(overview: dict[str, Any], day_name: str = "Sunday") -> bytes:
    """
    Export an Excel (.xlsx) workbook 100% identical in layout to the user's workbook:
    - Sheet 1 named after the day (e.g. 'Sunday'): Summary table
      (Seller Code, Stockist Name, Lines, Unique Nos., Qty + blank row + Total)
    - One worksheet per seller named after Seller Code (e.g. 'BI', 'A', 'SP', 'CD', 'MS'):
      (Type, Group, From, To, Qty + blank row after each item + Total)
    """
    wb = Workbook()
    used_names: set[str] = set()

    # Sheet 1: Day Summary
    ws_sum = wb.active
    ws_sum.title = _safe_sheet_title(day_name or "Despatch", used_names)
    bold_font = Font(bold=True)

    ws_sum.append(["Seller Code", "Stockist Name", "Lines", "Unique Nos.", "Qty"])
    for c in range(1, 6):
        ws_sum.cell(row=ws_sum.max_row, column=c).font = bold_font

    for s in overview["sellers"]:
        ws_sum.append([
            s["seller_code"],
            s["stockist_name"],
            int(s["lines"]),
            int(s["unique_nos"]),
            int(s["qty"]),
        ])

    ws_sum.append([None, None, None, None, None])
    ws_sum.append([
        "Total",
        None,
        int(overview["dispatched_lines"]),
        int(overview["dispatched_unique_nos"]),
        int(overview["dispatched_qty"]),
    ])
    for c in range(1, 6):
        ws_sum.cell(row=ws_sum.max_row, column=c).font = bold_font

    # Sheets 2..N: One worksheet per seller
    for s in overview["sellers"]:
        ws_sel = wb.create_sheet(title=_safe_sheet_title(s["seller_code"], used_names))
        ws_sel.append(["Type", "Group", "From", "To", "Qty"])
        for c in range(1, 6):
            ws_sel.cell(row=ws_sel.max_row, column=c).font = bold_font

        for it in s["items"]:
            ws_sel.append([
                it["item_code"],
                it["group_prefix"],
                _excel_serial_val(it["from_str"]),
                _excel_serial_val(it["to_str"]),
                int(it["qty"]),
            ])
            ws_sel.append([None, None, None, None, None])

        ws_sel.append(["Total", None, None, None, int(s["qty"])])
        for c in range(1, 6):
            ws_sel.cell(row=ws_sel.max_row, column=c).font = bold_font

    for sheet in wb.worksheets:
        for col in sheet.columns:
            max_len = max((len(str(c.value or "")) for c in col), default=8)
            sheet.column_dimensions[col[0].column_letter].width = min(max_len + 4, 34)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
