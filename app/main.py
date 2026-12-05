from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .exporter import (
    export_csv_bytes,
    export_despatch_csv_bytes,
    export_despatch_xlsx_bytes,
    export_whatsapp_text,
    export_xlsx_bytes,
)
from .image_ops import load_oriented_image
from .importers import parse_purchase_file, parse_sellers_file
from .schemas import (
    DespatchLineCreateRequest,
    DespatchLineUpdateRequest,
    DespatchSaveRequest,
    ExportRequest,
    ParseResponse,
    RawExtractionResponse,
    RawLotteryBlock,
    SellerCreateRequest,
    SweepRequest,
)
from .storage import (
    bulk_upsert_sellers,
    clear_day_data,
    clear_purchase_stock,
    clear_seller_despatch,
    delete_despatch_line,
    delete_seller,
    get_day_overview,
    list_dates_summary,
    list_purchase_dates,
    list_purchase_stock,
    list_sellers,
    replace_purchase_stock,
    save_despatch_lines,
    sweep_remaining_stock,
    update_despatch_line,
    upsert_seller,
)
from .validator import (
    apply_stock_matching,
    build_summary,
    cross_check_image_blocks,
    normalize_draw_date,
    validate_block,
)
from .vision_parser import discover_gemini_vision_models, parse_lottery_image

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
SAMPLE_PATH = BASE_DIR / "sample" / "dear_sample.jpg"
SAMPLE_PURCHASE_PATH = BASE_DIR / "sample" / "sample_purchase.csv"

load_dotenv(BASE_DIR / ".env")

app = FastAPI(title="DEARScan — Lottery Block & Despatch Parser", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _sample_ground_truth_response(active_draw_date: str = "") -> ParseResponse:
    raw = RawExtractionResponse(
        blocks=[
            RawLotteryBlock(
                block_index=1,
                lottery_name="DEAR",
                draw_time="1.00 P.M.",
                draw_date="01-12-2026",
                draw_number="57TH",
                mrp=7.0,
                front_top_right_raw="69G 24330",
                front_bottom_left_raw="69G 24330",
                front_phonetic_words="SIX NIN TWO FOR THR THR ZRO",
                back_last_raw="69G 24345",
                back_phonetic_words="SIX NIN TWO FOR THR FOR FVE",
                bbox=[148, 65, 338, 525],
                model_confidence="high",
            ),
            RawLotteryBlock(
                block_index=2,
                lottery_name="DEAR",
                draw_time="1.00 P.M.",
                draw_date="01-12-2026",
                draw_number="57TH",
                mrp=7.0,
                front_top_right_raw="86A 50550",
                front_bottom_left_raw="86A 50550",
                front_phonetic_words="EGT SIX FVE ZRO FVE FVE ZRO",
                back_last_raw="86A 50558",
                back_phonetic_words="EGT SIX FVE ZRO FVE FVE EGT",
                bbox=[330, 52, 520, 520],
                model_confidence="high",
            ),
            RawLotteryBlock(
                block_index=3,
                lottery_name="DEAR",
                draw_time="1.00 P.M.",
                draw_date="01-12-2026",
                draw_number="57TH",
                mrp=7.0,
                front_top_right_raw="55A 40045",
                front_bottom_left_raw="55A 40045",
                front_phonetic_words="FVE FVE FOR ZRO ZRO FOR FVE",
                back_last_raw="55A 40046",
                back_phonetic_words="FVE FVE FOR ZRO ZRO FOR SIX",
                bbox=[516, 25, 725, 512],
                model_confidence="high",
            ),
            RawLotteryBlock(
                block_index=4,
                lottery_name="DEAR",
                draw_time="1.00 P.M.",
                draw_date="01-12-2026",
                draw_number="57TH",
                mrp=7.0,
                front_top_right_raw="37A 11412",
                front_bottom_left_raw="37A 11412",
                front_phonetic_words="THR SVN ONE ONE FOR ONE TWO",
                back_last_raw="37A 11414",
                back_phonetic_words="THR SVN ONE ONE FOR ONE FOR",
                bbox=[724, 0, 938, 480],
                model_confidence="high",
            ),
            RawLotteryBlock(
                block_index=5,
                lottery_name="DEAR",
                draw_time="8.00 P.M.",
                draw_date="01-12-2026",
                draw_number="57TH",
                mrp=7.0,
                front_top_right_raw="62G 63550",
                front_bottom_left_raw="62G 63550",
                front_phonetic_words="SIX TWO SIX THR FVE FVE ZRO",
                back_last_raw="62G 63565",
                back_phonetic_words="SIX TWO SIX THR FVE SIX FVE",
                bbox=[182, 512, 372, 985],
                model_confidence="high",
            ),
            RawLotteryBlock(
                block_index=6,
                lottery_name="DEAR",
                draw_time="8.00 P.M.",
                draw_date="01-12-2026",
                draw_number="57TH",
                mrp=7.0,
                front_top_right_raw="85A 45110",
                front_bottom_left_raw="85A 45110",
                front_phonetic_words="EGT FVE FOR FVE ONE ONE ZRO",
                back_last_raw="85A 45118",
                back_phonetic_words="EGT FVE FOR FVE ONE ONE EGT",
                bbox=[362, 510, 550, 982],
                model_confidence="high",
            ),
            RawLotteryBlock(
                block_index=7,
                lottery_name="DEAR",
                draw_time="8.00 P.M.",
                draw_date="01-12-2026",
                draw_number="57TH",
                mrp=7.0,
                front_top_right_raw="40A 11312",
                front_bottom_left_raw="40A 11312",
                front_phonetic_words="FOR ZRO ONE ONE THR ONE TWO",
                back_last_raw="40A 11314",
                back_phonetic_words="FOR ZRO ONE ONE THR ONE FOR",
                bbox=[548, 495, 742, 974],
                model_confidence="high",
            ),
            RawLotteryBlock(
                block_index=8,
                lottery_name="DEAR",
                draw_time="8.00 P.M.",
                draw_date="01-12-2026",
                draw_number="57TH",
                mrp=7.0,
                front_top_right_raw="70A 51155",
                front_bottom_left_raw="70A 51155",
                front_phonetic_words="SVN ZRO FVE ONE ONE FVE FVE",
                back_last_raw="70A 51156",
                back_phonetic_words="SVN ZRO FVE ONE ONE FVE SIX",
                bbox=[742, 468, 954, 968],
                model_confidence="high",
            ),
        ]
    )
    validated = [validate_block(rb) for rb in raw.blocks]
    warnings = cross_check_image_blocks(validated)
    apply_stock_matching(validated, active_draw_date=active_draw_date or "01-12-2026")
    return ParseResponse(
        request_id="sample-demo",
        provider="sample-demo",
        model="validator-ground-truth",
        elapsed_ms=14,
        pass_count=1,
        crop_verifications=0,
        image_width=576,
        image_height=1024,
        blocks=validated,
        summary=build_summary(validated),
        warnings=warnings,
    )


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(
        str(STATIC_DIR / "index.html"),
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/api/health")
async def health() -> dict[str, object]:
    return {
        "ok": True,
        "has_env_gemini_key": bool(os.getenv("GEMINI_API_KEY")),
        "has_env_openai_key": bool(os.getenv("OPENAI_API_KEY")),
        "sample_available": SAMPLE_PATH.exists(),
    }


@app.get("/api/gemini-models")
async def api_gemini_models(x_api_key: Optional[str] = Header(default=None)) -> dict[str, object]:
    api_key = (x_api_key or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {"models": []}
    try:
        models = await discover_gemini_vision_models(api_key, include_all=True)
        return {"models": models}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not list Gemini models: {exc}")


@app.get("/api/sample-image")
async def sample_image() -> FileResponse:
    if not SAMPLE_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample image not found")
    return FileResponse(str(SAMPLE_PATH), media_type="image/jpeg")


@app.post("/api/sample-demo", response_model=ParseResponse)
async def sample_demo(active_draw_date: str = Query(default="01-12-2026")) -> ParseResponse:
    return _sample_ground_truth_response(active_draw_date=active_draw_date)


@app.post("/api/sample-stock")
async def load_sample_stock() -> dict[str, object]:
    """Load sample purchase.csv (01-12-2026) and starter seller codes for quick testing."""
    if not SAMPLE_PURCHASE_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample purchase CSV missing")
    parsed = parse_purchase_file(
        SAMPLE_PURCHASE_PATH.read_bytes(),
        "sample_purchase.csv",
        default_draw_date="01-12-2026",
    )
    count = replace_purchase_stock("01-12-2026", parsed["rows"], source_file="sample_purchase.csv")
    if not list_sellers():
        bulk_upsert_sellers([
            {"seller_code": "BI", "stockist_name": "BI BISWAJIT DAS", "sort_order": 10},
            {"seller_code": "A", "stockist_name": "A ARUP DUTTA", "sort_order": 20},
            {"seller_code": "MS", "stockist_name": "MS MANJU SAHA", "sort_order": 30},
        ])
    return {"draw_date": "01-12-2026", "imported_rows": count, "overview": get_day_overview("01-12-2026")}


# ---------------- Parse & Revalidate ----------------

@app.post("/api/parse", response_model=ParseResponse)
async def parse_endpoint(
    file: UploadFile = File(...),
    provider: str = Form("gemini"),
    model: str = Form("gemini-3.8-flash"),
    base_url: str = Form("https://api.openai.com/v1"),
    enhance_contrast: bool = Form(True),
    auto_crop_verify: bool = Form(True),
    verify_all_crops: bool = Form(False),
    fast_mode: bool = Form(True),
    active_draw_date: str = Form(""),
    timeout_sec: int = Form(120),
    x_api_key: Optional[str] = Header(default=None),
) -> ParseResponse:
    if provider == "openrouter" and "openai.com" in base_url:
        base_url = "https://openrouter.ai/api/v1"
    elif provider == "groq" and "openai.com" in base_url:
        base_url = "https://api.groq.com/openai/v1"

    api_key = (x_api_key or "").strip()
    if not api_key:
        if provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
        elif provider == "openrouter":
            api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        elif provider == "groq":
            api_key = os.getenv("GROQ_API_KEY", "").strip()
        else:
            api_key = os.getenv("OPENAI_API_KEY", "").strip()

    if provider != "local" and not api_key and "localhost" not in base_url and "127.0.0.1" not in base_url:
        raise HTTPException(
            status_code=400,
            detail=f"Missing API key for provider '{provider}'. Enter your API key in Settings or set it in .env.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        img = load_oriented_image(raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    try:
        return await parse_lottery_image(
            original_img=img,
            provider=provider,
            api_key=api_key,
            model=model,
            base_url=base_url,
            enhance_contrast=enhance_contrast,
            auto_crop_verify=auto_crop_verify,
            verify_all_crops=verify_all_crops,
            fast_mode=fast_mode,
            active_draw_date=normalize_draw_date(active_draw_date),
            request_timeout_sec=max(30, min(timeout_sec, 300)),
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Vision parsing error: {exc}")


@app.post("/api/revalidate")
async def revalidate_blocks(req: ExportRequest) -> dict[str, object]:
    """Recompute +4/+1 bundle adjustments, stock matches, and totals after inline edits."""
    for b in req.blocks:
        end_str = b.to_number if (b.manual_to and b.to_number) else b.visible_to_number
        if b.from_number and end_str and b.from_number.isdigit() and end_str.isdigit():
            f_i, e_i = int(b.from_number), int(end_str)
            if e_i < f_i:
                b.status = "needs_review"
                b.issues = [f"Invalid range: {end_str} < {b.from_number}"]
            else:
                b.issues = []
                b.status = "verified"
                b.confidence_score = 1.0
    apply_stock_matching(
        req.blocks,
        active_draw_date=normalize_draw_date(req.active_draw_date),
        preserve_explicit_item_code=True,
    )
    return {
        "blocks": [b.model_dump() for b in req.blocks],
        "summary": build_summary(req.blocks).model_dump(),
    }


# ---------------- Sellers ----------------

@app.get("/api/sellers")
async def api_list_sellers() -> dict[str, object]:
    return {"sellers": list_sellers()}


@app.post("/api/sellers")
async def api_create_seller(req: SellerCreateRequest) -> dict[str, object]:
    try:
        seller = upsert_seller(req.seller_code, req.stockist_name, req.sort_order)
        return {"seller": seller, "sellers": list_sellers()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/sellers/bulk")
async def api_bulk_sellers(items: list[SellerCreateRequest]) -> dict[str, object]:
    saved = bulk_upsert_sellers([it.model_dump() for it in items])
    return {"saved": len(saved), "sellers": list_sellers()}


@app.post("/api/sellers/import")
async def api_import_sellers(file: UploadFile = File(...)) -> dict[str, object]:
    data = await file.read()
    try:
        items = parse_sellers_file(data, file.filename or "sellers.csv")
        saved = bulk_upsert_sellers(items)
        return {"imported": len(saved), "sellers": list_sellers()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/sellers/{seller_code}")
async def api_delete_seller(seller_code: str) -> dict[str, object]:
    delete_seller(seller_code)
    return {"sellers": list_sellers()}


# ---------------- Purchase Stock Importer ----------------

@app.get("/api/purchase")
async def api_get_purchase(draw_date: str = Query(default="01-12-2026")) -> dict[str, object]:
    nd = normalize_draw_date(draw_date) or "ACTIVE"
    return {
        "draw_date": nd,
        "available_dates": list_purchase_dates(),
        "dates_summary": list_dates_summary(),
        "items": list_purchase_stock(nd),
        "overview": get_day_overview(nd),
    }


@app.post("/api/purchase/import")
async def api_import_purchase(
    file: Optional[UploadFile] = File(default=None),
    files: Optional[list[UploadFile]] = File(default=None),
    draw_date: str = Form(""),
    target_dates: str = Form(""),
    override_dates: bool = Form(False),
    append: bool = Form(False),
) -> dict[str, object]:
    upload_list: list[UploadFile] = []
    if files:
        upload_list.extend(files)
    if file is not None:
        upload_list.append(file)
    if not upload_list:
        raise HTTPException(status_code=400, detail="Please select at least one CSV or PDF purchase file")

    explicit_targets = [
        normalize_draw_date(d.strip())
        for d in target_dates.split(",")
        if d.strip()
    ]
    explicit_targets = [d for d in explicit_targets if d]

    all_parsed_rows: list[dict[str, object]] = []
    all_skipped: list[str] = []
    source_names: list[str] = []

    for up in upload_list:
        data = await up.read()
        if not data:
            continue
        fname = up.filename or "purchase.csv"
        source_names.append(fname)
        try:
            parsed = parse_purchase_file(
                data,
                fname,
                default_draw_date=draw_date,
            )
            all_parsed_rows.extend(parsed["rows"])
            all_skipped.extend(parsed["skipped"])
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"{fname}: {exc}")

    if not all_parsed_rows:
        raise HTTPException(status_code=400, detail="Uploaded purchase file(s) contained no valid stock rows")

    by_date: dict[str, list[dict[str, object]]] = {}
    if explicit_targets and override_dates:
        for td in explicit_targets:
            by_date[td] = [dict(r, draw_date=td) for r in all_parsed_rows]
    else:
        for row in all_parsed_rows:
            r_date = str(row["draw_date"])
            if explicit_targets and r_date == "ACTIVE":
                for td in explicit_targets:
                    by_date.setdefault(td, []).append(dict(row, draw_date=td))
            else:
                by_date.setdefault(r_date, []).append(row)

    imported_total = 0
    src_label = ", ".join(source_names)
    for dt, rows in by_date.items():
        imported_total += replace_purchase_stock(
            dt,
            rows,
            source_file=src_label,
            append=append,
        )

    imported_dates = sorted(by_date.keys())
    cur_date = normalize_draw_date(draw_date)
    primary_date = cur_date if (cur_date and cur_date in by_date) else imported_dates[0]
    return {
        "imported_rows": imported_total,
        "dates": imported_dates,
        "skipped": all_skipped,
        "draw_date": primary_date,
        "dates_summary": list_dates_summary(),
        "overview": get_day_overview(primary_date),
    }


@app.delete("/api/purchase")
async def api_clear_purchase(draw_date: str = Query(...)) -> dict[str, object]:
    nd = normalize_draw_date(draw_date) or "ACTIVE"
    clear_purchase_stock(nd)
    return {"ok": True, "overview": get_day_overview(nd)}


@app.delete("/api/day")
async def api_clear_day(draw_date: str = Query(...)) -> dict[str, object]:
    """Clear exported day's purchase stock & despatches while preserving the permanent seller list."""
    nd = normalize_draw_date(draw_date) or "ACTIVE"
    clear_day_data(nd)
    return {"ok": True, "overview": get_day_overview(nd)}


# ---------------- Despatches & Sweep ----------------

@app.get("/api/despatches/overview")
async def api_despatch_overview(draw_date: str = Query(default="01-12-2026")) -> dict[str, object]:
    nd = normalize_draw_date(draw_date) or "ACTIVE"
    return get_day_overview(nd)


@app.post("/api/despatches/save")
async def api_save_despatch(req: DespatchSaveRequest) -> dict[str, object]:
    nd = normalize_draw_date(req.draw_date) or "ACTIVE"
    if not req.blocks:
        raise HTTPException(status_code=400, detail="No parsed blocks to save")

    lines = []
    for b in req.blocks:
        if not b.from_number.isdigit() or not b.to_number.isdigit():
            raise HTTPException(
                status_code=400,
                detail=f"Block #{b.block_index} has invalid numeric range ({b.from_number} - {b.to_number})",
            )
        if not b.item_code:
            raise HTTPException(
                status_code=400,
                detail=f"Block #{b.block_index} ({b.prefix} {b.from_number}) is missing an Item Code (e.g. M5, E5, M501).",
            )
        lines.append({
            "item_code": b.item_code,
            "group_prefix": b.prefix,
            "from_num": int(b.from_number),
            "visible_to_num": int(b.visible_to_number or b.to_number),
            "to_num": int(b.to_number),
            "num_width": max(len(b.from_number), len(b.to_number), 5),
            "qty": b.ticket_count,
            "multiplier": b.multiplier,
            "draw_time": b.draw_time,
            "status": b.status,
            "notes": "; ".join(b.issues),
        })

    result = save_despatch_lines(nd, req.seller_code, lines)
    return {**result, "overview": get_day_overview(nd)}


@app.put("/api/despatches/line/{line_id}")
async def api_update_despatch_line(line_id: int, req: DespatchLineUpdateRequest) -> dict[str, object]:
    nd = normalize_draw_date(req.draw_date) or "ACTIVE"
    try:
        update_despatch_line(
            line_id=line_id,
            item_code=req.item_code,
            group_prefix=req.group_prefix,
            from_num=req.from_num,
            to_num=req.to_num,
            qty=req.qty,
            notes=req.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"overview": get_day_overview(nd)}


@app.post("/api/despatches/line")
async def api_add_despatch_line(req: DespatchLineCreateRequest) -> dict[str, object]:
    nd = normalize_draw_date(req.draw_date) or "ACTIVE"
    if req.to_num < req.from_num:
        raise HTTPException(status_code=400, detail="To number cannot be less than From number")
    res = save_despatch_lines(
        nd,
        req.seller_code,
        [{
            "item_code": req.item_code,
            "group_prefix": req.group_prefix,
            "from_num": req.from_num,
            "visible_to_num": req.to_num,
            "to_num": req.to_num,
            "num_width": max(5, len(str(req.from_num)), len(str(req.to_num))),
            "qty": req.qty,
            "notes": req.notes or "Manual line",
        }],
    )
    return {**res, "overview": get_day_overview(nd)}


@app.delete("/api/despatches/line/{line_id}")
async def api_delete_despatch_line(line_id: int, draw_date: str = Query(...)) -> dict[str, object]:
    delete_despatch_line(line_id)
    nd = normalize_draw_date(draw_date) or "ACTIVE"
    return {"overview": get_day_overview(nd)}


@app.delete("/api/despatches/seller")
async def api_clear_seller_despatch(
    draw_date: str = Query(...),
    seller_code: str = Query(...),
) -> dict[str, object]:
    nd = normalize_draw_date(draw_date) or "ACTIVE"
    clear_seller_despatch(nd, seller_code)
    return {"overview": get_day_overview(nd)}


@app.post("/api/despatches/sweep")
async def api_sweep_remaining(req: SweepRequest) -> dict[str, object]:
    nd = normalize_draw_date(req.draw_date) or "ACTIVE"
    res = sweep_remaining_stock(nd, req.target_seller_code)
    return {**res, "overview": get_day_overview(nd)}


# ---------------- Exports ----------------

def _resolve_day_name(draw_date: str, day_name: str = "") -> str:
    clean = re.sub(r"[^A-Za-z0-9 _-]", "", (day_name or "").strip())
    if clean:
        return clean
    try:
        dt = datetime.strptime(draw_date, "%d-%m-%Y")
        return dt.strftime("%A")
    except ValueError:
        return "Despatch"


@app.get("/api/export/despatch-xlsx")
async def api_export_despatch_xlsx(
    draw_date: str = Query(...),
    day_name: str = Query(default=""),
) -> Response:
    nd = normalize_draw_date(draw_date) or "ACTIVE"
    resolved_day = _resolve_day_name(nd, day_name)
    overview = get_day_overview(nd)
    data = export_despatch_xlsx_bytes(overview, day_name=resolved_day)
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{resolved_day}.xlsx"'},
    )


@app.get("/api/export/despatch-csv")
async def api_export_despatch_csv(
    draw_date: str = Query(...),
    day_name: str = Query(default=""),
) -> Response:
    nd = normalize_draw_date(draw_date) or "ACTIVE"
    resolved_day = _resolve_day_name(nd, day_name)
    overview = get_day_overview(nd)
    data = export_despatch_csv_bytes(overview)
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{resolved_day}.csv"'},
    )


@app.post("/api/export/{fmt}")
async def export_endpoint(fmt: str, req: ExportRequest) -> Response:
    fmt = fmt.lower()
    if fmt == "csv":
        data = export_csv_bytes(req.blocks)
        return Response(
            content=data,
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="lottery_blocks.csv"'},
        )
    if fmt == "xlsx":
        data = export_xlsx_bytes(req.blocks, title=req.title)
        return Response(
            content=data,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="lottery_blocks.xlsx"'},
        )
    if fmt == "whatsapp":
        return JSONResponse({"text": export_whatsapp_text(req.blocks)})
    if fmt == "json":
        payload = {
            "blocks": [b.model_dump() for b in req.blocks],
            "summary": build_summary(req.blocks).model_dump(),
        }
        return JSONResponse(payload)
    raise HTTPException(status_code=400, detail=f"Unsupported export format: {fmt}")
