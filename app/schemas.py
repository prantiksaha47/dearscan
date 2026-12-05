from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


ConfidenceLevel = Literal["high", "medium", "low"]
ValidationStatus = Literal["verified", "repaired", "needs_review", "error"]
StockStatus = Literal["matched", "out_of_stock", "overlap", "no_stock_loaded"]


class RawLotteryBlock(BaseModel):
    """Raw structured extraction from Vision AI for a single stapled ticket block."""

    block_index: int = Field(..., description="1-based index of the block in reading order")
    lottery_name: str = Field(default="DEAR", description="Lottery brand/scheme name, e.g., DEAR")
    draw_time: Optional[str] = Field(default=None, description="Draw time label, e.g., 1.00 P.M., 6.00 P.M., 8.00 P.M.")
    draw_date: Optional[str] = Field(default=None, description="Draw date printed on ticket, e.g., 01-12-2026")
    draw_number: Optional[str] = Field(default=None, description="Draw number if visible, e.g., 57TH")
    mrp: Optional[float] = Field(default=7.0, description="Printed MRP price per ticket in INR")

    front_top_right_raw: Optional[str] = Field(
        default=None,
        description="Full ticket number printed at top-right of the front ticket, e.g. '69G 24330'",
    )
    front_bottom_left_raw: Optional[str] = Field(
        default=None,
        description="Full ticket number printed at bottom-left of the front ticket, e.g. '69G 24330'",
    )
    front_phonetic_words: Optional[str] = Field(
        default=None,
        description="Space-separated 3-letter phonetic codes under/beside digits of front ticket, e.g. 'SIX NIN TWO FOR THR THR ZRO'",
    )

    back_last_raw: Optional[str] = Field(
        default=None,
        description="Full ticket number visible on the last/back ticket peeking behind the front ticket, e.g. '69G 24345'. Null if single ticket.",
    )
    back_phonetic_words: Optional[str] = Field(
        default=None,
        description="Space-separated 3-letter phonetic codes on the peeking back ticket if visible",
    )

    bbox: Optional[list[int]] = Field(
        default=None,
        description="Normalized [ymin, xmin, ymax, xmax] bounding box from 0 to 1000 covering front+back ticket of this block",
    )
    model_confidence: ConfidenceLevel = Field(
        default="high",
        description="Self-reported visual clarity of all digits in this block",
    )
    notes: Optional[str] = Field(default=None, description="Any visual obstruction, glare, or staple overlap note")


class RawExtractionResponse(BaseModel):
    """Top-level structured output returned by Vision AI."""

    blocks: list[RawLotteryBlock] = Field(default_factory=list)
    image_notes: Optional[str] = None


class ValidatedLotteryBlock(BaseModel):
    """Validated, stock-matched, bundle-adjusted block ready for UI, despatch & export."""

    block_index: int
    lottery_name: str = "DEAR"
    draw_time: str = "Unknown"
    draw_date: str = ""
    draw_number: str = ""
    mrp: float = 7.0

    item_code: str = ""
    prefix: str = ""
    from_number: str = ""
    visible_to_number: str = ""
    to_number: str = ""
    to_offset: int = 0
    multiplier: int = 1

    from_full: str = ""
    to_full: str = ""
    unique_nos: int = 0
    ticket_count: int = 0
    total_amount: float = 0.0

    front_top_right: Optional[str] = None
    front_bottom_left: Optional[str] = None
    back_last: Optional[str] = None

    status: ValidationStatus = "verified"
    confidence_score: float = 0.99
    stock_status: StockStatus = "no_stock_loaded"
    stock_message: str = ""
    issues: list[str] = Field(default_factory=list)
    repairs: list[str] = Field(default_factory=list)
    crop_verified: bool = False
    manual_to: bool = False
    manual_qty: bool = False
    manual_approved: bool = False
    bbox: Optional[list[int]] = None


class ParseSummary(BaseModel):
    total_blocks: int
    verified_blocks: int
    needs_review_blocks: int
    stock_matched_blocks: int = 0
    stock_flagged_blocks: int = 0
    total_unique_nos: int = 0
    total_tickets: int
    total_amount: float
    by_draw_time: dict[str, dict[str, float | int]]


class ParseResponse(BaseModel):
    request_id: str
    provider: str
    model: str
    elapsed_ms: int
    pass_count: int
    crop_verifications: int
    image_width: int
    image_height: int
    blocks: list[ValidatedLotteryBlock]
    summary: ParseSummary
    warnings: list[str] = Field(default_factory=list)


class ExportRequest(BaseModel):
    blocks: list[ValidatedLotteryBlock]
    title: str = "Lottery Block Report"
    active_draw_date: str = ""


class SellerCreateRequest(BaseModel):
    seller_code: str
    stockist_name: str = ""
    sort_order: Optional[int] = None


class DespatchSaveRequest(BaseModel):
    draw_date: str
    seller_code: str
    blocks: list[ValidatedLotteryBlock]


class SweepRequest(BaseModel):
    draw_date: str
    target_seller_code: str


class DespatchLineUpdateRequest(BaseModel):
    draw_date: str
    item_code: str
    group_prefix: str
    from_num: int
    to_num: int
    qty: Optional[int] = None
    notes: Optional[str] = None


class DespatchLineCreateRequest(DespatchLineUpdateRequest):
    seller_code: str
