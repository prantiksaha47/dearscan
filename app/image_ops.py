from __future__ import annotations

import io
from typing import Optional
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


def load_oriented_image(image_bytes: bytes) -> Image.Image:
    """Load image bytes and apply EXIF orientation so phone photos are upright."""
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def prepare_for_fast_vision(
    img: Image.Image,
    max_edge: int = 1920,
    enhance_contrast: bool = True,
    jpeg_quality: int = 88,
) -> tuple[bytes, int, int]:
    """
    Resize image cleanly for fast (<2s) Vision AI inference while keeping
    small phonetic digit codes crisp and readable.
    Returns (jpeg_bytes, width, height).
    """
    w, h = img.size
    scale = min(1.0, max_edge / max(w, h))
    if scale < 1.0:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        work = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    else:
        work = img.copy()

    if enhance_contrast:
        # Subtle autocontrast (clip 0.5% glare/shadow) + gentle unsharp mask for digit edges
        work = ImageOps.autocontrast(work, cutoff=0.5)
        work = ImageEnhance.Sharpness(work).enhance(1.25)

    buf = io.BytesIO()
    work.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    return buf.getvalue(), work.width, work.height


def crop_block_highres(
    original_img: Image.Image,
    bbox: list[int],
    pad_ratio: float = 0.04,
    min_width: int = 900,
) -> Optional[bytes]:
    """
    Crop a single lottery block from the FULL original resolution image using
    normalized [ymin, xmin, ymax, xmax] coordinates (0..1000).
    Applies glare-reducing contrast normalization and sharpening for maximum OCR clarity.
    """
    if not bbox or len(bbox) != 4:
        return None

    ymin, xmin, ymax, xmax = [max(0, min(1000, int(v))) for v in bbox]
    if ymax <= ymin or xmax <= xmin:
        return None

    w, h = original_img.size
    box_w = xmax - xmin
    box_h = ymax - ymin
    pad_x = int(box_w * pad_ratio)
    pad_y = int(box_h * pad_ratio)

    left = max(0, int(((xmin - pad_x) / 1000.0) * w))
    top = max(0, int(((ymin - pad_y) / 1000.0) * h))
    right = min(w, int(((xmax + pad_x) / 1000.0) * w))
    bottom = min(h, int(((ymax + pad_y) / 1000.0) * h))

    if right - left < 20 or bottom - top < 20:
        return None

    crop = original_img.crop((left, top, right, bottom))

    # Upscale small crops so tiny 3-letter phonetic codes are easy to read
    if crop.width < min_width:
        scale = min_width / crop.width
        crop = crop.resize(
            (int(crop.width * scale), int(crop.height * scale)),
            Image.Resampling.LANCZOS,
        )

    # Local contrast normalization + mild sharpening to cut glass glare
    arr = np.asarray(crop, dtype=np.float32)
    p2, p98 = np.percentile(arr, (1.0, 99.0))
    if p98 > p2 + 5:
        arr = np.clip((arr - p2) * (255.0 / (p98 - p2)), 0, 255)
    crop = Image.fromarray(arr.astype(np.uint8))
    crop = crop.filter(ImageFilter.UnsharpMask(radius=1.2, percent=135, threshold=2))

    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=92)
    return buf.getvalue()
