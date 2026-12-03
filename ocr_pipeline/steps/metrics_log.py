"""Append-only CSV metrics for OCR runs and page image quality."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, UnidentifiedImageError

from ocr_pipeline.adapters.preprocess import estimate_skew_degrees

OCR_METRIC_FIELDS = (
    "tool_name",
    "tool_type",
    "model_version",
    "language",
    "wer",
    "processing_time",
    "processing_speed",
    "energy_consumption_kwh",
    "cost_per_1000_words",
    "status",
    "failure_reason",
)

IMAGE_CUT_METRIC_FIELDS = (
    "document_name",
    "page_number",
    "resolution_dpi",
    "skew_angle",
    "contrast_score",
    "sharpness_score",
    "blur_score",
)

PAGE_IMAGE_QUALITY_FIELDS = (
    "page_number",
    "resolution_dpi",
    "skew_angle",
    "contrast_score",
    "sharpness_score",
    "blur_score",
)

LOCAL_OCR_TOOLS = frozenset({"vietocr", "tesseract", "paddle"})
API_OCR_TOOLS = frozenset({"gemini", "openai", "claude", "deepseek"})


def tool_type_for(tool_name: str) -> Literal["local", "api"]:
    name = tool_name.strip().casefold()
    if name in API_OCR_TOOLS or "api" in name:
        return "api"
    return "local"


def _word_count(text: str) -> int:
    return len([token for token in text.split() if token])


def processing_speed(word_count: int, processing_time: float | None) -> float | None:
    if processing_time is None or processing_time <= 0 or word_count < 0:
        return None
    return round(word_count / processing_time, 6)


def cost_per_1000_words(
    amount: float | None,
    word_count: int,
) -> float | None:
    if amount is None or word_count <= 0 or not math.isfinite(amount) or amount < 0:
        return None
    return round(amount * 1000.0 / word_count, 8)


def _append_csv(
    output_path: Path,
    fieldnames: tuple[str, ...],
    rows: list[dict[str, object]],
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not output_path.exists() or output_path.stat().st_size == 0
    with output_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(fieldnames), extrasaction="ignore")
        if needs_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    return output_path


def append_ocr_metrics(
    output_path: Path,
    rows: list[dict[str, object]],
) -> Path:
    """Append OCR tool comparison rows to a CSV metrics log."""
    normalized: list[dict[str, object]] = []
    for row in rows:
        tool_name = str(row.get("tool_name") or "")
        normalized.append(
            {
                "tool_name": tool_name,
                "tool_type": row.get("tool_type") or tool_type_for(tool_name),
                "model_version": row.get("model_version", ""),
                "language": row.get("language", ""),
                "wer": "" if row.get("wer") is None else row.get("wer"),
                "processing_time": (
                    "" if row.get("processing_time") is None else row.get("processing_time")
                ),
                "processing_speed": (
                    ""
                    if row.get("processing_speed") is None
                    else row.get("processing_speed")
                ),
                "energy_consumption_kwh": (
                    ""
                    if row.get("energy_consumption_kwh") is None
                    else row.get("energy_consumption_kwh")
                ),
                "cost_per_1000_words": (
                    ""
                    if row.get("cost_per_1000_words") is None
                    else row.get("cost_per_1000_words")
                ),
                "status": row.get("status", ""),
                "failure_reason": row.get("failure_reason") or "",
            }
        )
    return _append_csv(output_path, OCR_METRIC_FIELDS, normalized)


def append_image_cut_metrics(
    output_path: Path,
    rows: list[dict[str, object]],
) -> Path:
    """Append page image-quality rows collected during figure cut-out."""
    normalized: list[dict[str, object]] = []
    for row in rows:
        normalized.append(
            {
                "document_name": row.get("document_name", ""),
                "page_number": row.get("page_number", ""),
                "resolution_dpi": (
                    "" if row.get("resolution_dpi") is None else row.get("resolution_dpi")
                ),
                "skew_angle": (
                    "" if row.get("skew_angle") is None else row.get("skew_angle")
                ),
                "contrast_score": (
                    "" if row.get("contrast_score") is None else row.get("contrast_score")
                ),
                "sharpness_score": (
                    ""
                    if row.get("sharpness_score") is None
                    else row.get("sharpness_score")
                ),
                "blur_score": (
                    "" if row.get("blur_score") is None else row.get("blur_score")
                ),
            }
        )
    return _append_csv(output_path, IMAGE_CUT_METRIC_FIELDS, normalized)


def write_page_image_quality_report(
    output_path: Path,
    rows: list[dict[str, object]],
) -> Path:
    """Write a replaceable per-page image-quality report."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(PAGE_IMAGE_QUALITY_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: "" if row.get(field) is None else row.get(field, "")
                    for field in PAGE_IMAGE_QUALITY_FIELDS
                }
            )
    return output_path


def measure_page_image_quality(image_path: Path) -> dict[str, object]:
    """Measure DPI, skew, contrast, sharpness, and blur for one page image."""
    try:
        with Image.open(image_path) as source:
            try:
                source.seek(0)
            except EOFError:
                pass
            dpi_info = source.info.get("dpi")
            resolution_dpi: float | None = None
            if isinstance(dpi_info, tuple) and len(dpi_info) >= 1:
                try:
                    dpi_value = float(dpi_info[0])
                except (TypeError, ValueError):
                    dpi_value = float("nan")
                if math.isfinite(dpi_value) and dpi_value > 0:
                    resolution_dpi = round(dpi_value, 3)
            grayscale = source.convert("L")
            pixels = np.asarray(grayscale, dtype=np.float32)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Cannot measure image quality for {image_path}: {exc}") from exc

    if pixels.size == 0:
        return {
            "resolution_dpi": resolution_dpi,
            "skew_angle": 0.0,
            "contrast_score": 0.0,
            "sharpness_score": 0.0,
            "blur_score": 1.0,
        }

    contrast_score = round(float(pixels.std()) / 255.0, 6)
    # 3x3 Laplacian kernel variance is a common sharpness proxy.
    padded = np.pad(pixels, 1, mode="edge")
    laplacian = (
        -4.0 * padded[1:-1, 1:-1]
        + padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
    )
    sharpness_score = round(float(laplacian.var()), 6)
    blur_score = round(1.0 / (1.0 + sharpness_score), 6)
    skew_angle = round(estimate_skew_degrees(Image.fromarray(pixels.astype(np.uint8))), 3)
    return {
        "resolution_dpi": resolution_dpi,
        "skew_angle": skew_angle,
        "contrast_score": contrast_score,
        "sharpness_score": sharpness_score,
        "blur_score": blur_score,
    }


def ocr_metric_rows_from_report(
    *,
    tool_name: str,
    report_model: str,
    model_version: str,
    language: str | None,
    pages: list[object],
    page_texts: dict[int, str],
    tool_type: str | None = None,
) -> list[dict[str, object]]:
    """Build one OCR metrics row per attempted or blank page."""
    rows: list[dict[str, object]] = []
    resolved_type = tool_type or tool_type_for(tool_name)
    for page in pages:
        page_number = getattr(page, "page_number", None)
        status = getattr(page, "status", None)
        duration = getattr(page, "duration_seconds", None)
        error = getattr(page, "error", None)
        reported_cost = getattr(page, "reported_cost", None)
        text = page_texts.get(page_number, "") if isinstance(page_number, int) else ""
        words = _word_count(text) if status == "success" else 0
        amount = None
        if reported_cost is not None:
            amount = getattr(reported_cost, "amount", None)
        rows.append(
            {
                "tool_name": tool_name or report_model,
                "tool_type": resolved_type,
                "model_version": model_version,
                "language": language or "",
                "wer": None,
                "processing_time": duration,
                "processing_speed": processing_speed(words, duration),
                "energy_consumption_kwh": None,
                "cost_per_1000_words": cost_per_1000_words(
                    float(amount) if isinstance(amount, (int, float)) else None,
                    words,
                ),
                "status": status,
                "failure_reason": error or "",
            }
        )
    return rows
