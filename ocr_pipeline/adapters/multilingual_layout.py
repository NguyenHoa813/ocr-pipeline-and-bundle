"""Local multilingual Tesseract text with Paddle layout and table geometry."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from ocr_pipeline.adapters.paddle_ocr import (
    PaddleOCRAdapter,
    _TableMarkdownParser,
    _escape_table_text,
)
from ocr_pipeline.adapters.tesseract_ocr import TesseractOCRAdapter
from ocr_pipeline.adapters.text_layout import normalize_text
from ocr_pipeline.adapters.vietocr_layout import _bbox_coverage, merge_text_and_layout
from ocr_pipeline.steps.step4_ocr_pages import LayoutRegion, PageOCRContent, Step4Error


def _box(value: object, width: int, height: int) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise Step4Error("Invalid Paddle table cell coordinates.")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
        raise Step4Error("Invalid Paddle table cell coordinates.")
    x0, y0, x1, y1 = (float(v) for v in value)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise Step4Error("Paddle table cell coordinates are outside the page.")
    return [x0 / width, y0 / height, x1 / width, y1 / height]


def _table_markdowns(
    layout: PageOCRContent, layout_raw: object, text_raw: object,
    width: int, height: int,
) -> tuple[
    dict[int, str],
    dict[int, set[tuple[int, int, int]]],
    list[tuple[int, int, int]],
    dict[tuple[int, int, int], LayoutRegion],
]:
    table_regions = [(i, region) for i, region in enumerate(layout.regions) if region.type == "table"]
    if not table_regions:
        return {}, {}, [], {}
    if not isinstance(layout_raw, dict) or not isinstance(layout_raw.get("result"), dict):
        raise Step4Error("Paddle table geometry is unavailable.")
    result = layout_raw["result"]
    result = result.get("res", result)
    tables = result.get("table_res_list") if isinstance(result, dict) else None
    data = text_raw.get("data") if isinstance(text_raw, dict) else None
    if not isinstance(tables, list) or not isinstance(data, dict):
        raise Step4Error("Table structure or Tesseract word coordinates are unavailable.")
    keys = ("text", "left", "top", "width", "height", "block_num", "par_num", "line_num")
    if any(not isinstance(data.get(key), (list, tuple)) for key in keys):
        raise Step4Error("Tesseract word data is incomplete.")
    if len({len(data[key]) for key in keys}) != 1:
        raise Step4Error("Tesseract word data columns have different lengths.")
    available: list[tuple[_TableMarkdownParser, list[list[float]]]] = []
    for table in tables:
        if not isinstance(table, dict) or not isinstance(table.get("pred_html"), str):
            raise Step4Error("Paddle table structure is unavailable.")
        raw_boxes = table.get("cell_box_list")
        if not isinstance(raw_boxes, list):
            raise Step4Error("Paddle table cells are unavailable.")
        parser = _TableMarkdownParser()
        parser.feed(table["pred_html"])
        parser.close()
        parser.markdown()
        boxes = [_box(box, width, height) for box in raw_boxes]
        if sum(len(row) for row in parser.rows) != len(boxes):
            raise Step4Error("Paddle table cell count does not match its structure.")
        available.append((parser, boxes))
    if len(available) != len(table_regions):
        raise Step4Error("Paddle table structures do not match layout tables.")
    word_items: list[tuple[str, list[float], tuple[int, int, int]]] = []
    for index, value in enumerate(data["text"]):
        word = normalize_text(value) if isinstance(value, str) else ""
        if not word:
            continue
        try:
            left = int(data["left"][index])
            top = int(data["top"][index])
            right = left + int(data["width"][index])
            bottom = top + int(data["height"][index])
            line = (
                int(data["block_num"][index]),
                int(data["par_num"][index]),
                int(data["line_num"][index]),
            )
        except (ValueError, TypeError, OverflowError) as exc:
            raise Step4Error("Tesseract returned invalid word coordinates.") from exc
        word_items.append((word, _box([left, top, right, bottom], width, height), line))
    output: dict[int, str] = {}
    table_lines: dict[int, set[tuple[int, int, int]]] = {}
    trailing_text: dict[tuple[int, int, int], LayoutRegion] = {}
    for region_index, region in table_regions:
        candidates = [
            (sum(_bbox_coverage(box, region.bbox) for box in boxes) / len(boxes), index)
            for index, (_, boxes) in enumerate(available) if boxes
        ]
        if not candidates or max(candidates)[0] < 0.8:
            raise Step4Error("Could not match Paddle cells to a layout table.")
        _, selected = max(candidates)
        parser, boxes = available.pop(selected)
        grouped: list[dict[tuple[int, int, int], list[tuple[float, float, str]]]] = [{} for _ in boxes]
        matched_lines: set[tuple[int, int, int]] = set()
        unmatched_lines: set[tuple[int, int, int]] = set()
        line_words: dict[tuple[int, int, int], list[tuple[bool, str, list[float]]]] = {}
        for word, bbox, line in word_items:
            matches = [(_bbox_coverage(bbox, cell), i) for i, cell in enumerate(boxes)]
            overlap, cell_index = max(matches)
            if overlap >= 0.5:
                matched_lines.add(line)
                line_words.setdefault(line, []).append((True, word, bbox))
                grouped[cell_index].setdefault(line, []).append((bbox[1], bbox[0], word))
            elif _bbox_coverage(bbox, region.bbox) >= 0.5:
                raise Step4Error("A recognized table word could not be assigned to a cell.")
            else:
                unmatched_lines.add(line)
                line_words.setdefault(line, []).append((False, word, bbox))
        mixed = matched_lines & unmatched_lines
        if mixed:
            ordered_matched = list(dict.fromkeys(
                line for _, _, line in word_items if line in matched_lines
            ))
            if len(mixed) != 1 or ordered_matched[-1] not in mixed:
                raise Step4Error("A table text line also contains words outside its cells.")
            line = ordered_matched[-1]
            words = line_words[line]
            first_outside = next(i for i, item in enumerate(words) if not item[0])
            inside, outside = words[:first_outside], words[first_outside:]
            if (
                not inside
                or any(item[0] for item in outside)
                or max(item[2][2] for item in inside) > min(item[2][0] for item in outside)
                or line in trailing_text
            ):
                raise Step4Error("A table text line also contains words outside its cells.")
            boxes_outside = [item[2] for item in outside]
            trailing_text[line] = LayoutRegion(
                type="text",
                text=normalize_text(" ".join(item[1] for item in outside)),
                bbox=[
                    min(box[0] for box in boxes_outside),
                    min(box[1] for box in boxes_outside),
                    max(box[2] for box in boxes_outside),
                    max(box[3] for box in boxes_outside),
                ],
            )
        table_lines[region_index] = matched_lines
        cells: list[str] = []
        for cell in grouped:
            lines = sorted(cell.values(), key=lambda words: (min(w[0] for w in words), min(w[1] for w in words)))
            text = "<br>".join(
                _escape_table_text(" ".join(w[2] for w in sorted(words, key=lambda w: w[1])))
                for words in lines
            )
            cells.append(text)
        offset = 0
        for row in parser.rows:
            row[:] = cells[offset:offset + len(row)]
            offset += len(row)
        output[region_index] = parser.markdown()
    return output, table_lines, list(dict.fromkeys(item[2] for item in word_items)), trailing_text


def _combine(
    text: PageOCRContent, layout: PageOCRContent, table_markdowns: dict[int, str],
    table_lines: dict[int, set[tuple[int, int, int]]], line_keys: list[tuple[int, int, int]],
    trailing_text: dict[tuple[int, int, int], LayoutRegion],
) -> PageOCRContent:
    merged = merge_text_and_layout(text, layout)
    table_for_line: dict[int, int] = {}
    headings: set[int] = set()
    for index, region in enumerate(text.regions):
        candidates = [
            (_bbox_coverage(region.bbox, item.bbox), layout_index)
            for layout_index, item in enumerate(layout.regions)
            if item.type in {"table", "heading"}
        ]
        if candidates:
            coverage, layout_index = max(candidates)
            if coverage >= 0.5:
                if layout.regions[layout_index].type == "table":
                    table_for_line[index] = layout_index
                else:
                    headings.add(index)
    if set(table_markdowns) - set(table_for_line.values()):
        raise Step4Error("A detected table contains no matched OCR text lines.")
    if table_markdowns:
        if len(line_keys) != len(text.regions):
            raise Step4Error("Cannot align Tesseract word lines with OCR text regions.")
        for index, key in enumerate(line_keys):
            word_tables = {table for table, keys in table_lines.items() if key in keys}
            line_table = table_for_line.get(index)
            expected = {line_table} if line_table is not None else set()
            if word_tables != expected:
                raise Step4Error("Table words and OCR text lines do not align.")
    lines: list[str] = []
    region_index = 0
    inserted: set[int] = set()
    heading_count = 0
    for line in text.markdown.splitlines():
        if not line.strip():
            lines.append(line)
            continue
        if region_index >= len(text.regions) or line.strip() != text.regions[region_index].text.strip():
            raise Step4Error("Cannot align Tesseract lines with the OCR transcription.")
        table_index = table_for_line.get(region_index)
        if table_index is not None:
            if table_index not in inserted:
                lines.extend(["", table_markdowns[table_index], ""])
                inserted.add(table_index)
            suffix = trailing_text.get(line_keys[region_index])
            if suffix is not None:
                lines.append(_escape_table_text(suffix.text))
        elif region_index in headings:
            heading_count += 1
            lines.append(f"{'#' if heading_count == 1 else '##'} {line.strip()}")
        else:
            lines.append(line)
        region_index += 1
    if region_index != len(text.regions):
        raise Step4Error("Some OCR text lines could not be aligned.")
    for region in layout.regions:
        if region.type == "table" and region.bbox is not None:
            matched = next((i for i in table_markdowns if layout.regions[i] is region), None)
            if matched is not None:
                merged = replace(merged, regions=[
                    replace(item, text=table_markdowns[matched])
                    if item.type == "table" and item.bbox == region.bbox else item
                    for item in merged.regions
                ])
    return replace(
        merged,
        markdown="\n".join(lines).strip(),
        regions=[*merged.regions, *trailing_text.values()],
        markdown_is_final=True,
    )


class MultilingualLayoutAdapter:
    """Use Tesseract multilingual words and Paddle table/layout coordinates."""

    model_name = "Tesseract multilingual + PaddleOCR layout"

    def __init__(self, language: str = "auto") -> None:
        self.language = language
        # Both engines must use the same unrotated page coordinate frame.
        self._text = TesseractOCRAdapter(language=language, preprocess=False)
        self._layout = PaddleOCRAdapter(language="vi", preprocess=False, render_tables=False)
        self.model_version = f"{self._text.model_version}; {self._layout.model_version} (layout)"
        self.configuration = {
            "text_model": self._text.model_name,
            "text_configuration": self._text.configuration,
            "layout_model": self._layout.model_name,
            "layout_configuration": self._layout.configuration,
        }

    def recognize(self, image_path: Path) -> tuple[PageOCRContent, object]:
        text, text_raw = self._text.recognize(image_path)
        layout_raw: object | None = None
        try:
            layout, layout_raw = self._layout.recognize(image_path)
            with Image.open(image_path) as image:
                width, height = image.size
            tables, table_lines, line_keys, trailing_text = _table_markdowns(
                layout, layout_raw, text_raw, width, height
            )
            combined = _combine(text, layout, tables, table_lines, line_keys, trailing_text)
        except (OSError, UnidentifiedImageError) as exc:
            raise Step4Error(f"Cannot read OCR page image: {image_path}") from exc
        except Step4Error as exc:
            raise Step4Error(
                f"Multilingual layout failed: {exc}",
                {"text_recognition": text_raw, "layout": layout_raw or exc.raw_response},
            ) from exc
        return combined, {"text_recognition": text_raw, "layout": layout_raw}
