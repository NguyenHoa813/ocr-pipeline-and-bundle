from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Protocol

from markdown_it import MarkdownIt

_CJK_LANGUAGES = {"zh-Hant"}
_CJK_CHARACTERS = (
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    "。，、；：！？「」『』（）【】《》〈〉…—"
)
_CJK_SPACE_PATTERN = re.compile(
    rf"(?<=[{_CJK_CHARACTERS}])\s+(?=[{_CJK_CHARACTERS}])"
)
_BOX_COORDS = tuple[float, float, float, float]


class _LayoutRegion(Protocol):
    @property
    def type(self) -> str: ...

    @property
    def text(self) -> str: ...

    @property
    def bbox(self) -> list[float] | None: ...


@dataclass(frozen=True)
class TextBox:
    text: str
    bbox: _BOX_COORDS


@dataclass(frozen=True)
class TextLine:
    text: str
    bbox: _BOX_COORDS

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]


@dataclass
class _LineAccumulator:
    boxes: list[TextBox]

    def add(self, box: TextBox) -> None:
        self.boxes.append(box)

    @property
    def bbox(self) -> _BOX_COORDS:
        return union_bbox(box.bbox for box in self.boxes)


def normalize_text(text: str) -> str:
    """Normalize Unicode and OCR spacing without changing wording."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = (
        normalized.replace("\u00a0", " ")
        .replace("\u200b", "")
        .replace("\ufeff", "")
    )
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\s+([,.;:!?])", r"\1", normalized)
    normalized = re.sub(r"(?<=[^\s:]):{2,}", ":", normalized)
    normalized = _CJK_SPACE_PATTERN.sub("", normalized)
    return normalized.strip()


def is_noise_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    return not any(character.isalnum() for character in stripped)


def union_bbox(
    boxes: Iterable[tuple[float, float, float, float]],
) -> _BOX_COORDS:
    coordinates = list(boxes)
    return (
        min(box[0] for box in coordinates),
        min(box[1] for box in coordinates),
        max(box[2] for box in coordinates),
        max(box[3] for box in coordinates),
    )


def join_text_boxes(boxes: list[TextBox], language: str = "vi") -> str:
    parts = [normalize_text(box.text) for box in boxes if box.text.strip()]
    parts = [part for part in parts if part]
    if not parts:
        return ""
    separator = "" if language in _CJK_LANGUAGES else " "
    return normalize_text(separator.join(parts))


def lines_from_boxes(
    boxes: list[TextBox],
    language: str = "vi",
) -> list[TextLine]:
    """Cluster free-form OCR boxes into visual lines in reading order."""
    usable = [
        box
        for box in boxes
        if box.text.strip() and not is_noise_text(box.text)
    ]
    ordered = sorted(
        usable,
        key=lambda box: ((box.bbox[1] + box.bbox[3]) / 2, box.bbox[0]),
    )
    accumulators: list[_LineAccumulator] = []
    for box in ordered:
        target: _LineAccumulator | None = None
        for accumulator in accumulators:
            line_bbox = accumulator.bbox
            overlap = min(line_bbox[3], box.bbox[3]) - max(
                line_bbox[1], box.bbox[1]
            )
            smallest_height = min(
                line_bbox[3] - line_bbox[1],
                box.bbox[3] - box.bbox[1],
            )
            if smallest_height > 0 and overlap / smallest_height >= 0.5:
                target = accumulator
                break
        if target is None:
            accumulators.append(_LineAccumulator([box]))
        else:
            target.add(box)

    lines: list[TextLine] = []
    for accumulator in accumulators:
        line_boxes = sorted(
            accumulator.boxes,
            key=lambda box: (box.bbox[0], box.bbox[1]),
        )
        lines.append(
            TextLine(
                text=join_text_boxes(line_boxes, language),
                bbox=accumulator.bbox,
            )
        )
    lines.sort(key=lambda line: ((line.bbox[1] + line.bbox[3]) / 2, line.bbox[0]))
    return [line for line in lines if line.text]


def lines_to_paragraphs(
    lines: list[TextLine],
) -> list[list[TextLine]]:
    """Split visual lines into paragraphs using gaps and indentation."""
    if not lines:
        return []
    heights = [line.height for line in lines if line.height > 0]
    median_height = statistics.median(heights) if heights else 1.0
    left_edge = min(line.bbox[0] for line in lines)
    paragraphs: list[list[TextLine]] = [[lines[0]]]
    for previous, line in zip(lines, lines[1:]):
        gap = line.bbox[1] - previous.bbox[3]
        indent = line.bbox[0] - left_edge
        previous_indent = previous.bbox[0] - left_edge
        starts_paragraph = (
            gap > max(2.0, 0.55 * median_height)
            or (
                indent > 0.9 * median_height
                and previous_indent < 0.4 * median_height
            )
        )
        if starts_paragraph:
            paragraphs.append([line])
        else:
            paragraphs[-1].append(line)
    return paragraphs


def _join_paragraph_text(lines: list[TextLine], language: str) -> str:
    result = ""
    for line in lines:
        text = normalize_text(line.text)
        if not text:
            continue
        if not result:
            result = text
            continue
        starts_lower = text[0].islower()
        if result.endswith("-") and starts_lower:
            if language in _CJK_LANGUAGES or language == "vi":
                result = result[:-1].rstrip() + " " + text
            else:
                result = result[:-1] + text
        else:
            result += "\n" + text
    return result


def markdown_from_paragraphs(
    paragraphs: list[list[TextLine]],
    language: str = "vi",
) -> str:
    blocks = [_join_paragraph_text(lines, language) for lines in paragraphs]
    return "\n\n".join(block for block in blocks if block)


def format_ocr_markdown(text: str, regions: Sequence[_LayoutRegion]) -> str:
    """Add conservative Markdown structure without changing recognized words."""
    lines = text.splitlines()
    line_counts = Counter(line.strip() for line in lines if line.strip())
    regions_by_text: dict[str, list[_LayoutRegion]] = {}
    for region in regions:
        if region.text.strip():
            regions_by_text.setdefault(region.text.strip(), []).append(region)

    formatted: list[str] = []
    nonempty_index = 0
    fence: str | None = None
    for index, line in enumerate(lines):
        stripped = line.strip()
        fence_match = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            formatted.append(line)
            nonempty_index += 1
            continue
        if not stripped:
            formatted.append(line)
            continue
        if fence is not None or re.match(
            r"^(?:#{1,6}\s|>|[-*+]\s|\d+[.)]\s|[*_`|])", stripped
        ):
            formatted.append(line)
            nonempty_index += 1
            continue
        matching = regions_by_text.get(stripped, [])
        region = (
            next((item for item in matching if item.type == "heading"), matching[0])
            if matching and line_counts[stripped] == 1 else None
        )
        letters = [char for char in stripped if char.isalpha()]
        uppercase = (
            len(letters) >= 3 and any(c.isupper() for c in letters)
            and all(not c.islower() for c in letters)
        )
        short = len(stripped) <= 65 and len(stripped.split()) <= 8
        centered = (
            region is not None and region.bbox is not None
            and len(region.bbox) == 4
            and 0.35 <= (region.bbox[0] + region.bbox[2]) / 2 <= 0.65
            and region.bbox[2] - region.bbox[0] <= 0.65
            and region.bbox[3] < 0.95
        )
        isolated = (
            not regions and (index == 0 or not lines[index - 1].strip())
            and (index + 1 == len(lines) or not lines[index + 1].strip())
        )
        explicit_heading = region is not None and region.type == "heading"
        footer = (
            region is not None
            and (
                region.type == "page_footer"
                or (
                    region.bbox is not None and len(region.bbox) == 4
                    and region.bbox[1] >= 0.96 and len(stripped) <= 50
                )
            )
        )
        if explicit_heading or (short and uppercase and (centered or isolated)):
            if formatted and formatted[-1].strip():
                formatted.append("")
            formatted.append(f"{'#' if nonempty_index == 0 else '##'} {stripped}")
            if index + 1 < len(lines) and lines[index + 1].strip():
                formatted.append("")
        elif footer and not any(char in stripped for char in "*_`"):
            if formatted and formatted[-1].strip():
                formatted.append("")
            formatted.append(f"*{stripped}*")
        else:
            label = re.match(r"^([^\W\d_][^\W\d_ ]{0,23}):(\s+.+)$", stripped, re.UNICODE)
            if label and label.group(1)[0].isupper():
                prefix = line[:len(line) - len(line.lstrip())]
                if formatted and formatted[-1].strip():
                    formatted.append("")
                formatted.append(f"{prefix}**{label.group(1)}:**{label.group(2)}")
                if index + 1 < len(lines) and lines[index + 1].strip():
                    formatted.append("")
            else:
                formatted.append(line)
        nonempty_index += 1
    return "\n".join(formatted)


class _PlainTextHTMLParser(HTMLParser):
    _BLOCKS = {
        "p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "pre",
        "blockquote", "ul", "ol", "li", "table", "tr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.in_table = False
        self.in_cell = False
        self.table_cells = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self.in_table = True
        elif tag == "tr":
            self.table_cells = 0
        if tag in self._BLOCKS or tag == "br":
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            if self.table_cells:
                self.parts.append("\t")
            self.table_cells += 1
            self.in_cell = True
        elif tag == "img":
            self.parts.append(dict(attrs).get("alt") or "")

    def handle_endtag(self, tag: str) -> None:
        if tag == "table":
            self.in_table = False
        elif tag in {"td", "th"}:
            self.in_cell = False
        if tag in self._BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.in_table and not self.in_cell and not data.strip():
            return
        self.parts.append(data)


def markdown_to_plain_text(markdown: str) -> str:
    """Render Markdown as text while retaining link labels and table contents."""
    parser = _PlainTextHTMLParser()
    parser.feed(MarkdownIt("commonmark").enable("table").render(markdown))
    parser.close()
    text = "".join(parser.parts)
    text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)
    return text.strip()


def normalize_box(
    bbox: _BOX_COORDS,
    width: int,
    height: int,
) -> list[float]:
    if width <= 0 or height <= 0:
        raise ValueError("Page dimensions must be positive.")
    x0, y0, x1, y1 = bbox
    return [
        max(0.0, min(1.0, x0 / width)),
        max(0.0, min(1.0, y0 / height)),
        max(0.0, min(1.0, x1 / width)),
        max(0.0, min(1.0, y1 / height)),
    ]
