"""Experimental, versioned lexical and structural OCR evaluation."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from fractions import Fraction
from html.parser import HTMLParser
from typing import Iterator, Sequence

from markdown_it import MarkdownIt
from markdown_it.token import Token

from ocr_pipeline.wnld import _BLOCK_TAGS, token_edit_distance


_TONE_MARKS = frozenset("\u0300\u0301\u0303\u0309\u0323")
_QUOTES = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"', "…": "...",
    "–": "-", "—": "-", "。": ".", "\u200b": None, "\ufeff": None,
})
_LEADERS = re.compile(r"(?:\.[ \t]*){3,}|(?:·[ \t]*){3,}|(?:_[ \t]*){3,}")
_SUPERSCRIPT_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_SUPERSCRIPT = re.compile(r"⁽([⁰¹²³⁴⁵⁶⁷⁸⁹]+)⁾|([⁰¹²³⁴⁵⁶⁷⁸⁹]+)")
_SUP_TAG = re.compile(r"<sup\s*>\s*\(?\s*(\d+)\s*\)?\s*</sup\s*>", re.IGNORECASE)
_OUTER_FENCE = re.compile(r"\A[ \t]*(`{3,}|~{3,})(?:markdown|md)?[ \t]*\r?\n([\s\S]*?)\r?\n[ \t]*\1[ \t]*\Z", re.IGNORECASE)
_OPTIONAL_MARKER = re.compile(r"<!--\s*(/?)opt\s*-->")


def _normalize(markdown: str) -> str:
    markdown = _SUP_TAG.sub(lambda match: f"({match.group(1)})", markdown)
    markdown = _SUPERSCRIPT.sub(
        lambda match: f"({(match.group(1) or match.group(2)).translate(_SUPERSCRIPT_DIGITS)})",
        markdown,
    )
    markdown = unicodedata.normalize("NFKC", markdown.translate(_QUOTES))
    return _LEADERS.sub(" ", markdown)


def _cjk(character: str) -> bool:
    code = ord(character)
    return (0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF
            or 0xF900 <= code <= 0xFAFF or 0x20000 <= code <= 0x323AF)


def _normalize_word(word: str) -> str:
    # Move a single Vietnamese tone mark to the first vowel of its contiguous
    # vowel run. This makes alternative placements equivalent without removing it.
    decomposed = unicodedata.normalize("NFD", word)
    chars = list(decomposed)
    tones = [i for i, char in enumerate(chars) if char in _TONE_MARKS]
    if len(tones) == 1:
        tone_index = tones[0]
        base_index = tone_index - 1
        while base_index >= 0 and unicodedata.combining(chars[base_index]):
            base_index -= 1
        if base_index >= 0 and chars[base_index] in "aeiouy":
            first = base_index
            while first > 0:
                previous = first - 1
                while previous >= 0 and unicodedata.combining(chars[previous]):
                    previous -= 1
                if previous < 0 or chars[previous] not in "aeiouy":
                    break
                first = previous
            tone = chars.pop(tone_index)
            insert_at = first + 1
            while insert_at < len(chars) and unicodedata.combining(chars[insert_at]):
                insert_at += 1
            chars.insert(insert_at, tone)
    return unicodedata.normalize("NFC", "".join(chars))


def _words(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text.translate(_QUOTES)).lower()
    result: list[str] = []
    word: list[str] = []

    def flush() -> None:
        if word:
            result.append(_normalize_word("".join(word)))
            word.clear()

    for char in text:
        if _cjk(char):
            flush()
            result.append(char)
        elif char.isalnum() or char == "_" or unicodedata.category(char).startswith("M"):
            word.append(char)
        else:
            flush()
            if not char.isspace():
                result.append(char)
    flush()
    return result


class _HTMLTokens(HTMLParser):
    def __init__(self, structural: bool) -> None:
        super().__init__(convert_charrefs=True)
        self.structural = structural
        self.tokens: list[str] = []
        self.table_depth = 0
        self.hidden_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.hidden_depth += 1
        if tag == "table":
            self.table_depth += 1
        if self.table_depth and self.structural and tag in {"table", "tr", "th", "td"}:
            self.tokens.append(f"[{_BLOCK_TAGS[tag]}]")

    def handle_endtag(self, tag: str) -> None:
        if self.table_depth and self.structural and tag in {"table", "tr", "th", "td"}:
            self.tokens.append(f"[/{_BLOCK_TAGS[tag]}]")
        if tag == "table" and self.table_depth:
            self.table_depth -= 1
        if tag in {"script", "style"} and self.hidden_depth:
            self.hidden_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self.hidden_depth:
            self.tokens.extend(_words(data))


def _inline(tokens: Sequence[Token], structural: bool) -> list[str]:
    result: list[str] = []
    html = _HTMLTokens(structural)
    for token in tokens:
        if token.type in {"text", "code_inline"}:
            result.extend(_words(token.content))
        elif token.type == "html_inline":
            html.feed(token.content)
            result.extend(html.tokens)
            html.tokens.clear()
    html.close()
    return result


def serialize(markdown: str, *, structural: bool = False) -> list[str]:
    """Serialize v2 tokens; image descriptions are not printed page text."""
    markdown = _normalize(markdown)
    fence = _OUTER_FENCE.fullmatch(markdown.strip())
    if fence:
        markdown = fence.group(2)
    lines = markdown.splitlines()
    parser = MarkdownIt("commonmark", {"html": True}).enable("table")
    result: list[str] = []
    ordered_starts: list[int | None] = []
    for token in parser.parse(markdown):
        if token.type == "inline":
            result.extend(_inline(token.children or [], structural))
        elif token.type in {"fence", "code_block"}:
            if structural:
                result.append("[CODE]")
            result.extend(_words(token.content))
            if structural:
                result.append("[/CODE]")
        elif token.type == "html_block":
            html = _HTMLTokens(structural)
            html.feed(token.content)
            html.close()
            result.extend(html.tokens)
        elif token.type == "ordered_list_open":
            ordered_starts.append(int(token.attrGet("start") or 1))
            if structural:
                result.append("[OL]")
        elif token.type == "bullet_list_open":
            ordered_starts.append(None)
            if structural:
                result.append("[UL]")
        elif token.type in {"ordered_list_close", "bullet_list_close"}:
            ordered_starts.pop()
            if structural:
                result.append("[/OL]" if token.type == "ordered_list_close" else "[/UL]")
        elif token.type == "list_item_open":
            if structural:
                result.append("[LI]")
            if ordered_starts and ordered_starts[-1] is not None and token.map:
                match = re.match(r"\s*(\d+)([.)])(?:\s|$)", lines[token.map[0]])
                if match:
                    result.extend(match.groups())
        elif token.type.endswith(("_open", "_close")) and structural and not token.hidden:
            kind, action = token.type.rsplit("_", 1)
            tag = token.tag.upper() if kind == "heading" else _BLOCK_TAGS.get(kind)
            if tag:
                result.append(f"[{'/' if action == 'close' else ''}{tag}]")
    return result


def _reference_variants(markdown: str) -> Iterator[str]:
    parts: list[tuple[str, bool]] = []
    active = False
    position = 0
    for marker in _OPTIONAL_MARKER.finditer(markdown):
        if bool(marker.group(1)) != active:
            raise ValueError("Invalid or nested optional block markers.")
        parts.append((markdown[position:marker.start()], active))
        active = not active
        position = marker.end()
    if active:
        raise ValueError("Unclosed optional block.")
    parts.append((markdown[position:], False))
    count = sum(optional for _, optional in parts)
    if count > 10:
        raise ValueError("At most 10 optional blocks per page are supported.")
    for mask in range(1 << count):
        index = 0
        selected: list[str] = []
        for text, optional in parts:
            if not optional:
                selected.append(text)
            else:
                if mask & (1 << index):
                    selected.append(text)
                index += 1
        yield "".join(selected)


def _best_tokens(
    reference: str, prediction: str, structural: bool,
) -> tuple[list[str], list[str], int, int]:
    predicted = serialize(prediction, structural=structural)
    best: tuple[Fraction, int, int, list[str], int] | None = None
    for variant in _reference_variants(reference):
        tokens = serialize(variant, structural=structural)
        distance = token_edit_distance(predicted, tokens)
        denominator = max(len(tokens), len(predicted))
        ratio = Fraction(distance, denominator) if denominator else Fraction(0)
        candidate = (ratio, distance, -len(tokens), tokens, denominator)
        if best is None or candidate[:3] < best[:3]:
            best = candidate
    assert best is not None
    return best[3], predicted, best[1], best[4]


def score(reference: str, prediction: str, *, structural: bool = False) -> dict[str, int | float]:
    """Return unweighted edit counts and normalized similarity for one page."""
    true_tokens, pred_tokens, distance, denominator = _best_tokens(
        reference, prediction, structural
    )
    wnld = distance / denominator if denominator else 0.0
    return {
        "reference_tokens": len(true_tokens),
        "prediction_tokens": len(pred_tokens),
        "edit_distance": distance,
        "denominator": denominator,
        "wnld": wnld,
        "wnls": 1.0 - wnld,
    }


def unordered_similarity(reference: str, prediction: str) -> float:
    """Compare lexical token multisets without considering reading order."""
    predicted = serialize(prediction)
    predicted_counts = Counter(predicted)
    best = 0.0
    for variant in _reference_variants(reference):
        tokens = serialize(variant)
        denominator = max(len(tokens), len(predicted))
        similarity = sum((Counter(tokens) & predicted_counts).values()) / denominator if denominator else 1.0
        best = max(best, similarity)
    return best


def character_error_rate(reference: str, prediction: str) -> float | None:
    """CER over normalized non-whitespace lexical characters, if defined."""
    predicted = "".join(serialize(prediction))
    rates: list[Fraction] = []
    for variant in _reference_variants(reference):
        true_text = "".join(serialize(variant))
        if true_text:
            rates.append(Fraction(token_edit_distance(predicted, true_text), len(true_text)))
        elif not predicted:
            rates.append(Fraction(0))
    return float(min(rates)) if rates else None


def contains_han(markdown: str) -> bool:
    """Whether the normalized lexical reference contains a Han character."""
    return any(
        _cjk(char)
        for variant in _reference_variants(markdown)
        for token in serialize(variant)
        for char in token
    )
