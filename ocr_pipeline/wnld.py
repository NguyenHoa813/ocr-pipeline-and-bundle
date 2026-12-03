"""Word-level normalized Levenshtein distance for Markdown documents."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Sequence

from markdown_it import MarkdownIt
from markdown_it.token import Token


_WORD_PATTERN = re.compile(r"\b\w+\b|[^\w\s]", re.UNICODE)
_BLOCK_TAGS = {
    "paragraph": "P",
    "blockquote": "QUOTE",
    "bullet_list": "UL",
    "ordered_list": "OL",
    "list_item": "LI",
    "table": "TABLE",
    "tr": "ROW",
    "th": "CELL",
    "td": "CELL",
}


def _words(text: str) -> list[str]:
    return _WORD_PATTERN.findall(text.lower())


def _inline_tokens(tokens: Sequence[Token]) -> list[str]:
    result: list[str] = []
    for token in tokens:
        if token.type in {"text", "code_inline"}:
            result.extend(_words(token.content))
        elif token.type == "image" and token.children:
            result.extend(_inline_tokens(token.children))
    return result


def serialize_markdown(markdown: str) -> list[str]:
    """Serialize Markdown into canonical structural and lexical tokens."""
    parser = MarkdownIt("commonmark").enable("table")
    result: list[str] = []
    for token in parser.parse(markdown):
        if token.type == "inline":
            result.extend(_inline_tokens(token.children or []))
        elif token.type in {"fence", "code_block"}:
            result.extend(["[CODE]", *_words(token.content), "[/CODE]"])
        elif token.type.endswith(("_open", "_close")):
            if token.hidden:
                continue
            kind, action = token.type.rsplit("_", 1)
            tag = token.tag.upper() if kind == "heading" else _BLOCK_TAGS.get(kind)
            if tag:
                result.append(f"[{'/' if action == 'close' else ''}{tag}]")
    return result


def token_edit_distance(predicted: Sequence[str], reference: Sequence[str]) -> int:
    """Compute unit-cost Levenshtein distance using O(min(n, m)) memory."""
    if len(predicted) < len(reference):
        predicted, reference = reference, predicted
    row = list(range(len(reference) + 1))
    for i, pred_token in enumerate(predicted, start=1):
        previous = row[0]
        row[0] = i
        for j, true_token in enumerate(reference, start=1):
            old = row[j]
            row[j] = min(row[j] + 1, row[j - 1] + 1, previous + (pred_token != true_token))
            previous = old
    return row[-1]


def _normalize_distance(distance: int, predicted_length: int, reference_length: int) -> float:
    denominator = max(predicted_length, reference_length)
    return distance / denominator if denominator else 0.0


def compute_wnld(predicted: Sequence[str], reference: Sequence[str]) -> float:
    """Return W-NLD; two empty token streams have distance zero."""
    return _normalize_distance(
        token_edit_distance(predicted, reference),
        len(predicted),
        len(reference),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Ground-truth Markdown file (UTF-8)")
    parser.add_argument("prediction", type=Path, help="OCR Markdown file (UTF-8)")
    parser.add_argument("--tokens", action="store_true", help="Include canonical token streams in JSON output")
    args = parser.parse_args(argv)
    try:
        reference = serialize_markdown(args.reference.read_text(encoding="utf-8-sig"))
        predicted = serialize_markdown(args.prediction.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError) as exc:
        print(f"Error reading Markdown: {exc}", file=sys.stderr)
        return 2
    distance = token_edit_distance(predicted, reference)
    wnld = _normalize_distance(distance, len(predicted), len(reference))
    output: dict[str, object] = {
        "reference_tokens": len(reference),
        "prediction_tokens": len(predicted),
        "edit_distance": distance,
        "wnld": wnld,
        "wnls": 1.0 - wnld,
    }
    if args.tokens:
        output["reference_token_stream"] = reference
        output["prediction_token_stream"] = predicted
    print(json.dumps(output, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
