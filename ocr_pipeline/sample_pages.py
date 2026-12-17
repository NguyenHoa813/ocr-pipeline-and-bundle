"""Select disjoint, reproducible samples from book/category/TIFF folders."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import TypedDict


class SamplePage(TypedDict):
    id: str
    book: str
    sha256: str
    categories: list[str]
    paths: list[str]


class Stratum(TypedDict):
    category: str
    available_pages: int
    selected_pages: int
    target: int
    shortfall: int


def select_samples(root: Path, seed: int, minimum: int, random_count: int) -> dict[str, object]:
    if minimum < 1 or random_count < 1:
        raise ValueError("minimum and random-count must be positive.")
    if not root.is_dir():
        raise ValueError(f"Sample directory does not exist: {root}")
    pages: dict[str, SamplePage] = {}
    files = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in {".tif", ".tiff"})
    if not files:
        raise ValueError(f"No TIFF files found in {root}")
    category_spellings: dict[str, Counter[str]] = defaultdict(Counter)
    for path in files:
        relative = path.relative_to(root)
        if len(relative.parts) != 3:
            raise ValueError(f"Expected book/category/image.tif: {relative}")
        category = relative.parts[1]
        category_spellings[category.casefold()][category] += 1
    canonical = {
        key: sorted(counts, key=lambda value: (-counts[value], value))[0]
        for key, counts in category_spellings.items()
    }
    for path in files:
        relative = path.relative_to(root)
        book, category, name = relative.parts
        category = canonical[category.casefold()]
        page_id = f"{book}:{name}"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if page_id not in pages:
            pages[page_id] = {
                "id": page_id, "book": book, "sha256": digest,
                "categories": [], "paths": [],
            }
        page = pages[page_id]
        if page["sha256"] != digest:
            raise ValueError(f"Conflicting images have the same book/page ID: {page_id}")
        categories = page["categories"]
        paths = page["paths"]
        if category not in categories:
            categories.append(category)
        paths.append(str(relative))
    categories = sorted({category for page in pages.values() for category in page["categories"]})
    rng = random.Random(seed)
    selected: set[str] = set()
    strata: list[Stratum] = []
    for category in categories:
        candidates = sorted(page_id for page_id, page in pages.items() if category in page["categories"])
        already_selected = sum(page_id in selected for page_id in candidates)
        remaining = [page_id for page_id in candidates if page_id not in selected]
        rng.shuffle(remaining)
        selected.update(remaining[:max(0, minimum - already_selected)])
        chosen = sum(page_id in selected for page_id in candidates)
        strata.append({
            "category": category, "available_pages": len(candidates),
            "selected_pages": chosen, "target": minimum, "shortfall": max(0, minimum - chosen),
        })
    # Later categories can select a page that also belongs to an earlier one.
    for stratum in strata:
        category = stratum["category"]
        chosen = sum(page_id in selected and category in page["categories"] for page_id, page in pages.items())
        stratum["selected_pages"] = chosen
        stratum["shortfall"] = max(0, minimum - chosen)
    remainder = sorted(set(pages) - selected)
    if len(remainder) < random_count:
        raise ValueError(f"Only {len(remainder)} pages remain for {random_count} random selections.")
    rng.shuffle(remainder)
    random_pages = remainder[:random_count]
    return {
        "seed": seed, "minimum_per_category": minimum, "random_count": random_count,
        "source_directory": str(root.resolve()), "source_files": len(files), "unique_pages": len(pages),
        "strata": strata,
        "stratified": [pages[page_id] for page_id in sorted(selected)],
        "random_from_remainder": [pages[page_id] for page_id in sorted(random_pages)],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--minimum", type=int, default=5)
    parser.add_argument("--random-count", type=int, default=11)
    args = parser.parse_args()
    try:
        report = select_samples(args.source, args.seed, args.minimum, args.random_count)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except (OSError, ValueError) as exc:
        print(f"Sampling failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
