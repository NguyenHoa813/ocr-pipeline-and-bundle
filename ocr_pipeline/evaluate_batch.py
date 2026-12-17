"""Evaluate a frozen, explicitly enumerated OCR experiment manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import re
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist

from ocr_pipeline.wnld_v2 import character_error_rate, contains_han, score, unordered_similarity

_GT_PLACEHOLDER = re.compile(
    r"\[\s*(?:THIS\s+IS|Diagram)\b|\(\s*Hình\s+(?:vẽ|quẻ)\s*:",
    re.IGNORECASE,
)


def _number(row: dict[str, object], key: str) -> int | float:
    value = row[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"Invalid numeric report field: {key}")
    return value


def _string(row: dict[str, object], key: str) -> str:
    value = row[key]
    if not isinstance(value, str):
        raise ValueError(f"Invalid string report field: {key}")
    return value


def _categories(row: dict[str, object]) -> list[str]:
    value = row["categories"]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("Invalid report categories.")
    return value


def _read_frozen(path: Path, expected: str | None = None) -> tuple[str, str]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None and digest != expected.lower():
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data.decode("utf-8-sig"), digest


def _wilcoxon(differences: list[Fraction]) -> dict[str, object]:
    values = sorted((abs(d), d > 0) for d in differences if d != 0)
    if not values:
        return {"pairs": len(differences), "nonzero_pairs": 0, "p_value": 1.0, "method": "all_zero"}
    ranks: list[int] = []
    positive = 0
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[j][0] == values[i][0]:
            j += 1
        rank_twice = i + 1 + j
        ranks.extend([rank_twice] * (j - i))
        positive += rank_twice * sum(sign for _, sign in values[i:j])
        i = j
    total = sum(ranks)
    extreme = min(positive, total - positive)
    if len(ranks) <= 100:
        counts = [0] * (total + 1)
        counts[0] = 1
        reached = 0
        for rank in ranks:
            for value in range(reached, -1, -1):
                counts[value + rank] += counts[value]
            reached += rank
        p = min(1.0, 2 * sum(counts[:extreme + 1]) / (2 ** len(ranks)))
        method = "exact_sign_flip"
    else:
        variance = sum(rank * rank for rank in ranks) / 4
        z = max(0.0, abs(positive - total / 2) - 1) / math.sqrt(variance)
        p = 2 * (1 - NormalDist().cdf(z))
        method = "normal_sign_flip_continuity_corrected"
    return {"pairs": len(differences), "nonzero_pairs": len(ranks), "p_value": p, "method": method}


def _summary(rows: list[dict[str, object]], seed: int) -> dict[str, object]:
    good = [row for row in rows if row["status"] == "ok"]
    result: dict[str, object] = {
        "pages": len(rows), "scored": len(good), "failed": len(rows) - len(good),
    }
    for mode in ("text", "full"):
        def aggregate(sample: list[dict[str, object]]) -> tuple[float, float]:
            success = [r for r in sample if r["status"] == "ok"]
            failures = [r for r in sample if r["status"] == "failed"]
            macro = sum(_number(r, f"{mode}_wnls") for r in success) / len(sample)
            penalty = sum(_number(r, f"{mode}_failure_denominator") for r in failures)
            distance = sum(_number(r, f"{mode}_distance") for r in success) + penalty
            denominator = sum(_number(r, f"{mode}_denominator") for r in success) + penalty
            return macro, 1 - distance / denominator if denominator else 1.0

        for sample, suffix in ((rows, "_failures_zero"), (good, "")):
            if not sample:
                continue
            macro, micro = aggregate(sample)
            result[f"{mode}_macro_wnls{suffix}"] = macro
            result[f"{mode}_micro_wnls{suffix}"] = micro
            if len(sample) >= 2:
                rng = random.Random(seed)
                samples = [aggregate(rng.choices(sample, k=len(sample))) for _ in range(2000)]
                for index, name in enumerate(("macro", "micro")):
                    distribution = sorted(value[index] for value in samples)
                    result[f"{mode}_{name}_ci95{suffix}"] = [distribution[49], distribution[1949]]
            else:
                result[f"{mode}_macro_ci95{suffix}"] = None
                result[f"{mode}_micro_ci95{suffix}"] = None
    return result


def evaluate(manifest_path: Path, output: Path, seed: int) -> None:
    manifest_text, manifest_hash = _read_frozen(manifest_path)
    manifest = json.loads(manifest_text)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("pages"), list) or not manifest["pages"]:
        raise ValueError("Manifest must contain a nonempty pages array.")
    metadata = manifest.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Manifest metadata must be an object.")
    root = manifest_path.parent
    seen: set[str] = set()
    references: set[Path] = set()
    engines: set[str] | None = None
    rows: list[dict[str, object]] = []
    for page in manifest["pages"]:
        if not isinstance(page, dict):
            raise ValueError("Each page must be an object.")
        page_id, reference, digest = page.get("id"), page.get("reference"), page.get("sha256")
        categories, predictions = page.get("categories"), page.get("predictions")
        if not isinstance(page_id, str) or not page_id or page_id in seen:
            raise ValueError(f"Missing or duplicate page id: {page_id!r}")
        seen.add(page_id)
        if not isinstance(reference, str) or not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"{page_id}: reference and SHA-256 are required.")
        if not isinstance(categories, list) or not categories or any(not isinstance(c, str) or not c or c == "__overall__" for c in categories) or len(set(categories)) != len(categories):
            raise ValueError(f"{page_id}: categories must be unique nonempty strings.")
        if not isinstance(predictions, dict) or not predictions or any(not isinstance(e, str) or not e for e in predictions):
            raise ValueError(f"{page_id}: predictions must be a nonempty engine map.")
        if engines is None:
            engines = set(predictions)
        elif set(predictions) != engines:
            raise ValueError(f"{page_id}: explicitly list every engine, including failures.")
        reference_path = (root / reference).resolve()
        if reference_path in references:
            raise ValueError(f"{page_id}: reference file is already assigned to another page.")
        references.add(reference_path)
        reference_text, reference_hash = _read_frozen(reference_path, digest)
        if _GT_PLACEHOLDER.search(reference_text):
            raise ValueError(f"{page_id}: reference contains a prohibited image-description placeholder.")
        reference_scores = {
            mode: score(reference_text, "", structural=mode == "full")
            for mode in ("text", "full")
        }
        short = reference_scores["text"]["reference_tokens"] < 30
        han = contains_han(reference_text)
        for engine, prediction in predictions.items():
            if not isinstance(prediction, dict) or prediction.get("status") not in {"ok", "failed"}:
                raise ValueError(f"{page_id}/{engine}: status must be ok or failed.")
            row: dict[str, object] = {
                "page_id": page_id, "engine": engine, "categories": categories,
                "status": prediction["status"], "reference_sha256": reference_hash,
                "short_reference": short, "contains_han": han,
            }
            if prediction["status"] == "failed":
                error = prediction.get("error")
                if not isinstance(error, str) or not error:
                    raise ValueError(f"{page_id}/{engine}: failure must include error.")
                row["error"] = error
                for mode in ("text", "full"):
                    reference_length = reference_scores[mode]["reference_tokens"]
                    row[f"{mode}_reference_tokens"] = reference_length
                    row[f"{mode}_failure_denominator"] = max(1, reference_length)
            else:
                path = prediction.get("path")
                if not isinstance(path, str) or not path:
                    raise ValueError(f"{page_id}/{engine}: prediction path is required.")
                text, prediction_hash = _read_frozen(root / path)
                row["prediction_sha256"] = prediction_hash
                row["unordered_token_similarity"] = unordered_similarity(reference_text, text)
                row["cer"] = character_error_rate(reference_text, text) if han else None
                for mode in ("text", "full"):
                    result = score(reference_text, text, structural=mode == "full")
                    row[f"{mode}_reference_tokens"] = result["reference_tokens"]
                    row[f"{mode}_prediction_tokens"] = result["prediction_tokens"]
                    row[f"{mode}_distance"] = result["edit_distance"]
                    row[f"{mode}_denominator"] = result["denominator"]
                    row[f"{mode}_wnls"] = result["wnls"]
                    if mode == "text" and short:
                        reference_tokens = result["reference_tokens"]
                        row["short_token_accuracy"] = (
                            1 - result["edit_distance"] / reference_tokens
                            if reference_tokens else None
                        )
            rows.append(row)
    assert engines is not None
    run_groups = manifest.get("run_groups", {})
    if not isinstance(run_groups, dict):
        raise ValueError("run_groups must be a mapping.")
    for label, runs in run_groups.items():
        if (not isinstance(label, str) or not label or not isinstance(runs, list)
                or len(runs) < 2 or any(not isinstance(run, str) or run not in engines for run in runs)
                or len(set(runs)) != len(runs)):
            raise ValueError(f"{label!r}: run group must contain at least two unique listed engines.")
    groups = ["__overall__"] + sorted({c for row in rows for c in _categories(row)})
    summaries = []
    length_summaries = []
    comparisons = []
    variability = []
    for group in groups:
        selected = [r for r in rows if group == "__overall__" or group in _categories(r)]
        for engine in sorted(engines):
            engine_rows = [r for r in selected if r["engine"] == engine]
            summaries.append({"group": group, "engine": engine, **_summary(engine_rows, seed)})
            for short, label in ((True, "under_30_tokens"), (False, "at_least_30_tokens")):
                length_rows = [r for r in engine_rows if r["short_reference"] == short]
                if length_rows:
                    length_summaries.append({
                        "group": group, "engine": engine, "reference_length": label,
                        **_summary(length_rows, seed),
                    })
        for first, second in itertools.combinations(sorted(engines), 2):
            left = {_string(r, "page_id"): r for r in selected if r["engine"] == first and r["status"] == "ok"}
            right = {_string(r, "page_id"): r for r in selected if r["engine"] == second and r["status"] == "ok"}
            common = sorted(left.keys() & right.keys())
            for mode in ("text", "full"):
                def similarity(row: dict[str, object]) -> Fraction:
                    denominator = int(_number(row, f"{mode}_denominator"))
                    return Fraction(1) - Fraction(int(_number(row, f"{mode}_distance")), denominator) if denominator else Fraction(1)
                differences = [similarity(left[p]) - similarity(right[p]) for p in common]
                stats = _wilcoxon(differences) if differences else {
                    "pairs": 0, "nonzero_pairs": 0, "p_value": None, "method": "no_pairs"
                }
                comparisons.append({"group": group, "first": first, "second": second, "mode": mode, **stats})
        for label, runs in run_groups.items():
            available = {
                (_string(r, "page_id"), _string(r, "engine")): r
                for r in selected if r["engine"] in runs and r["status"] == "ok"
            }
            page_ids = {_string(r, "page_id") for r in selected}
            complete = [p for p in sorted(page_ids) if all((p, run) in available for run in runs)]
            for mode in ("text", "full"):
                ranges = [
                    max(_number(available[p, run], f"{mode}_wnls") for run in runs)
                    - min(_number(available[p, run], f"{mode}_wnls") for run in runs)
                    for p in complete
                ]
                variability.append({
                    "group": group, "engine": label, "runs": runs, "mode": mode,
                    "complete_pages": len(complete),
                    "mean_page_range": sum(ranges) / len(ranges) if ranges else None,
                    "max_page_range": max(ranges) if ranges else None,
                })
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "metric": "experimental-v2.1",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_hash,
        "metadata": metadata,
        "bootstrap_seed": seed,
        "bootstrap_samples": 2000,
        "summaries": summaries,
        "length_summaries": length_summaries,
        "comparisons": comparisons,
        "run_variability": variability,
    }
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = ["page_id", "engine", "categories", "status", "error", "reference_sha256", "prediction_sha256", "short_reference", "short_token_accuracy", "contains_han", "unordered_token_similarity", "cer", "text_reference_tokens", "text_prediction_tokens", "text_distance", "text_denominator", "text_failure_denominator", "text_wnls", "full_reference_tokens", "full_prediction_tokens", "full_distance", "full_denominator", "full_failure_denominator", "full_wnls"]
    with (output / "pages.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "categories": json.dumps(row["categories"], ensure_ascii=False)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    try:
        evaluate(args.manifest, args.output, args.seed)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
