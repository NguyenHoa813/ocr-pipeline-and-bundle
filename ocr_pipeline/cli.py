import argparse
import logging
import sys
import time
from pathlib import Path

from ocr_pipeline.steps.step1_check_batch import (
    BatchCheckError,
    check_batch,
    resolve_scan_folder,
    write_reports,
)
from ocr_pipeline.steps.batch_manifest import (
    ManifestError,
    validate_batch_manifest,
    write_manifest_report,
)
from ocr_pipeline.steps.step2_split_documents import (
    Step2Error,
    ZXingBarcodeDetector,
    split_checked_batch,
    write_split_report,
)
from ocr_pipeline.steps.step3_flag_blank_pages import (
    Step3Error,
    flag_document_blank_pages,
    write_blank_page_report,
)
from ocr_pipeline.steps.metrics_log import append_ocr_metrics
from ocr_pipeline.steps.step4_ocr_pages import (
    Step4Error,
    load_ocr_adapter,
    run_document_ocr,
    write_document_ocr,
)
from ocr_pipeline.steps.step4_1_spellcheck import (
    Step41Error,
    spellcheck_document,
)
from ocr_pipeline.steps.step5_cut_out_images import (
    Step5Error,
    cut_out_document_images,
    write_cut_out_report,
)
from ocr_pipeline.steps.step6_assemble_document import (
    Step6Error,
    assemble_document,
)
from ocr_pipeline.steps.step7_describe_images import (
    GeminiVertexAIAdapter,
    Step7Error,
    describe_document_images,
    write_image_description_report,
)
from ocr_pipeline.steps.step8_quality_check import (
    Step8Error,
    check_document_quality,
    write_quality_report,
)
from ocr_pipeline.steps.step9_local_storage import (
    Step9Error,
    publish_document_bundle,
)
from ocr_pipeline.steps.run_tracking import (
    RUN_ID_PATTERN,
    RunTrackingError,
    new_run_id,
    record_step_run,
)
from ocr_pipeline.self_test import SelfTestError, run_self_test


class _OCRFileHandler(logging.FileHandler):
    def handleError(self, record: logging.LogRecord) -> None:
        raise OSError("Cannot write OCR log file.") from sys.exc_info()[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ocr-pipeline",
        description="Run local OCR pipeline steps.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser(
        "check-batch",
        help="Validate TIFF filenames, page sequences, page count, and box codes.",
    )
    check.add_argument(
        "--batch",
        type=Path,
        required=True,
        help="Batch root containing raw\\, box_list.csv, and optionally config.json.",
    )
    check.add_argument(
        "--box-list",
        type=Path,
        help="Box-list CSV; defaults to <batch>\\box_list.csv.",
    )
    check.add_argument(
        "--kind",
        choices=("folder", "book"),
        help="Unit type when no manifest is supplied (or to enforce one type).",
    )
    check.add_argument(
        "--output",
        type=Path,
        help="Report directory; defaults to <batch>\\work\\step-1-checks.",
    )
    check.add_argument(
        "--manifest",
        type=Path,
        help="Batch manifest; defaults to <batch>\\batch_manifest.yaml when present.",
    )

    split = commands.add_parser(
        "split-documents",
        help="Split checked folders at barcode separator sheets.",
    )
    split.add_argument(
        "--batch",
        type=Path,
        required=True,
        help="Batch root containing raw\\ and step-1 output under work\\.",
    )
    split.add_argument(
        "--check-report",
        type=Path,
        help="Step 1 batch-report.json; defaults to <batch>\\work\\step-1-checks.",
    )
    split.add_argument(
        "--output",
        type=Path,
        help="Report directory; defaults to <batch>\\work\\step-2-documents.",
    )

    blank = commands.add_parser(
        "flag-blank-pages",
        help="Measure dark-pixel share for pages in one split document.",
    )
    blank.add_argument(
        "--batch",
        type=Path,
        required=True,
        help="Batch root containing raw\\ and work\\ pipeline outputs.",
    )
    blank.add_argument(
        "--document-id",
        required=True,
        help="Document ID from Step 2, for example B0012-01-02.",
    )
    blank.add_argument(
        "--dark-pixel-share-threshold",
        type=float,
        required=True,
        help="Pilot-calibrated blank threshold, between 0 and 1.",
    )
    blank.add_argument(
        "--split-report",
        type=Path,
        help="Step 2 report; defaults to <batch>\\work\\step-2-documents.",
    )
    blank.add_argument(
        "--check-report",
        type=Path,
        help="Step 1 report; defaults to <batch>\\work\\step-1-checks.",
    )
    blank.add_argument(
        "--output",
        type=Path,
        help="Output JSON; defaults to <batch>\\work\\step-3-blank-pages"
        "\\<document-id>.json.",
    )

    ocr = commands.add_parser(
        "ocr-document",
        help="OCR each non-blank page using a built-in or installed OCR plugin.",
    )
    ocr.add_argument("--batch", type=Path, required=True)
    ocr.add_argument("--document-id", required=True)
    ocr.add_argument(
        "--model",
        default="vietocr",
        help="OCR plugin name (default: vietocr with Tesseract and Paddle layout).",
    )
    ocr.add_argument(
        "--language",
        default="vi",
        help="Language supported by the selected model (vietocr: vi or "
        "vi+zh-Hant; tesseract: vi, vi+zh-Hant, zh-Hant, zh-Hans, fr, en, ru, auto; "
        "multilingual: auto or a Tesseract language; API models also support auto).",
    )
    ocr.add_argument(
        "--gemini-model",
        default="gemini-4-hydrogen",
        help="Gemini API model ID, used only with --model gemini.",
    )
    ocr.add_argument(
        "--gemini-thinking",
        default="low",
        choices=("low", "medium", "high", "xhigh"),
        help="Gemini thinking level, used only with --model gemini (default: low).",
    )
    ocr.add_argument(
        "--openai-model",
        default="gpt-4.1-mini",
        help="OpenAI vision model ID, used only with --model openai.",
    )
    ocr.add_argument(
        "--claude-model",
        default="claude-sonnet-4-5",
        help="Claude vision model ID, used only with --model claude.",
    )
    ocr.add_argument(
        "--deepseek-model",
        default="deepseek-flash",
        help="DeepSeek vision model ID, used only with --model deepseek.",
    )
    ocr.add_argument("--split-report", type=Path)
    ocr.add_argument("--check-report", type=Path)
    ocr.add_argument("--blank-report", type=Path)
    ocr.add_argument(
        "--output",
        type=Path,
        help="Output folder; defaults to <batch>\\work\\step-4-ocr"
        "\\<document-id>.",
    )

    spellcheck = commands.add_parser(
        "spellcheck-document",
        help="Conservatively correct OCR text without rerunning OCR.",
    )
    spellcheck.add_argument("--batch", type=Path, required=True)
    spellcheck.add_argument("--document-id", required=True)
    spellcheck.add_argument(
        "--ocr-output",
        type=Path,
        help="Step 4 output folder; defaults to <batch>\\work\\step-4-ocr"
        "\\<document-id>.",
    )
    spellcheck.add_argument(
        "--output",
        type=Path,
        help="Output folder; defaults to <batch>\\work\\step-4.1-spellcheck"
        "\\<document-id>.",
    )
    spellcheck.add_argument(
        "--language",
        choices=("vi", "en", "fr", "zh-Hant", "vi+zh-Hant"),
        help="Override the OCR language metadata; otherwise detect conservatively.",
    )
    spellcheck.add_argument(
        "--dictionary-file",
        type=Path,
        help="Local UTF-8 JSON vocabulary and protected domain terms.",
    )
    spellcheck.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.95,
        help="Heuristic auto-correction threshold (default: 0.95).",
    )

    cut = commands.add_parser(
        "cut-out-images",
        help="Crop figures, tables, and graphic-only headers from TIFF pages.",
    )
    cut.add_argument(
        "--batch",
        type=Path,
        required=True,
        help="Batch root containing raw\\ and work\\ pipeline outputs.",
    )
    cut.add_argument(
        "--document-id",
        required=True,
        help="Document ID from Step 2, for example B0012-01-02.",
    )
    cut.add_argument(
        "--ocr-output",
        type=Path,
        help="Step 4 output folder; defaults to <batch>\\work\\step-4-ocr"
        "\\<document-id>.",
    )
    cut.add_argument(
        "--output",
        type=Path,
        help="Output folder; defaults to <batch>\\work\\step-5-images"
        "\\<document-id>.",
    )
    cut.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality for photo regions (1-100; default 95).",
    )

    assemble = commands.add_parser(
        "assemble-document",
        help="Assemble Step 1-5 and optional Step 7 outputs into a final bundle.",
    )
    assemble.add_argument(
        "--batch",
        type=Path,
        required=True,
        help="Batch root containing raw\\ and work\\ pipeline outputs.",
    )
    assemble.add_argument(
        "--document-id",
        required=True,
        help="Document ID from Step 2, for example B0012-01-02.",
    )
    assemble.add_argument(
        "--split-report",
        type=Path,
        help="Step 2 report; defaults to <batch>\\work\\step-2-documents.",
    )
    assemble.add_argument(
        "--check-report",
        type=Path,
        help="Step 1 report; defaults to <batch>\\work\\step-1-checks.",
    )
    assemble.add_argument(
        "--ocr-output",
        type=Path,
        help="Step 4 output folder; defaults to <batch>\\work\\step-4-ocr"
        "\\<document-id>.",
    )
    assemble.add_argument(
        "--spellcheck-output",
        type=Path,
        help="Optional Step 4.1 output; used automatically when its default "
        "folder exists.",
    )
    assemble.add_argument(
        "--image-output",
        type=Path,
        help="Step 5 output folder; defaults to <batch>\\work\\step-5-images"
        "\\<document-id>.",
    )
    assemble.add_argument(
        "--output",
        type=Path,
        help="Bundle folder; defaults to <batch>\\work\\step-6-assemble"
        "\\<document-id>.",
    )
    assemble.add_argument(
        "--description-report",
        type=Path,
        help="Step 7 JSON; defaults to <batch>\\work\\step-7-image-descriptions"
        "\\<document-id>.json when present.",
    )
    assemble.add_argument(
        "--skip-step7",
        action="store_true",
        help="Assemble figures using OCR labels without Step 7 descriptions.",
    )

    describe = commands.add_parser(
        "describe-images",
        help="Describe only Step 5 image crops with Gemini on Vertex AI.",
    )
    describe.add_argument("--batch", type=Path, required=True)
    describe.add_argument("--document-id", required=True)
    describe.add_argument("--project", required=True, help="Google Cloud project ID.")
    describe.add_argument("--location", required=True, help="Vertex AI location.")
    describe.add_argument("--model", default="gemini-4-hydrogen")
    describe.add_argument(
        "--allow-cropped-image-upload",
        action="store_true",
        help="Explicitly confirm Step 5 crops may be sent to Vertex AI.",
    )
    describe.add_argument("--image-folder", type=Path)
    describe.add_argument("--cut-out-report", type=Path)
    describe.add_argument("--output", type=Path)

    quality = commands.add_parser(
        "check-bundle",
        help="Validate bundle structure and report independent OCR page flags.",
    )
    quality.add_argument("--batch", type=Path, required=True)
    quality.add_argument("--document-id", required=True)
    quality.add_argument("--bundle", type=Path)
    quality.add_argument("--ocr-report", type=Path)
    quality.add_argument("--vocabulary-file", type=Path)
    quality.add_argument(
        "--vocabulary-threshold",
        type=float,
        help="Pilot-calibrated minimum vocabulary ratio; requires vocabulary file.",
    )
    quality.add_argument("--output", type=Path)
    quality.add_argument("--flag-log", type=Path)

    publish = commands.add_parser(
        "publish-bundle",
        help="Atomically publish valid bundles or quarantine rejected bundles.",
    )
    publish.add_argument("--batch", type=Path, required=True)
    publish.add_argument("--document-id", required=True)
    publish.add_argument("--bundle", type=Path)
    publish.add_argument("--quality-report", type=Path)
    publish.add_argument("--storage-root", type=Path)

    self_test = commands.add_parser(
        "self-test",
        help="Generate synthetic scans and run all ten stages without cloud access.",
    )
    self_test.add_argument(
        "--output",
        type=Path,
        help="New output directory; defaults to a unique folder in the current directory.",
    )

    for subparser in commands.choices.values():
        subparser.add_argument(
            "--run-id",
            help="Pipeline run ID; auto-generated unless supplied to correlate steps.",
        )

    return parser


def _record_failed_run(args: argparse.Namespace, run_id: str, step: str) -> None:
    batch_root = args.batch.resolve()
    scan_folder = resolve_scan_folder(batch_root)
    default_outputs = {
        "step-1": batch_root / "work" / "step-1-checks",
        "step-2": batch_root / "work" / "step-2-documents",
        "step-3": batch_root / "work" / "step-3-blank-pages",
        "step-4": batch_root / "work" / "step-4-ocr",
        "step-4.1": batch_root / "work" / "step-4.1-spellcheck",
        "step-5": batch_root / "work" / "step-5-images",
        "step-6": batch_root / "work" / "step-6-assemble",
        "step-7": batch_root / "work" / "step-7-image-descriptions",
        "step-8": batch_root / "work" / "step-8-quality",
        "step-9": batch_root / "storage" / "output",
    }
    inputs = [scan_folder]
    if step == "step-1":
        inputs.append(args.box_list or batch_root / "box_list.csv")
        manifest_path = args.manifest or batch_root / "batch_manifest.yaml"
        if manifest_path.exists():
            inputs.append(manifest_path)
    try:
        record_step_run(
            batch_root,
            run_id,
            step,
            "fail",
            inputs,
            [default_outputs[step]],
        )
    except RunTrackingError as exc:
        print(f"ERROR: Could not record failed run: {exc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_id = args.run_id or new_run_id()
    if args.command == "check-batch":
        try:
            batch_root = args.batch.resolve()
            scan_folder = resolve_scan_folder(batch_root)
            box_list = args.box_list or batch_root / "box_list.csv"
            output_folder = (
                args.output or batch_root / "work" / "step-1-checks"
            ).resolve()
            if output_folder.is_relative_to(scan_folder):
                raise BatchCheckError(
                    "Report output must be outside the raw scan folder."
                )
            manifest_path = args.manifest or batch_root / "batch_manifest.yaml"
            manifest_path = manifest_path.resolve()
            if not manifest_path.exists() and args.manifest is None:
                manifest_path = None
            if args.kind is None and manifest_path is None:
                raise BatchCheckError("Provide --kind or --manifest.")
            result = check_batch(scan_folder, box_list, args.kind, manifest_path)
            write_reports(result, output_folder)
            if manifest_path is not None:
                manifest_report, _ = validate_batch_manifest(
                    manifest_path,
                    expected_kind=args.kind,
                    unit_page_counts={
                        (unit.box_code, unit.unit_number): unit.page_count
                        for unit in result.units
                    },
                )
                write_manifest_report(
                    manifest_report,
                    output_folder / "batch-manifest-report.json",
                )
        except (BatchCheckError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            _record_failed_run(args, run_id, "step-1")
            return 2
        except ManifestError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            _record_failed_run(args, run_id, "step-1")
            return 2

        record_step_run(
            batch_root,
            run_id,
            "step-1",
            "pass" if result.status == "pass" else "fail",
            [scan_folder, box_list] + ([manifest_path] if manifest_path else []),
            [output_folder],
            {"kind": args.kind},
        )

        print(
            f"Checked {len(result.units)} unit(s): "
            f"{result.passed_count} passed, {result.failed_count} failed."
        )
        print(f"Reports: {output_folder}")
        return 0 if result.status == "pass" else 1

    if args.command == "split-documents":
        try:
            batch_root = args.batch.resolve()
            scan_folder = resolve_scan_folder(batch_root)
            check_report = args.check_report or (
                batch_root / "work" / "step-1-checks" / "batch-report.json"
            )
            output_folder = (
                args.output or batch_root / "work" / "step-2-documents"
            ).resolve()
            if output_folder.is_relative_to(scan_folder):
                raise Step2Error("Report output must be outside the raw scan folder.")
            result = split_checked_batch(
                batch_root,
                check_report,
                ZXingBarcodeDetector(),
            )
            write_split_report(result, output_folder)
        except (Step2Error, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            _record_failed_run(args, run_id, "step-2")
            return 2

        record_step_run(
            batch_root,
            run_id,
            "step-2",
            "pass" if result.status == "pass" else "fail",
            [scan_folder, check_report],
            [output_folder],
        )
        passed = sum(unit.status == "pass" for unit in result.units)
        skipped = sum(unit.status == "skipped" for unit in result.units)
        failed = sum(unit.status == "fail" for unit in result.units)
        print(
            f"Split {passed} unit(s), skipped {skipped}, failed {failed}."
        )
        print(f"Reports: {output_folder}")
        return 0 if result.status == "pass" else 1

    if args.command == "flag-blank-pages":
        try:
            batch_root = args.batch.resolve()
            scan_folder = resolve_scan_folder(batch_root)
            output_path = (
                args.output
                or batch_root
                / "work"
                / "step-3-blank-pages"
                / f"{args.document_id}.json"
            ).resolve()
            if output_path.is_relative_to(scan_folder):
                raise Step3Error("Blank-page report must be outside raw scans.")
            result = flag_document_blank_pages(
                batch_root,
                args.document_id,
                args.dark_pixel_share_threshold,
                args.split_report,
                args.check_report,
            )
            write_blank_page_report(result, output_path)
        except (Step3Error, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            _record_failed_run(args, run_id, "step-3")
            return 2

        record_step_run(
            batch_root,
            run_id,
            "step-3",
            "pass" if result.status == "pass" else "fail",
            [
                batch_root / "work" / "step-2-documents" / "split-report.json",
                batch_root / "work" / "step-1-checks" / "batch-report.json",
            ],
            [output_path],
            {"dark_pixel_share_threshold": args.dark_pixel_share_threshold},
        )
        blank_count = sum(page.is_blank for page in result.pages)
        print(
            f"Flagged {blank_count} blank page(s) out of {len(result.pages)} "
            f"for {result.document_id}."
        )
        print(f"Report: {output_path}")
        return 0

    if args.command == "ocr-document":
        started = time.perf_counter()
        file_handler: _OCRFileHandler | None = None
        step4_logger = logging.getLogger("ocr_pipeline.steps.step4_ocr_pages")
        file_logger = logging.Logger("ocr_pipeline.external_ocr_run_file")
        log_path: Path | None = None
        try:
            batch_root = args.batch.resolve()
            scan_folder = resolve_scan_folder(batch_root)
            external_model = args.model in {"gemini", "openai", "claude", "deepseek"}
            default_step4 = (
                f"step-4-ocr-{args.model}" if external_model else "step-4-ocr"
            )
            output_folder = (
                args.output or batch_root / "work" / default_step4 / args.document_id
            ).resolve()
            if output_folder.is_relative_to(scan_folder):
                raise Step4Error("OCR output must be outside raw scans.")
            step4_logger.setLevel(logging.INFO)
            step4_logger.propagate = False
            if not step4_logger.handlers:
                handler = logging.StreamHandler()
                handler.setFormatter(
                    logging.Formatter(
                        "%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S",
                    )
                )
                step4_logger.addHandler(handler)
            if not RUN_ID_PATTERN.fullmatch(run_id):
                raise Step4Error(f"Invalid run ID: {run_id}")
            output_folder.mkdir(parents=True, exist_ok=True)
            ocr_log_path = output_folder / f"ocr-{run_id}.log"
            file_handler = _OCRFileHandler(ocr_log_path, encoding="utf-8")
            log_path = ocr_log_path
            file_handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s %(levelname)s %(message)s",
                    datefmt="%H:%M:%S",
                )
            )
            step4_logger.addHandler(file_handler)
            file_logger.addHandler(file_handler)
            provider = {
                "gemini": "Gemini", "openai": "OpenAI", "claude": "Claude",
                "deepseek": "DeepSeek",
            }.get(args.model, args.model)
            file_logger.info("Starting %s OCR run: %s", provider, run_id)
            options = {"language": args.language}
            if args.model == "gemini":
                options["model"] = args.gemini_model
                options["thinking_level"] = args.gemini_thinking
            elif args.model == "openai":
                options["model"] = args.openai_model
            elif args.model == "claude":
                options["model"] = args.claude_model
            elif args.model == "deepseek":
                options["model"] = args.deepseek_model
            adapter = load_ocr_adapter(args.model, **options)
            file_logger.info("Model: %s; version: %s", adapter.model_name, adapter.model_version)
            metrics_log_path = batch_root / "work" / "logs" / "ocr_metrics.csv"
            report, normalized, raw = run_document_ocr(
                batch_root,
                args.document_id,
                adapter,
                args.split_report,
                args.check_report,
                args.blank_report,
            )
            write_document_ocr(
                report,
                normalized,
                raw,
                output_folder,
                tool_name=args.model,
                metrics_log_path=metrics_log_path,
            )
            summary = (
                f"OCR {report.status} for {args.document_id} with {report.model}; "
                f"{len(report.pages)} page(s)."
            )
            file_logger.info(summary)
            file_logger.info("Output: %s", output_folder)
            file_logger.info("Elapsed time: %.3f seconds", time.perf_counter() - started)
            file_logger.info(
                "Token usage: %s",
                report.token_usage if report.token_usage is not None else "not reported",
            )
            file_logger.info("Cost: %s", report.cost)
            file_logger.info("OCR metrics: %s", metrics_log_path)
        except (Step4Error, OSError) as exc:
            if file_handler is not None:
                try:
                    file_logger.error("ERROR: %s", exc)
                    file_logger.info("Elapsed time: %.3f seconds", time.perf_counter() - started)
                    file_logger.info("Token usage: not available; cost: not reported")
                except OSError as log_exc:
                    print(f"ERROR: {log_exc}", file=sys.stderr)
            try:
                metrics_log_path = args.batch.resolve() / "work" / "logs" / "ocr_metrics.csv"
                append_ocr_metrics(
                    metrics_log_path,
                    [
                        {
                            "tool_name": getattr(args, "model", ""),
                            "tool_type": None,
                            "model_version": "",
                            "language": getattr(args, "language", ""),
                            "wer": None,
                            "processing_time": round(time.perf_counter() - started, 3),
                            "processing_speed": None,
                            "energy_consumption_kwh": None,
                            "cost_per_1000_words": None,
                            "status": "failed",
                            "failure_reason": str(exc),
                        }
                    ],
                )
            except OSError:
                pass
            print(f"ERROR: {exc}", file=sys.stderr)
            _record_failed_run(args, run_id, "step-4")
            return 2
        finally:
            if file_handler is not None:
                step4_logger.removeHandler(file_handler)
                file_logger.removeHandler(file_handler)
                file_handler.close()

        record_step_run(
            batch_root,
            run_id,
            "step-4",
            report.status,
            [
                scan_folder,
                args.split_report
                or batch_root / "work" / "step-2-documents" / "split-report.json",
                args.check_report
                or batch_root / "work" / "step-1-checks" / "batch-report.json",
                args.blank_report
                or batch_root
                / "work"
                / "step-3-blank-pages"
                / f"{args.document_id}.json",
            ],
            [output_folder],
            {
                "model": args.model,
                "language": args.language,
                **getattr(adapter, "configuration", {}),
            },
        )
        print(summary)
        print(f"Output: {output_folder}")
        if report.token_usage is not None:
            print(f"Token usage: {report.token_usage}")
        print(f"Cost: {report.cost}")
        if log_path is not None:
            print(f"Log: {log_path}")
        print(f"OCR metrics: {metrics_log_path}")
        return 0 if report.status == "pass" else 1

    if args.command == "spellcheck-document":
        try:
            batch_root = args.batch.resolve()
            source_folder = (
                args.ocr_output
                or batch_root / "work" / "step-4-ocr" / args.document_id
            ).resolve()
            output_folder = (
                args.output
                or batch_root
                / "work"
                / "step-4.1-spellcheck"
                / args.document_id
            ).resolve()
            report = spellcheck_document(
                batch_root,
                args.document_id,
                source_folder,
                output_folder,
                args.language,
                args.dictionary_file,
                args.confidence_threshold,
            )
        except (Step41Error, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            _record_failed_run(args, run_id, "step-4.1")
            return 2

        record_step_run(
            batch_root,
            run_id,
            "step-4.1",
            "pass",
            [source_folder]
            + ([args.dictionary_file] if args.dictionary_file else []),
            [output_folder],
            {
                "language": args.language,
                "confidence_threshold": args.confidence_threshold,
                "dictionary_file": (
                    str(args.dictionary_file.resolve())
                    if args.dictionary_file
                    else None
                ),
            },
        )
        decisions = report.get("decisions")
        assert isinstance(decisions, dict)
        print(
            f"Spell checking completed for {args.document_id}: "
            f"{decisions['AUTO_CORRECT']} auto-correction(s), "
            f"{decisions['KEEP_ORIGINAL']} kept decision(s)."
        )
        print(f"Output: {output_folder}")
        return 0

    if args.command == "cut-out-images":
        try:
            batch_root = args.batch.resolve()
            scan_folder = resolve_scan_folder(batch_root)
            output_folder = (
                args.output
                or batch_root
                / "work"
                / "step-5-images"
                / args.document_id
            ).resolve()
            if output_folder.is_relative_to(scan_folder):
                raise Step5Error("Image output must be outside raw scans.")
            report = cut_out_document_images(
                batch_root,
                args.document_id,
                args.ocr_output,
                output_folder,
                args.jpeg_quality,
            )
            write_cut_out_report(report, output_folder)
        except (Step5Error, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            _record_failed_run(args, run_id, "step-5")
            return 2

        record_step_run(
            batch_root,
            run_id,
            "step-5",
            "pass" if report.status == "pass" else "fail",
            [
                args.ocr_output
                or batch_root / "work" / "step-4-ocr" / args.document_id
            ],
            [output_folder],
            {"jpeg_quality": args.jpeg_quality},
        )
        print(
            f"Cut out {len(report.images)} image(s) for {report.document_id}; "
            f"{len(report.errors)} error(s)."
        )
        print(f"Output: {output_folder}")
        print(f"Image-cut metrics: {batch_root / 'work' / 'logs' / 'image_cut_metrics.csv'}")
        print(
            "Page image quality report: "
            f"{output_folder / 'images' / 'image_quality_report.csv'}"
        )
        return 0 if report.status == "pass" else 1

    if args.command == "assemble-document":
        try:
            batch_root = args.batch.resolve()
            spellcheck_output = args.spellcheck_output
            if spellcheck_output is None:
                default_spellcheck_output = (
                    batch_root
                    / "work"
                    / "step-4.1-spellcheck"
                    / args.document_id
                )
                if default_spellcheck_output.exists():
                    spellcheck_output = default_spellcheck_output
            result = assemble_document(
                batch_root,
                args.document_id,
                args.split_report,
                args.check_report,
                args.ocr_output,
                args.image_output,
                args.output,
                args.description_report,
                args.skip_step7,
                spellcheck_output_folder=spellcheck_output,
            )
        except (Step6Error, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            _record_failed_run(args, run_id, "step-6")
            return 2

        record_step_run(
            batch_root,
            run_id,
            "step-6",
            "pass",
            [
                args.split_report
                or batch_root / "work" / "step-2-documents" / "split-report.json",
                args.check_report
                or batch_root / "work" / "step-1-checks" / "batch-report.json",
                args.ocr_output
                or batch_root / "work" / "step-4-ocr" / args.document_id,
                *(
                    [spellcheck_output]
                    if spellcheck_output is not None
                    else []
                ),
                args.image_output
                or batch_root / "work" / "step-5-images" / args.document_id,
            ]
            + (
                []
                if args.skip_step7
                else [
                    args.description_report
                    or batch_root
                    / "work"
                    / "step-7-image-descriptions"
                    / f"{args.document_id}.json"
                ]
            ),
            [result.output_folder],
        )
        print(
            f"Assembled {result.document_id}: {len(result.pages)} page(s), "
            f"{len(result.images)} image(s)."
        )
        print(f"Bundle: {result.output_folder}")
        return 0

    if args.command == "describe-images":
        if not args.allow_cropped_image_upload:
            print(
                "ERROR: Vertex AI upload is disabled unless "
                "--allow-cropped-image-upload is provided.",
                file=sys.stderr,
            )
            return 2
        batch_root = args.batch.resolve()
        image_folder = (
            args.image_folder
            or batch_root / "work" / "step-5-images" / args.document_id
        ).resolve()
        cut_out_report = (
            args.cut_out_report
            or image_folder / "cut-out-report.json"
        ).resolve()
        output_path = (
            args.output
            or batch_root
            / "work"
            / "step-7-image-descriptions"
            / f"{args.document_id}.json"
        ).resolve()
        try:
            adapter = GeminiVertexAIAdapter(
                project=args.project,
                location=args.location,
                model=args.model,
            )
            report = describe_document_images(
                args.document_id,
                image_folder,
                cut_out_report,
                adapter,
            )
            write_image_description_report(report, output_path)
        except (Step7Error, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            _record_failed_run(args, run_id, "step-7")
            return 2
        record_step_run(
            batch_root,
            run_id,
            "step-7",
            "pass" if report.status == "pass" else "fail",
            [cut_out_report, image_folder],
            [output_path],
            {
                "model": args.model,
                "project": args.project,
                "location": args.location,
                "external_crop_upload_consent": True,
            },
        )
        print(
            f"Described {len(report.images)} image(s); status: {report.status}."
        )
        print(f"Report: {output_path}")
        return 0 if report.status == "pass" else 1

    if args.command == "check-bundle":
        batch_root = args.batch.resolve()
        bundle_folder = (
            args.bundle
            or batch_root / "work" / "step-6-assemble" / args.document_id
        ).resolve()
        ocr_report = (
            args.ocr_report
            or batch_root / "work" / "step-4-ocr" / args.document_id / "ocr-report.json"
        ).resolve()
        output_path = (
            args.output
            or batch_root / "work" / "step-8-quality" / f"{args.document_id}.json"
        ).resolve()
        flag_log_path = (
            args.flag_log
            or batch_root / "work" / "logs" / "flag_log.csv"
        ).resolve()
        try:
            report = check_document_quality(
                bundle_folder=bundle_folder,
                document_id=args.document_id,
                ocr_report_path=ocr_report,
                vocabulary_path=args.vocabulary_file,
                vocabulary_threshold=args.vocabulary_threshold,
                run_id=run_id,
                flag_log_path=flag_log_path,
            )
            write_quality_report(report, output_path)
        except (Step8Error, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            _record_failed_run(args, run_id, "step-8")
            return 2
        record_step_run(
            batch_root,
            run_id,
            "step-8",
            "pass" if report.bundle_status == "pass" else "fail",
            [bundle_folder, ocr_report]
            + ([args.vocabulary_file] if args.vocabulary_file else []),
            [output_path, flag_log_path],
            {"vocabulary_threshold": args.vocabulary_threshold},
        )
        print(
            f"Bundle structural status: {report.bundle_status}; OCR accuracy: "
            f"{report.ocr_accuracy_status}; {len(report.errors)} structural "
            f"error(s), {len(report.page_flags)} page/bundle flag(s)."
        )
        print(f"Report: {output_path}")
        return 0 if report.bundle_status == "pass" else 1

    if args.command == "publish-bundle":
        batch_root = args.batch.resolve()
        bundle_folder = (
            args.bundle
            or batch_root / "work" / "step-6-assemble" / args.document_id
        ).resolve()
        quality_report = (
            args.quality_report
            or batch_root / "work" / "step-8-quality" / f"{args.document_id}.json"
        ).resolve()
        storage_root = (args.storage_root or batch_root / "storage").resolve()
        try:
            result = publish_document_bundle(
                bundle_folder,
                args.document_id,
                quality_report,
                storage_root,
                run_id,
            )
        except (Step9Error, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            _record_failed_run(args, run_id, "step-9")
            return 2
        record_step_run(
            batch_root,
            run_id,
            "step-9",
            "pass" if result.status == "published" else "fail",
            [bundle_folder, quality_report],
            [result.destination, storage_root / "logs"],
        )
        print(f"Bundle {result.status}: {result.destination}")
        return 0 if result.status == "published" else 1

    if args.command == "self-test":
        output_root = (
            args.output
            or Path.cwd() / f"ocr-pipeline-self-test-{run_id}"
        ).resolve()
        try:
            result = run_self_test(output_root, run_id)
        except (
            SelfTestError,
            RunTrackingError,
            BatchCheckError,
            Step2Error,
            Step3Error,
            Step4Error,
            Step5Error,
            Step6Error,
            Step7Error,
            Step8Error,
            Step9Error,
            ManifestError,
            OSError,
        ) as exc:
            print(f"ERROR: Synthetic pipeline test failed: {exc}", file=sys.stderr)
            return 1
        print(
            f"Synthetic end-to-end test passed: {len(result.checks)} checks."
        )
        print(f"Generated data and reports: {result.batch_root.parent}")
        print(f"Published bundle: {result.published_bundle}")
        return 0

    parser.error("unknown command")
    return 2
