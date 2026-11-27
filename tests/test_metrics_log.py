import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from ocr_pipeline.steps.metrics_log import (
    IMAGE_CUT_METRIC_FIELDS,
    OCR_METRIC_FIELDS,
    append_image_cut_metrics,
    append_ocr_metrics,
    measure_page_image_quality,
    processing_speed,
    tool_type_for,
)
from ocr_pipeline.steps.step4_ocr_pages import (
    DocumentOCRReport,
    PageOCRContent,
    PageOCRResult,
    write_document_ocr,
)
from ocr_pipeline.steps.step5_cut_out_images import cut_out_document_images


class MetricsLogTests(unittest.TestCase):
    def test_tool_type_and_processing_speed(self) -> None:
        self.assertEqual(tool_type_for("vietocr"), "local")
        self.assertEqual(tool_type_for("gemini"), "api")
        self.assertEqual(processing_speed(100, 2.0), 50.0)
        self.assertIsNone(processing_speed(100, 0))

    def test_append_ocr_metrics_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "ocr_metrics.csv"
            append_ocr_metrics(
                path,
                [
                    {
                        "tool_name": "vietocr",
                        "tool_type": "local",
                        "model_version": "vgg_seq2seq",
                        "language": "vi",
                        "wer": None,
                        "processing_time": 1.5,
                        "processing_speed": 10.0,
                        "energy_consumption_kwh": None,
                        "cost_per_1000_words": None,
                        "status": "success",
                        "failure_reason": "",
                    }
                ],
            )
            with path.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(list(rows[0].keys()), list(OCR_METRIC_FIELDS))
            self.assertEqual(rows[0]["tool_name"], "vietocr")
            self.assertEqual(rows[0]["wer"], "")
            self.assertEqual(rows[0]["status"], "success")

    def test_write_document_ocr_appends_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output = root / "ocr-out"
            metrics = root / "ocr_metrics.csv"
            report = DocumentOCRReport(
                schema_version=1,
                document_id="B0012-01-01",
                model="Tesseract OCR",
                model_version="5",
                status="pass",
                pages=[
                    PageOCRResult(
                        page_number=1,
                        file="B0012/01/B0012-01-00001.tif",
                        status="success",
                        markdown_file="pages/page-00001.md",
                        raw_output_file=None,
                        duration_seconds=2.0,
                    )
                ],
                language="vi",
            )
            write_document_ocr(
                report,
                {1: PageOCRContent(markdown="# một hai\n\n**ba** bốn", regions=[])},
                {},
                output,
                tool_name="tesseract",
                metrics_log_path=metrics,
            )
            with metrics.open(encoding="utf-8", newline="") as metrics_file:
                rows = list(csv.DictReader(metrics_file))
            self.assertEqual(rows[0]["tool_name"], "tesseract")
            self.assertEqual(rows[0]["tool_type"], "local")
            self.assertEqual(rows[0]["processing_speed"], "2.0")

    def test_image_quality_and_cut_out_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            batch = Path(temporary_directory) / "batch"
            raw_unit = batch / "raw" / "B0012" / "01"
            raw_unit.mkdir(parents=True)
            image = Image.new("L", (200, 100), 255)
            draw = ImageDraw.Draw(image)
            draw.rectangle((20, 20, 180, 80), fill=0)
            page_path = raw_unit / "B0012-01-00001.tif"
            image.save(page_path, dpi=(300, 300))

            quality = measure_page_image_quality(page_path)
            self.assertIn("resolution_dpi", quality)
            self.assertGreater(quality["contrast_score"], 0)
            self.assertGreater(quality["sharpness_score"], 0)
            self.assertGreater(quality["blur_score"], 0)
            self.assertLessEqual(quality["blur_score"], 1)

            ocr_folder = batch / "work" / "step-4-ocr" / "B0012-01-01"
            pages_folder = ocr_folder / "pages"
            pages_folder.mkdir(parents=True)
            (ocr_folder / "ocr-report.json").write_text(
                """{
  "schema_version": 1,
  "document_id": "B0012-01-01",
  "status": "pass",
  "pages": [
    {
      "page_number": 1,
      "file": "B0012/01/B0012-01-00001.tif",
      "status": "success",
      "markdown_file": "pages/page-00001.md",
      "raw_output_file": null
    }
  ]
}
""",
                encoding="utf-8",
            )
            (pages_folder / "page-00001.json").write_text(
                """{
  "page_number": 1,
  "status": "success",
  "regions": []
}
""",
                encoding="utf-8",
            )
            cut_out_document_images(batch, "B0012-01-01")
            metrics_path = batch / "work" / "logs" / "image_cut_metrics.csv"
            with metrics_path.open(encoding="utf-8", newline="") as metrics_file:
                rows = list(csv.DictReader(metrics_file))
            self.assertEqual(list(rows[0].keys()), list(IMAGE_CUT_METRIC_FIELDS))
            self.assertEqual(rows[0]["document_name"], "B0012-01-01")
            self.assertEqual(rows[0]["page_number"], "1")
            self.assertTrue(rows[0]["contrast_score"])

            append_image_cut_metrics(
                metrics_path,
                [
                    {
                        "document_name": "B0012-01-01",
                        "page_number": 2,
                        "resolution_dpi": 300,
                        "skew_angle": 0.0,
                        "contrast_score": 0.1,
                        "sharpness_score": 10.0,
                        "blur_score": 0.09,
                    }
                ],
            )
            with metrics_path.open(encoding="utf-8", newline="") as metrics_file:
                self.assertEqual(sum(1 for _ in metrics_file) - 1, 2)


if __name__ == "__main__":
    unittest.main()
