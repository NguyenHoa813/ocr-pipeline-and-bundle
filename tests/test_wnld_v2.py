import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from ocr_pipeline.evaluate_batch import _wilcoxon, evaluate
from ocr_pipeline.wnld_v2 import character_error_rate, score, serialize, unordered_similarity


class RevisedMetricTests(unittest.TestCase):
    def test_audit_appendix_c_examples(self) -> None:
        reference = "QUẺ BÁC" + "." * 93 + "328"
        table_md = "| A | B | C |\n|---|---|---|\n| 1 | 2 | 3 |"
        table_html = (
            "<table><tr><th>A</th><th>B</th><th>C</th></tr>"
            "<tr><td>1</td><td>2</td><td>3</td></tr></table>"
        )
        cases = [
            ("Quẻ Càn tượng trưng cho trời", "Que\u0309 Ca\u0300n tươ\u0323ng trưng cho trơ\u0300i", False, 1),
            ("hoà thuận, thuỷ chung", "hòa thuận, thủy chung", False, 1),
            ("Quẻ Càn tượng trưng cho trời", "Quẻ Càn tượng trưng cho tr\u200bời", False, 1),
            ('“Kiền” là trời', '"Kiền" là trời', False, 1),
            ("Kiền — trời", "Kiền – trời", False, 1),
            ("Kiền là trời…", "Kiền là trời...", False, 1),
            ("乾，元亨。", "乾,元亨.", False, 1),
            (reference, "QUẺ BÁC" + "." * 100 + "328", True, 1),
            (reference, "QUẺ BẮC" + "." * 93 + "328", True, 0.8),
            (reference, "QUẺ BÁC 328", True, 1),
            ("乾元亨利貞", "乾元亨利真", True, 6 / 7),
            ("乾元亨利貞", "坤牝馬之真", True, 2 / 7),
            ("乾。元亨利貞。", "乾 。 元 亨 利 貞 。", True, 1),
            ("Kiền 乾 là trời", "Kiền乾 là trời", False, 1),
            ("# QUẺ KIỀN", "## QUẺ KIỀN", False, 1),
            ("## KINH VĂN", "**KINH VĂN**", False, 1),
            ("một\nhai\nba", "một\n\nhai\n\nba", False, 1),
            ("## 1. Khái quát về kinh Dịch", "1. Khái quát về kinh Dịch", False, 1),
            ("Quẻ Càn", "```markdown\nQuẻ Càn\n```", True, 1),
            (table_md, table_html, True, 1),
            ("<div>Kiền là trời</div>", "<div>XYZ sai hết</div>", False, 0),
            ("Trinh<sup>1</sup>.", "Trinh¹.", False, 1),
            ("Kiền", "![Hình quẻ Kiền…](img.png)\n\nKiền", False, 1),
        ]
        for index, (truth, prediction, structural, expected) in enumerate(cases, 1):
            with self.subTest(case=index):
                self.assertAlmostEqual(
                    score(truth, prediction, structural=structural)["wnls"],
                    expected,
                )

    def test_leaders_optional_blocks_and_original_spelling_are_distinct(self) -> None:
        for leader in ("....", "· · · ·", "____", "…"):
            with self.subTest(leader=leader):
                self.assertEqual(score(f"Mục {leader} 10", "Mục 10")["wnls"], 1)
        for footnote in ("⁽¹⁾", "¹", "<sup>1</sup>", "<sup>(1)</sup>"):
            with self.subTest(footnote=footnote):
                self.assertEqual(score(f"Chú thích{footnote}", "Chú thích(1)")["wnls"], 1)
        self.assertNotEqual(score("là", "lá")["wnls"], 1)
        self.assertEqual(
            score("a <!--opt-->b c<!--/opt--> d", "a d", structural=True)["wnls"], 1
        )
        self.assertEqual(
            score("a <!--opt-->b c<!--/opt--> d", "a b c d", structural=True)["wnls"], 1
        )
        self.assertLess(score("a <!--opt-->b c<!--/opt--> d", "a b d")["wnls"], 1)
        self.assertAlmostEqual(score("a <!--opt-->a a a a<!--/opt-->", "a a b")["wnls"], 0.4)
        with self.assertRaisesRegex(ValueError, "At most 10"):
            score("<!--opt-->x<!--/opt-->" * 11, "x")

    def test_unordered_comparison_and_character_error_rate(self) -> None:
        self.assertEqual(unordered_similarity("một hai", "hai một"), 1)
        self.assertLess(score("một hai", "hai một")["wnls"], 1)
        self.assertEqual(unordered_similarity("a a b", "a b b"), 2 / 3)
        self.assertEqual(character_error_rate("乾元亨利貞", "乾元亨利真"), 0.2)
        self.assertEqual(character_error_rate("ốx", "ốy"), 0.5)
        self.assertEqual(character_error_rate("a", "abcd"), 3)
        self.assertIsNone(character_error_rate("", "x"))
        self.assertEqual(character_error_rate("", ""), 0)

    def test_single_pair_cli_uses_versioned_metric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "reference.md"
            prediction = root / "prediction.md"
            reference.write_text("Mục ........ 10", encoding="utf-8")
            prediction.write_text("Mục 10", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-m", "ocr_pipeline.wnld", str(reference),
                 str(prediction), "--metric", "v2", "--tokens"],
                check=True, capture_output=True, text=True, encoding="utf-8",
            )
            output = json.loads(result.stdout)
            self.assertEqual(output["metric"], "experimental-v2.1")
            self.assertEqual(output["text"]["wnls"], 1)
            self.assertEqual(output["text_reference_token_stream"], ["mục", "10"])
            reference.write_text("<!--opt-->\nunclosed", encoding="utf-8")
            invalid = subprocess.run(
                [sys.executable, "-m", "ocr_pipeline.wnld", str(reference),
                 str(prediction), "--metric", "v2"],
                capture_output=True, text=True, encoding="utf-8",
            )
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("Unclosed optional", invalid.stderr)

    def test_normalization_and_text_structure_separation(self) -> None:
        equivalent = [
            ("hòa", "hoà"),
            ("Việt", "Vie\u0323\u0302t"),
            ('“chữ”', '"chữ"'),
            ("Mục ........ 10", "Mục 10"),
            ("# một", "## một"),
            ("a\n\nb", "a b"),
            ("`text`", "text"),
            ("![invented caption](figure.png)", ""),
        ]
        for reference, prediction in equivalent:
            with self.subTest(reference=reference):
                self.assertEqual(score(reference, prediction)["wnls"], 1)
        self.assertLess(score("# một", "## một", structural=True)["wnls"], 1)
        self.assertEqual(score("Mục ........ 10", "Sai 10")["wnls"], 0.5)
        self.assertEqual(score("Wait...", "Wait")["wnls"], 1)

    def test_han_characters_and_ordered_lists(self) -> None:
        self.assertEqual(serialize("天地玄黃"), ["天", "地", "玄", "黃"])
        self.assertEqual(score("天地玄黃", "天地人黃")["wnls"], 0.75)
        self.assertEqual(serialize("7. first\n8. second"), ["7", ".", "first", "8", ".", "second"])
        self.assertEqual(serialize("abc天地def"), ["abc", "天", "地", "def"])

    def test_html_tables_and_markdown_tables(self) -> None:
        html = "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"
        markdown = "| A | B |\n|---|---|\n| 1 | 2 |"
        self.assertEqual(score(html, markdown)["wnls"], 1)
        self.assertEqual(score(html, markdown, structural=True)["wnls"], 1)
        inline = serialize("prefix <table><tr><td>A</td></tr></table> suffix", structural=True)
        self.assertIn("[TABLE]", inline)
        self.assertIn("[CELL]", inline)
        self.assertIn("a", inline)

    def test_optional_reference_block(self) -> None:
        reference = "<!--opt-->\nHeader\n<!--/opt-->\n\nMain text"
        for prediction in ("Main text", "Header\n\nMain text"):
            self.assertEqual(score(reference, prediction)["wnls"], 1)
            self.assertEqual(score(reference, prediction, structural=True)["wnls"], 1)
        self.assertLess(score(reference, "Header\n\nMain error")["wnls"], 1)
        with self.assertRaises(ValueError):
            score("<!--opt-->\nHeader", "")
        self.assertEqual(score("text <!--opt-->header<!--/opt-->", "text")["wnls"], 1)
        self.assertLessEqual(score("<!--opt-->\na a\n<!--/opt-->\n\nb", "b a a")["wnld"], 1)

    def test_wilcoxon_known_values_and_zeros(self) -> None:
        self.assertEqual(_wilcoxon([Fraction(1), Fraction(2), Fraction(3)])["p_value"], 0.25)
        self.assertEqual(_wilcoxon([Fraction(0), Fraction(0)])["p_value"], 1)
        self.assertEqual(_wilcoxon([Fraction(1), Fraction(-1)])["p_value"], 1)

    def test_batch_unique_pages_failure_and_frozen_gt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gt.md").write_text("one two", encoding="utf-8")
            (root / "pred.md").write_text("one two", encoding="utf-8")
            digest = hashlib.sha256((root / "gt.md").read_bytes()).hexdigest()
            page = {
                "id": "book-001", "reference": "gt.md", "sha256": digest,
                "categories": ["a", "b"],
                "predictions": {
                    "ok": {"status": "ok", "path": "pred.md"},
                    "bad": {"status": "failed", "error": "timeout"},
                },
            }
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"pages": [page]}), encoding="utf-8")
            evaluate(manifest, root / "report", 2026)
            report = json.loads((root / "report" / "summary.json").read_text(encoding="utf-8"))
            overall = [s for s in report["summaries"] if s["group"] == "__overall__"]
            self.assertEqual({s["engine"]: (s["pages"], s["failed"]) for s in overall}, {"bad": (1, 1), "ok": (1, 0)})
            self.assertNotIn("text_macro_wnls", next(s for s in overall if s["engine"] == "bad"))
            self.assertEqual(next(s for s in overall if s["engine"] == "bad")["text_macro_wnls_failures_zero"], 0)
            self.assertEqual(next(s for s in overall if s["engine"] == "bad")["text_micro_wnls_failures_zero"], 0)
            with (root / "report" / "pages.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)
            (root / "gt.md").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                evaluate(manifest, root / "report", 2026)
            manifest.write_text(json.dumps({"pages": [page, page]}), encoding="utf-8")
            (root / "gt.md").write_text("one two", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                evaluate(manifest, root / "report", 2026)

    def test_batch_micro_macro_intervals_and_paired_pages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pages = []
            for index, (truth, first, second) in enumerate([
                ("a b", "a x", "a b"),
                ("a b c d", "a b c d", "a x c d"),
            ]):
                paths = {}
                for name, text in (("gt", truth), ("first", first), ("second", second)):
                    path = root / f"{name}-{index}.md"
                    path.write_text(text, encoding="utf-8")
                    paths[name] = path
                pages.append({
                    "id": f"book-{index}", "reference": paths["gt"].name,
                    "sha256": hashlib.sha256(paths["gt"].read_bytes()).hexdigest(),
                    "categories": ["all"],
                    "predictions": {
                        name: {"status": "ok", "path": paths[name].name}
                        for name in ("first", "second")
                    },
                })
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"pages": pages, "run_groups": {"model": ["first", "second"]}}), encoding="utf-8")
            evaluate(manifest, root / "report", 123)
            report = json.loads((root / "report" / "summary.json").read_text(encoding="utf-8"))
            overall = next(s for s in report["summaries"] if s["group"] == "__overall__" and s["engine"] == "first")
            self.assertEqual(overall["text_macro_wnls"], 0.75)
            self.assertAlmostEqual(overall["text_micro_wnls"], 5 / 6)
            self.assertEqual(overall["text_macro_ci95"], [0.5, 1.0])
            comparison = next(c for c in report["comparisons"] if c["group"] == "__overall__" and c["mode"] == "text")
            self.assertEqual(comparison["pairs"], 2)
            self.assertEqual(comparison["p_value"], 1.0)
            variation = next(v for v in report["run_variability"] if v["group"] == "__overall__" and v["mode"] == "text")
            self.assertEqual(variation["complete_pages"], 2)
            self.assertAlmostEqual(variation["mean_page_range"], 0.375)
            self.assertAlmostEqual(variation["max_page_range"], 0.5)

    def test_batch_failure_zero_and_cer_are_reported_separately(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pages = []
            for index, truth in enumerate(("乾元亨利貞", "one two")):
                gt = root / f"gt-{index}.md"
                gt.write_text(truth, encoding="utf-8")
                prediction = {"status": "failed", "error": "timeout"}
                if index == 0:
                    pred = root / "pred.md"
                    pred.write_text("乾元亨利真", encoding="utf-8")
                    prediction = {"status": "ok", "path": pred.name}
                pages.append({
                    "id": f"book-{index}", "reference": gt.name,
                    "sha256": hashlib.sha256(gt.read_bytes()).hexdigest(),
                    "categories": ["all"], "predictions": {"model": prediction},
                })
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"pages": pages, "metadata": {"model_id": "test"}}), encoding="utf-8")
            evaluate(manifest, root / "report", 2026)
            report = json.loads((root / "report" / "summary.json").read_text(encoding="utf-8"))
            overall = next(s for s in report["summaries"] if s["group"] == "__overall__")
            self.assertEqual(report["metadata"]["model_id"], "test")
            self.assertEqual(report["manifest_sha256"], hashlib.sha256(manifest.read_bytes()).hexdigest())
            self.assertEqual(overall["text_macro_wnls"], 0.8)
            self.assertEqual(overall["text_macro_wnls_failures_zero"], 0.4)
            self.assertAlmostEqual(overall["text_micro_wnls_failures_zero"], 4 / 7)
            self.assertEqual(report["length_summaries"][0]["reference_length"], "under_30_tokens")
            with (root / "report" / "pages.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(float(rows[0]["cer"]), 0.2)
            self.assertEqual(float(rows[0]["short_token_accuracy"]), 0.8)
            self.assertEqual(rows[1]["cer"], "")
            self.assertEqual(rows[1]["status"], "failed")

    def test_batch_rejects_reference_image_descriptions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            truth = root / "gt.md"
            for placeholder in ("[THIS IS FIGURE: a drawing]", "(Hình quẻ: sáu vạch)", "[Diagram: plot]"):
                with self.subTest(placeholder=placeholder):
                    truth.write_text(placeholder, encoding="utf-8")
                    manifest = root / "manifest.json"
                    manifest.write_text(json.dumps({"pages": [{
                        "id": "p1", "reference": "gt.md",
                        "sha256": hashlib.sha256(truth.read_bytes()).hexdigest(),
                        "categories": ["a"],
                        "predictions": {"model": {"status": "failed", "error": "error"}},
                    }]}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "image-description"):
                        evaluate(manifest, root / "report", 2026)


if __name__ == "__main__":
    unittest.main()
