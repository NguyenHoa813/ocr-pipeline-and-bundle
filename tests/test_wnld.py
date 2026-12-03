import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ocr_pipeline.wnld import compute_wnld, serialize_markdown, token_edit_distance


class WordNormalizedLevenshteinTests(unittest.TestCase):
    def test_heading_paragraph_and_typo(self) -> None:
        reference = serialize_markdown("# Executive Summary\n\nTotal invoice amount")
        prediction = serialize_markdown("Executive Summary\n\nTotal invoce amout")
        self.assertEqual(
            reference,
            ["[H1]", "executive", "summary", "[/H1]", "[P]", "total", "invoice", "amount", "[/P]"],
        )
        self.assertEqual(token_edit_distance(prediction, reference), 4)
        self.assertEqual(compute_wnld(prediction, reference), 4 / 9)

    def test_formatting_aliases_and_nested_lists(self) -> None:
        first = "- **Một**\n  - hai\n- ba\n"
        second = "* Một\n  * hai\n* ba\n"
        self.assertEqual(
            serialize_markdown(first),
            ["[UL]", "[LI]", "một", "[UL]", "[LI]", "hai", "[/LI]", "[/UL]",
             "[/LI]", "[LI]", "ba", "[/LI]", "[/UL]"],
        )
        self.assertEqual(compute_wnld(serialize_markdown(first), serialize_markdown(second)), 0)
        self.assertNotEqual(serialize_markdown("- a"), serialize_markdown("1. a"))

    def test_tables_include_header_and_row_cell_boundaries(self) -> None:
        table = "| A | B |\n| --- | --- |\n| 1 | 2 |"
        self.assertEqual(
            serialize_markdown(table),
            ["[TABLE]", "[ROW]", "[CELL]", "a", "[/CELL]", "[CELL]", "b", "[/CELL]",
             "[/ROW]", "[ROW]", "[CELL]", "1", "[/CELL]", "[CELL]", "2", "[/CELL]",
             "[/ROW]", "[/TABLE]"],
        )
        self.assertEqual(
            serialize_markdown(table),
            serialize_markdown("|A|B|\n|---|---|\n|1|2|"),
        )
        self.assertGreater(
            compute_wnld(serialize_markdown(table), serialize_markdown(table.replace("| 1 | 2 |", "| 2 | 1 |"))),
            0,
        )

    def test_quote_code_inline_and_punctuation(self) -> None:
        self.assertEqual(
            serialize_markdown("> Hello, **world**!\n\n```py\nprint(1)\n```"),
            ["[QUOTE]", "[P]", "hello", ",", "world", "!", "[/P]", "[/QUOTE]",
             "[CODE]", "print", "(", "1", ")", "[/CODE]"],
        )
        self.assertEqual(serialize_markdown("`word` ![alt](url)"), ["[P]", "word", "alt", "[/P]"])

    def test_empty_and_unicode(self) -> None:
        self.assertEqual(compute_wnld([], []), 0.0)
        self.assertEqual(compute_wnld(["x"], []), 1.0)
        self.assertEqual(compute_wnld([], ["x"]), 1.0)
        self.assertEqual(serialize_markdown("Việt 乾。"), ["[P]", "việt", "乾", "。", "[/P]"])

    def test_normalization_uses_longer_token_sequence(self) -> None:
        predicted = ["a", "b", "c"]
        reference = ["a"]

        wnld = compute_wnld(predicted, reference)

        self.assertEqual(wnld, 2 / 3)
        self.assertEqual(compute_wnld(reference, predicted), wnld)
        self.assertAlmostEqual(1.0 - wnld, 1 / 3)
        self.assertGreaterEqual(wnld, 0.0)
        self.assertLessEqual(wnld, 1.0)

    def test_reading_order_and_inline_style(self) -> None:
        original = serialize_markdown("# A\n\nOne\n\n# B\n\nTwo")
        reversed_order = serialize_markdown("# B\n\nTwo\n\n# A\n\nOne")
        self.assertGreater(compute_wnld(reversed_order, original), 0)
        self.assertEqual(
            serialize_markdown("A **bold** word.\nNext line"),
            serialize_markdown("A *bold* word. Next line"),
        )

    def test_cli_json_and_read_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.md"
            prediction = root / "prediction.md"
            reference.write_text("Việt invoice amount", encoding="utf-8")
            prediction.write_text("Việt invoce amout", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-m", "ocr_pipeline.wnld", str(reference), str(prediction), "--tokens"],
                capture_output=True, text=True, encoding="utf-8", check=True,
            )
            output = json.loads(result.stdout)
            self.assertEqual(output["edit_distance"], 2)
            self.assertEqual(output["wnld"], 2 / 5)
            self.assertEqual(output["wnls"], 3 / 5)
            self.assertEqual(len(output["reference_token_stream"]), 5)
            self.assertIn("việt", output["reference_token_stream"])
            missing = subprocess.run(
                [sys.executable, "-m", "ocr_pipeline.wnld", str(root / "missing.md"), str(prediction)],
                capture_output=True, text=True, encoding="utf-8",
            )
            self.assertEqual(missing.returncode, 2)
            self.assertIn("Error reading Markdown:", missing.stderr)


if __name__ == "__main__":
    unittest.main()
