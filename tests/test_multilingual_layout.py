import unittest
from dataclasses import replace
from unittest.mock import patch

from ocr_pipeline.adapters.multilingual_layout import MultilingualLayoutAdapter, _combine, _table_markdowns
from ocr_pipeline.adapters.text_layout import markdown_to_plain_text
from ocr_pipeline.steps.step4_ocr_pages import LayoutRegion, PageOCRContent, Step4Error, load_ocr_adapter


class MultilingualLayoutTests(unittest.TestCase):
    def test_registered_adapter_uses_one_coordinate_frame(self) -> None:
        with patch("ocr_pipeline.adapters.multilingual_layout.TesseractOCRAdapter") as text, \
                patch("ocr_pipeline.adapters.multilingual_layout.PaddleOCRAdapter") as layout:
            text.return_value.model_name, text.return_value.model_version = "text", "test"
            layout.return_value.model_name, layout.return_value.model_version = "layout", "test"
            text.return_value.configuration = {}
            layout.return_value.configuration = {}
            adapter = load_ocr_adapter("multilingual", language="auto")
            self.assertIsInstance(adapter, MultilingualLayoutAdapter)
            self.assertEqual(text.call_args.kwargs["language"], "auto")
            self.assertFalse(text.call_args.kwargs["preprocess"])
            self.assertFalse(layout.call_args.kwargs["preprocess"])

    def setUp(self) -> None:
        self.text = PageOCRContent(
            "Title\nB 1\nC 2\nEnd",
            [
                LayoutRegion("text", "Title", [0.1, 0.02, 0.4, 0.1]),
                LayoutRegion("text", "B 1", [0.15, 0.25, 0.75, 0.35]),
                LayoutRegion("text", "C 2", [0.15, 0.55, 0.75, 0.65]),
                LayoutRegion("text", "End", [0.1, 0.85, 0.4, 0.95]),
            ],
        )
        self.layout = PageOCRContent("", [
            LayoutRegion("heading", "", [0.05, 0.0, 0.5, 0.15]),
            LayoutRegion("table", "", [0.1, 0.2, 0.9, 0.8]),
        ])
        self.layout_raw = {"result": {"table_res_list": [{
            "pred_html": "<table><tr><td>wrong</td><td>wrong</td></tr><tr><td>wrong</td><td>wrong</td></tr></table>",
            "cell_box_list": [[10, 20, 50, 50], [50, 20, 90, 50], [10, 50, 50, 80], [50, 50, 90, 80]],
        }]}}
        self.text_raw = {"data": {
            "text": ["Title", "B", "1", "C", "2", "End"],
            "left": [10, 15, 65, 15, 65, 10], "top": [2, 25, 25, 55, 55, 85],
            "width": [30, 10, 10, 10, 10, 30], "height": [8, 10, 10, 10, 10, 10],
            "block_num": [2, 1, 1, 1, 1, 3], "par_num": [1, 1, 1, 1, 1, 1],
            "line_num": [1, 1, 1, 2, 2, 1],
        }}

    def test_tesseract_words_are_mapped_into_paddle_table(self) -> None:
        tables, table_lines, line_keys, trailing_text = _table_markdowns(
            self.layout, self.layout_raw, self.text_raw, 100, 100
        )
        content = _combine(self.text, self.layout, tables, table_lines, line_keys, trailing_text)
        self.assertEqual(
            content.markdown,
            "# Title\n\n|  |  |\n| --- | --- |\n| B | 1 |\n| C | 2 |\n\nEnd",
        )
        self.assertTrue(content.markdown_is_final)
        self.assertNotIn("wrong", content.markdown)
        self.assertEqual(next(r.text for r in content.regions if r.type == "table"), tables[1])

    def test_unmatched_word_or_invalid_table_fails(self) -> None:
        self.text_raw["data"]["left"][1] = 11
        self.text_raw["data"]["width"][1] = 2
        self.layout_raw["result"]["table_res_list"][0]["cell_box_list"][0][0] = 20
        with self.assertRaisesRegex(Step4Error, "assigned to a cell"):
            _table_markdowns(self.layout, self.layout_raw, self.text_raw, 100, 100)
        self.layout_raw["result"]["table_res_list"][0]["cell_box_list"].pop()
        with self.assertRaisesRegex(Step4Error, "cell count"):
            _table_markdowns(self.layout, self.layout_raw, self.text_raw, 100, 100)

    def test_table_line_with_outside_word_fails_instead_of_dropping_it(self) -> None:
        data = self.text_raw["data"]
        data["text"].append("outside")
        for key, value in {
            "left": 92, "top": 25, "width": 5, "height": 10,
            "block_num": 1, "par_num": 1, "line_num": 1,
        }.items():
            data[key].append(value)
        with self.assertRaisesRegex(Step4Error, "outside its cells"):
            _table_markdowns(self.layout, self.layout_raw, self.text_raw, 100, 100)

    def test_table_word_line_mismatch_fails_instead_of_duplicating_text(self) -> None:
        tables, table_lines, line_keys, trailing_text = _table_markdowns(
            self.layout, self.layout_raw, self.text_raw, 100, 100
        )
        self.text.regions[1] = replace(self.text.regions[1], bbox=[0.0, 0.25, 0.15, 0.35])
        with self.assertRaisesRegex(Step4Error, "do not align"):
            _combine(self.text, self.layout, tables, table_lines, line_keys, trailing_text)

    def test_empty_normalized_word_does_not_create_a_line(self) -> None:
        data = self.text_raw["data"]
        data["text"].append("\u200b")
        for key in ("left", "top", "width", "height", "block_num", "par_num", "line_num"):
            data[key].append(0)
        tables, table_lines, line_keys, trailing_text = _table_markdowns(
            self.layout, self.layout_raw, self.text_raw, 100, 100
        )
        self.assertIn("| B | 1 |", _combine(
            self.text, self.layout, tables, table_lines, line_keys, trailing_text
        ).markdown)

    def test_table_words_are_escaped_as_literal_markdown(self) -> None:
        self.text_raw["data"]["text"][1] = "**B**"
        tables, _, _, _ = _table_markdowns(
            self.layout, self.layout_raw, self.text_raw, 100, 100
        )
        self.assertIn("**B**", markdown_to_plain_text(tables[1]))

    def test_trailing_word_on_last_table_line_is_preserved_once(self) -> None:
        data = self.text_raw["data"]
        data["text"].append("#")
        for key, value in {
            "left": 92, "top": 55, "width": 5, "height": 10,
            "block_num": 1, "par_num": 1, "line_num": 2,
        }.items():
            data[key].append(value)
        self.text = replace(
            self.text,
            markdown="Title\nB 1\nC 2 #\nEnd",
            regions=[
                *self.text.regions[:2],
                replace(self.text.regions[2], text="C 2 #", bbox=[0.15, 0.55, 0.97, 0.65]),
                self.text.regions[3],
            ],
        )
        tables, table_lines, line_keys, trailing_text = _table_markdowns(
            self.layout, self.layout_raw, self.text_raw, 100, 100
        )
        content = _combine(self.text, self.layout, tables, table_lines, line_keys, trailing_text)
        self.assertIn("| C | 2 |\n\n\\#\nEnd", content.markdown)
        self.assertEqual(markdown_to_plain_text(content.markdown).count("#"), 1)
        self.assertEqual(sum(region.text == "#" for region in content.regions), 1)


if __name__ == "__main__":
    unittest.main()
