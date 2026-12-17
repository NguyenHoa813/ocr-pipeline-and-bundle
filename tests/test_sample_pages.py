import tempfile
import unittest
from pathlib import Path

from ocr_pipeline.sample_pages import select_samples


class SamplePageTests(unittest.TestCase):
    def test_seed_disjoint_categories_and_shortfall(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for book, category, name, data in (
                ("book-a", "a", "1.tif", b"one"),
                ("book-a", "b", "1.tif", b"one"),
                ("book-a", "a", "2.tif", b"two"),
                ("book-b", "A", "1.tif", b"other book"),
                ("book-b", "extra", "3.tif", b"three"),
                ("book-b", "extra", "4.tif", b"four"),
                ("book-b", "extra", "5.tif", b"five"),
            ):
                path = root / book / category / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            report = select_samples(root, seed=42, minimum=2, random_count=1)
            self.assertEqual(report, select_samples(root, seed=42, minimum=2, random_count=1))
            self.assertEqual(report["source_files"], 7)
            self.assertEqual(report["unique_pages"], 6)
            stratified = report["stratified"]
            random_pages = report["random_from_remainder"]
            self.assertTrue({p["id"] for p in stratified}.isdisjoint(p["id"] for p in random_pages))
            strata = {s["category"]: s for s in report["strata"]}
            self.assertEqual(strata["b"]["available_pages"], 1)
            self.assertEqual(strata["b"]["shortfall"], 1)
            self.assertEqual(strata["a"]["shortfall"], 0)
            self.assertNotIn("A", strata)

    def test_conflicting_same_page_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for category, data in (("a", b"one"), ("b", b"two")):
                path = root / "book" / category / "1.tif"
                path.parent.mkdir(parents=True)
                path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                select_samples(root, seed=1, minimum=1, random_count=1)


if __name__ == "__main__":
    unittest.main()
