import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app import storage
from app.local_ocr import (
    _OcrBox,
    _SerialCandidate,
    _cluster_cards_from_boxes,
    _extract_serial_from_string,
    _is_date_or_non_serial,
    _repair_serial,
)
from app.main import app


class LocalOcrTests(unittest.TestCase):
    def setUp(self):
        self._orig_db = storage.DB_PATH
        self._tmp = tempfile.TemporaryDirectory()
        storage.DB_PATH = Path(self._tmp.name) / "test_local.db"
        storage.init_db()
        self.client = TestClient(app)

    def tearDown(self):
        storage.DB_PATH = self._orig_db
        self._tmp.cleanup()

    def test_date_tokens_are_excluded(self):
        self.assertTrue(_is_date_or_non_serial("01-12-2026"))
        self.assertTrue(_is_date_or_non_serial("01-12-20260"))
        self.assertTrue(_is_date_or_non_serial("THLDRAWDNO1KIZ20Z6"))
        self.assertFalse(_is_date_or_non_serial("85A45110"))
        self.assertIsNone(_extract_serial_from_string("01K122026"))

    def test_prefix_ocr_edge_cases(self):
        # '812IG465215' -> alt_prefixes should include '82G'
        res_82 = _extract_serial_from_string("812IG465215")
        self.assertIsNotNone(res_82)
        self.assertIn("82G", res_82[1])
        # 'M8Q5A6139983' -> '85A', '6139983'
        res_85 = _extract_serial_from_string("M8Q5A6139983")
        self.assertIsNotNone(res_85)
        self.assertEqual(res_85[0], "85A")
        self.assertEqual(res_85[2], "6139983")
        # '80A93521' when stock only has 40A at 93521 -> repairs 80A -> 40A
        box = _OcrBox(0, 0, 50, 20, "80A93521", 0.72, 600, 1000)
        cand = _SerialCandidate(box, "80A93521", "80A", [], "93521", 0.72)
        stk = {"40A": [{"from_num": 93521, "to_num": 93521, "item_code": "M504"}], "80A": [{"from_num": 89722, "to_num": 89722, "item_code": "E504"}]}
        repaired = _repair_serial(cand, [], stk, role="front_tr")
        self.assertEqual(repaired.full, "40A93521")

    def test_serial_repairs_for_trailing_artifact_and_confusable_prefix(self):
        box = _OcrBox(0, 0, 50, 20, "86A505585", 0.74, 576, 1024)
        stock = {
            "86A": [{"from_num": 50500, "to_num": 50599, "item_code": "M10"}],
            "37A": [{"from_num": 11400, "to_num": 11429, "item_code": "M30"}],
            "87A": [{"from_num": 35300, "to_num": 35329, "item_code": "D10"}],
        }
        front = _SerialCandidate(box, "86A50550", "86A", [], "50550", 0.85)
        back = _SerialCandidate(box, "86A505585", "86A", [], "505585", 0.74)
        repaired_back = _repair_serial(back, [front], stock, role="back")
        self.assertEqual(repaired_back.full, "86A50558")

        front_37a = _SerialCandidate(box, "37A11412", "37A", [], "11412", 0.85)
        back_87a = _SerialCandidate(box, "87A1414", "87A", [], "1414", 0.64)
        repaired_37a = _repair_serial(back_87a, [front_37a], stock, role="back")
        self.assertEqual(repaired_37a.full, "37A11414")

    def test_5digit_confusable_repair_and_missing_dear_clustering(self):
        box = _OcrBox(0, 0, 50, 20, "69G24830", 0.72, 600, 1000)
        stock = {
            "69G": [{"from_num": 24300, "to_num": 24349, "item_code": "M5", "to_offset": 4}],
        }
        front_bl = _SerialCandidate(box, "69G24330", "69G", [], "24330", 0.88)
        front_tr_bad = _SerialCandidate(box, "69G24830", "69G", [], "24830", 0.70)
        repaired = _repair_serial(front_tr_bad, [front_bl], stock, role="front_tr")
        self.assertEqual(repaired.full, "69G24330")

        # Card 2 in a 3-card column is missing 'DEAR' (only CRORE + date present);
        # clustering must keep all 3 cards separate instead of swallowing Card 2.
        boxes = [
            _OcrBox(50, 100, 150, 125, "DEAR", 0.9, 600, 1000),
            _OcrBox(180, 150, 250, 175, "CRORE", 0.9, 600, 1000),
            # Card 2 missing DEAR:
            _OcrBox(60, 340, 140, 360, "01-12-2026", 0.9, 600, 1000),
            _OcrBox(180, 390, 250, 415, "CRORE", 0.9, 600, 1000),
            # Card 3:
            _OcrBox(50, 560, 150, 585, "DEAR", 0.9, 600, 1000),
            _OcrBox(180, 620, 250, 645, "CRORE", 0.9, 600, 1000),
        ]
        cards = _cluster_cards_from_boxes(boxes, [], img_w=600, img_h=1000)
        self.assertEqual(len(cards), 3)

    def test_parse_endpoint_local_without_api_key(self):
        sample_dir = Path(__file__).resolve().parent.parent / "sample"
        csv_path = sample_dir / "sample_purchase.csv"
        jpg_path = sample_dir / "dear_sample.jpg"
        self.assertTrue(csv_path.exists())
        self.assertTrue(jpg_path.exists())

        with csv_path.open("rb") as f:
            imp_resp = self.client.post(
                "/api/purchase/import",
                data={"draw_date": "01-12-2026"},
                files={"file": ("sample_purchase.csv", f, "text/csv")},
            )
        self.assertEqual(imp_resp.status_code, 200, imp_resp.text)

        with jpg_path.open("rb") as f:
            resp = self.client.post(
                "/api/parse",
                data={
                    "provider": "local",
                    "model": "rapidocr-onnx-v4",
                    "active_draw_date": "01-12-2026",
                    "enhance_contrast": "true",
                    "auto_crop_verify": "true",
                },
                files={"file": ("dear_sample.jpg", f, "image/jpeg")},
            )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertEqual(data["provider"], "local")
        self.assertEqual(data["model"], "rapidocr-onnx-v4")
        self.assertEqual(len(data["blocks"]), 8)

        got = {
            (b["prefix"], b["from_number"], b["to_number"], b["item_code"])
            for b in data["blocks"]
        }
        expected = {
            ("69G", "24330", "24349", "M5"),
            ("62G", "63550", "63569", "E5"),
            ("86A", "50550", "50559", "M10"),
            ("85A", "45110", "45119", "E10"),
            ("55A", "40045", "40046", "M501"),
            ("40A", "11312", "11314", "E30"),
            ("37A", "11412", "11414", "M30"),
            ("70A", "51155", "51156", "E501"),
        }
        self.assertEqual(got, expected)
