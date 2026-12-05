import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

from app import storage
from app.main import app


class ApiTests(unittest.TestCase):
    def setUp(self):
        self._orig_db = storage.DB_PATH
        self._tmp = tempfile.TemporaryDirectory()
        storage.DB_PATH = Path(self._tmp.name) / "test_api.db"
        storage.init_db()
        self.client = TestClient(app)

    def tearDown(self):
        storage.DB_PATH = self._orig_db
        self._tmp.cleanup()

    def test_health_and_sample_demo(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ok"])
        self.assertTrue(r.json()["sample_available"])

        demo = self.client.post("/api/sample-demo")
        self.assertEqual(demo.status_code, 200)
        body = demo.json()
        self.assertEqual(body["summary"]["total_blocks"], 8)
        self.assertEqual(body["summary"]["total_tickets"], 60)
        self.assertEqual(body["summary"]["verified_blocks"], 8)

    def test_exports(self):
        demo = self.client.post("/api/sample-demo").json()
        blocks = demo["blocks"]

        csv_r = self.client.post("/api/export/csv", json={"blocks": blocks})
        self.assertEqual(csv_r.status_code, 200)
        self.assertIn("69G", csv_r.text)

        xlsx_r = self.client.post("/api/export/xlsx", json={"blocks": blocks})
        self.assertEqual(xlsx_r.status_code, 200)
        self.assertGreater(len(xlsx_r.content), 2000)

        wa_r = self.client.post("/api/export/whatsapp", json={"blocks": blocks})
        self.assertEqual(wa_r.status_code, 200)
        self.assertIn("69G 24330 - 24345 (16)", wa_r.json()["text"])


if __name__ == "__main__":
    unittest.main()
