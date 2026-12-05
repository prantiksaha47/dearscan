import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app import storage
from app.item_rules import get_item_rule, subtract_intervals
from app.main import app


class StockDespatchTests(unittest.TestCase):
    def setUp(self):
        self._orig_db = storage.DB_PATH
        self._tmp = tempfile.TemporaryDirectory()
        storage.DB_PATH = Path(self._tmp.name) / "test.db"
        storage.init_db()
        self.client = TestClient(app)

    def tearDown(self):
        storage.DB_PATH = self._orig_db
        self._tmp.cleanup()

    def test_item_rules_and_intervals(self):
        r5 = get_item_rule("M5")
        self.assertEqual((r5.to_offset, r5.multiplier), (4, 5))
        r10 = get_item_rule("E10")
        self.assertEqual((r10.to_offset, r10.multiplier), (1, 10))
        r501 = get_item_rule("M501")
        self.assertEqual((r501.to_offset, r501.multiplier), (0, 50))
        r502 = get_item_rule("M502")
        self.assertEqual((r502.to_offset, r502.multiplier), (0, 100))

        rem = subtract_intervals([(24300, 24399)], [(24330, 24349)])
        self.assertEqual(rem, [(24300, 24329), (24350, 24399)])

    def test_purchase_import_match_despatch_sweep_and_export(self):
        # 1. Load sample stock & sellers
        r_stock = self.client.post("/api/sample-stock")
        self.assertEqual(r_stock.status_code, 200)
        self.assertEqual(r_stock.json()["imported_rows"], 8)

        # 2. Run demo parse against sample stock -> should assign Item Codes + apply +4/+1
        demo = self.client.post("/api/sample-demo?active_draw_date=01-12-2026").json()
        blocks = demo["blocks"]
        self.assertEqual(len(blocks), 8)

        b1 = blocks[0]  # 69G 24330 -> visible 24345 -> M5 (+4) -> 24349
        self.assertEqual(b1["item_code"], "M5")
        self.assertEqual(b1["visible_to_number"], "24345")
        self.assertEqual(b1["to_number"], "24349")
        self.assertEqual(b1["unique_nos"], 20)
        self.assertEqual(b1["ticket_count"], 100)
        self.assertEqual(b1["stock_status"], "matched")

        b2 = blocks[1]  # 86A 50550 -> visible 50558 -> M10 (+1) -> 50559
        self.assertEqual(b2["item_code"], "M10")
        self.assertEqual(b2["visible_to_number"], "50558")
        self.assertEqual(b2["to_number"], "50559")
        self.assertEqual(b2["unique_nos"], 10)
        self.assertEqual(b2["ticket_count"], 100)
        self.assertEqual(b2["stock_status"], "matched")

        # 3. Save to Seller BI
        save_r = self.client.post(
            "/api/despatches/save",
            json={"draw_date": "01-12-2026", "seller_code": "BI", "blocks": blocks},
        )
        self.assertEqual(save_r.status_code, 200)
        self.assertEqual(save_r.json()["saved_count"], 8)

        # 4. Re-running demo parse now flags all 8 blocks as overlapping Seller BI
        demo2 = self.client.post("/api/sample-demo?active_draw_date=01-12-2026").json()
        self.assertTrue(all(b["stock_status"] == "overlap" for b in demo2["blocks"]))

        # 5. Sweep remaining stock to Seller MS
        sweep_r = self.client.post(
            "/api/despatches/sweep",
            json={"draw_date": "01-12-2026", "target_seller_code": "MS"},
        )
        self.assertEqual(sweep_r.status_code, 200)
        ov = sweep_r.json()["overview"]
        self.assertEqual(ov["remaining_qty"], 0)
        self.assertEqual(ov["dispatched_qty"], ov["stock_qty"])

        # 6. Export exact Despatch CSV & XLSX
        csv_r = self.client.get("/api/export/despatch-csv?draw_date=01-12-2026")
        self.assertEqual(csv_r.status_code, 200)
        self.assertIn("Seller Code,Stockist Name,Lines,Unique Nos.,Qty", csv_r.text)
        self.assertIn("M5,69G,24330,24349,100", csv_r.text)
        self.assertIn("M10,86A,50550,50559,100", csv_r.text)

        xlsx_r = self.client.get("/api/export/despatch-xlsx?draw_date=01-12-2026&day_name=Sunday")
        self.assertEqual(xlsx_r.status_code, 200)
        self.assertIn('filename="Sunday.xlsx"', xlsx_r.headers.get("content-disposition", ""))

        import io
        from openpyxl import load_workbook
        wb = load_workbook(io.BytesIO(xlsx_r.content))
        self.assertEqual(wb.sheetnames, ["Sunday", "BI", "A", "MS"])

        ws_sum = wb["Sunday"]
        sum_rows = list(ws_sum.iter_rows(values_only=True))
        self.assertEqual(sum_rows[0], ("Seller Code", "Stockist Name", "Lines", "Unique Nos.", "Qty"))
        self.assertEqual(sum_rows[-1][0], "Total")

        ws_bi = wb["BI"]
        bi_rows = list(ws_bi.iter_rows(values_only=True))
        self.assertEqual(bi_rows[0], ("Type", "Group", "From", "To", "Qty"))
        self.assertIn(("M5", "69G", 24330, 24349, 100), bi_rows)
        self.assertIn(("M10", "86A", 50550, 50559, 100), bi_rows)
        self.assertEqual(bi_rows[-1], ("Total", None, None, None, 780))

        ws_a = wb["A"]
        a_rows = list(ws_a.iter_rows(values_only=True))
        self.assertEqual(a_rows, [("Type", "Group", "From", "To", "Qty"), ("Total", None, None, None, 0)])

        # 7. Clear day stock & despatches -> Sellers must remain permanently!
        clr = self.client.delete("/api/day?draw_date=01-12-2026")
        self.assertEqual(clr.status_code, 200)
        clr_ov = clr.json()["overview"]
        self.assertEqual(clr_ov["stock_qty"], 0)
        self.assertEqual(clr_ov["dispatched_qty"], 0)
        sellers_after = self.client.get("/api/sellers").json()["sellers"]
        self.assertEqual(len(sellers_after), 3)

    def test_real_erp_headerless_purchase_csv_import(self):
        erp_csv = (
            "SM,116522,0,30/11/2026,2WY2,D057,01/12/2026,57,34A,34 35 36,M64HqZXlRfZnzGS4gTxcZw==,67820,67822,90,30,7.000000,630.000000,,,,,\n"
            "SM,115745,28,27/11/2026,2WY2,D057,01/12/2026,57,37A,37 38 39,ABCDEGHJKL,11400,11439,1200,30,7.000000,8400.000000,,,,,\n"
            "SM,115747,30,27/11/2026,2WX2,D057,01/12/2026,57,40A,40 41 42,ABCDEGHJKL,11300,11334,1050,30,7.000000,7350.000000,,,,,\n"
            "SM,115754,37,27/11/2026,5WY2,D057,01/12/2026,57,40A,40 41,ABCDEGHJKL,90253,90253,200,200,7.000000,1400.000000,,,,,\n"
            "SM,115751,34,27/11/2026,4WY2,D057,01/12/2026,57,50A,50 51,ABCDEGHJKL,70944,70945,200,100,7.000000,1400.000000,,,,,\n"
            "SM,115748,31,27/11/2026,3WY2,D057,01/12/2026,57,55A,55 56,ABCDEGHJKL,40040,40059,1000,50,7.000000,7000.000000,,,,,\n"
            "SM,115741,23,27/11/2026,WX2,D057,01/12/2026,57,62G,62,GHJKL,63400,63999,3000,5,7.000000,21000.000000,,,,,\n"
            "SM,115739,20,27/11/2026,WY2,D057,01/12/2026,57,69G,69,GHJKL,24000,24499,2500,5,7.000000,17500.000000,,,,,\n"
            "SM,115750,33,27/11/2026,3WX2,D057,01/12/2026,57,70A,70 71,ABCDEGHJKL,51150,51169,1000,50,7.000000,7000.000000,,,,,\n"
            "SM,115753,36,27/11/2026,4WX2,D057,01/12/2026,57,70A,70 71,ABCDEGHJKL,19500,19503,400,100,7.000000,2800.000000,,,,,\n"
            "SM,115755,38,27/11/2026,5WX2,D057,01/12/2026,57,80A,80 81,ABCDEGHJKL,87849,87849,200,200,7.000000,1400.000000,,,,,\n"
            "SM,115740,22,27/11/2026,SC2,D061,01/12/2026,61,82G,82,GHJKL,78650,78799,750,5,7.000000,5250.000000,,,,,\n"
            "SM,115744,26,27/11/2026,1WX2,D057,01/12/2026,57,85A,85,ABCDEGHJKL,45000,45199,2000,10,7.000000,14000.000000,,,,,\n"
            "SM,115742,24,27/11/2026,1WY2,D057,01/12/2026,57,86A,86,ABCDEGHJKL,50500,50699,2000,10,7.000000,14000.000000,,,,,\n"
            "SM,115743,25,27/11/2026,1SC2,D061,01/12/2026,61,87A,87,ABCDEGHJKL,35300,35329,300,10,7.000000,2100.000000,,,,,\n"
            "SM,115752,35,27/11/2026,4SC2,D061,01/12/2026,61,90A,90 91,ABCDEGHJKL,83112,83112,100,100,7.000000,700.000000,,,,,\n"
            "SM,115746,29,27/11/2026,6SC2,D061,01/12/2026,61,94A,94 95 96,ABCDEGHJKL,62905,62909,150,30,7.000000,1050.000000,,,,,\n"
            "SM,115749,32,27/11/2026,3SC2,D061,01/12/2026,61,95A,95 96,ABCDEGHJKL,23225,23225,50,50,7.000000,350.000000,,,,,\n"
        )
        r = self.client.post(
            "/api/purchase/import",
            files={"file": ("purchase.csv", erp_csv.encode("utf-8"), "text/csv")},
            data={"draw_date": "01-12-2026"},
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["imported_rows"], 18)
        self.assertEqual(body["draw_date"], "01-12-2026")

        # Verify ERP codes mapped to M5, M10, M30, M501, M502, M504, E5..E504, D5..D502
        pur = self.client.get("/api/purchase?draw_date=01-12-2026").json()["items"]
        codes = {(it["group_prefix"], it["from_num"]): it["item_code"] for it in pur}
        self.assertEqual(codes[("69G", 24000)], "M5")
        self.assertEqual(codes[("86A", 50500)], "M10")
        self.assertEqual(codes[("37A", 11400)], "M30")
        self.assertEqual(codes[("55A", 40040)], "M501")
        self.assertEqual(codes[("50A", 70944)], "M502")
        self.assertEqual(codes[("40A", 90253)], "M504")
        self.assertEqual(codes[("62G", 63400)], "E5")
        self.assertEqual(codes[("85A", 45000)], "E10")
        self.assertEqual(codes[("40A", 11300)], "E30")
        self.assertEqual(codes[("70A", 51150)], "E501")
        self.assertEqual(codes[("70A", 19500)], "E502")
        self.assertEqual(codes[("80A", 87849)], "E504")
        self.assertEqual(codes[("82G", 78650)], "D5")
        self.assertEqual(codes[("87A", 35300)], "D10")
        self.assertEqual(codes[("94A", 62905)], "D30")
        self.assertEqual(codes[("95A", 23225)], "D501")
        self.assertEqual(codes[("90A", 83112)], "D502")

        # Verify sample-demo blocks match 8/8 against the real ERP purchase.csv
        demo = self.client.post("/api/sample-demo?active_draw_date=01-12-2026").json()
        self.assertEqual(demo["summary"]["stock_matched_blocks"], 8)

    def test_real_stock_details_pdf_import(self):
        lines = [
            "SAHA AGENCY(PAN:)",
            "Stock Details For The Period 29/11/26 To 29/11/26 Page 1 of 2",
            "Lottery : M5 DEAR WISH SUN- Draw No : 56 - Draw Date :-29/11/2026",
            "69G 13600 13609 50 69G 14400 14449 250 69G 14500 14999 2500",
            "Total 2800",
            "Lottery : M10 DEAR WISH SUNA- Draw No : 56 - Draw Date :-29/11/2026",
            "86A 24300 24329 300 86A 25000 25199 2000",
            "Total 2300",
            "Lottery : E504 DEAR MAGIC SUNE- Draw No : 56 - Draw Date :-29/11/2026",
            "80A 89722 89722 200",
            "Total 200",
            "Lottery : D30 DEAR EMPIRE SUNB- Draw No : 61 - Draw Date :-29/11/2026",
            "94A 58540 58544 150",
            "Total 150",
        ]
        # Build minimal valid PDF 1.4 containing those exact text lines
        ops = ["BT", "/F1 10 Tf", "50 750 Td"]
        for ln in lines:
            esc = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"({esc}) Tj")
            ops.append("0 -14 Td")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")

        objs = [
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
            f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1") + stream + b"\nendstream endobj\n",
            b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        ]
        pdf = bytearray(b"%PDF-1.4\n")
        offsets = []
        for obj in objs:
            offsets.append(len(pdf))
            pdf.extend(obj)
        xref_pos = len(pdf)
        pdf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
        for off in offsets:
            pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
        pdf.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1"))

        r = self.client.post(
            "/api/purchase/import",
            files={"file": ("stock.pdf", bytes(pdf), "application/pdf")},
            data={"draw_date": "29-11-2026"},
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["draw_date"], "29-11-2026")
        self.assertEqual(body["imported_rows"], 7)
        self.assertEqual(body["overview"]["stock_qty"], 2800 + 2300 + 200 + 150)

    def test_flags_missing_or_copied_back_number_for_5same_and_10same(self):
        from app.schemas import RawLotteryBlock
        from app.validator import apply_stock_matching, validate_block

        self.client.post("/api/sample-stock")

        # 5-same (M5: 69G 24330) with missing back number
        b5_missing = validate_block(
            RawLotteryBlock(
                block_index=1,
                draw_time="1.00 P.M.",
                draw_date="01-12-2026",
                front_top_right_raw="69G 24330",
                front_bottom_left_raw="69G 24330",
                back_last_raw=None,
            )
        )
        # 10-same (M10: 86A 50550) where back was copied equal to front
        b10_equal = validate_block(
            RawLotteryBlock(
                block_index=2,
                draw_time="1.00 P.M.",
                draw_date="01-12-2026",
                front_top_right_raw="86A 50550",
                front_bottom_left_raw="86A 50550",
                back_last_raw="86A 50550",
            )
        )
        apply_stock_matching([b5_missing, b10_equal], active_draw_date="01-12-2026")

        self.assertEqual(b5_missing.item_code, "M5")
        self.assertEqual(b5_missing.status, "needs_review")
        self.assertEqual(b5_missing.to_number, "")
        self.assertTrue(any("5-same" in i and "not visible" in i for i in b5_missing.issues))

        self.assertEqual(b10_equal.item_code, "M10")
        self.assertEqual(b10_equal.status, "needs_review")
        self.assertTrue(any("10-same" in i and "equals Front" in i for i in b10_equal.issues))

    def test_30_50_100_200same_missing_back_defaults_to_from_and_flags(self):
        from app.schemas import RawLotteryBlock
        from app.validator import apply_stock_matching, validate_block

        # Import ERP purchase stock containing M30 (37A), M501 (55A), M502 (50A), E504 (80A)
        erp_csv = (
            "SM,1,1,30/11/2026,2WY2,D057,01/12/2026,57,37A,37,ABC,11400,11439,1200,30,7.0,8400.0,,,,,\n"
            "SM,1,2,30/11/2026,3WY2,D057,01/12/2026,57,55A,55,ABC,40040,40059,1000,50,7.0,7000.0,,,,,\n"
            "SM,1,3,30/11/2026,4WY2,D057,01/12/2026,57,50A,50,ABC,70944,70945,200,100,7.0,1400.0,,,,,\n"
            "SM,1,4,30/11/2026,5WX2,D057,01/12/2026,57,80A,80,ABC,87849,87849,200,200,7.0,1400.0,,,,,\n"
        )
        self.client.post(
            "/api/purchase/import",
            files={"file": ("p.csv", erp_csv.encode("utf-8"), "text/csv")},
            data={"draw_date": "01-12-2026"},
        )

        raw_blocks = [
            ("1.00 P.M.", "37A 11412", "M30", 30),
            ("1.00 P.M.", "55A 40045", "M501", 50),
            ("1.00 P.M.", "50A 70945", "M502", 100),
            ("8.00 P.M.", "80A 87849", "E504", 200),
        ]
        validated = [
            validate_block(
                RawLotteryBlock(
                    block_index=idx + 1,
                    draw_time=dt,
                    draw_date="01-12-2026",
                    front_top_right_raw=serial,
                    front_bottom_left_raw=serial,
                    back_last_raw=None,
                )
            )
            for idx, (dt, serial, _, _) in enumerate(raw_blocks)
        ]
        apply_stock_matching(validated, active_draw_date="01-12-2026")

        for idx, (_, serial, exp_code, exp_qty) in enumerate(raw_blocks):
            vb = validated[idx]
            exp_num = serial.split()[1]
            self.assertEqual(vb.item_code, exp_code)
            self.assertEqual(vb.from_number, exp_num)
            self.assertEqual(vb.to_number, exp_num)
            self.assertEqual(vb.unique_nos, 1)
            self.assertEqual(vb.ticket_count, exp_qty)
            self.assertEqual(vb.status, "needs_review")
            self.assertEqual(vb.stock_status, "matched")
            self.assertTrue(any("defaulted To = From" in i for i in vb.issues))

    def test_full_week_and_custom_days_multi_file_import(self):
        csv1 = "Item Code,Group,From,To,Qty\nM5,69G,24300,24349,250\n"
        csv2 = "Item Code,Group,From,To,Qty\nE5,62G,63500,63549,250\n"
        r = self.client.post(
            "/api/purchase/import",
            files=[
                ("files", ("day1.csv", csv1.encode("utf-8"), "text/csv")),
                ("files", ("day2.csv", csv2.encode("utf-8"), "text/csv")),
            ],
            data={
                "draw_date": "01-12-2026",
                "target_dates": "01-12-2026,02-12-2026,03-12-2026",
                "override_dates": "true",
            },
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["dates"], ["01-12-2026", "02-12-2026", "03-12-2026"])
        self.assertEqual(body["imported_rows"], 6)
        self.assertEqual(len(body["dates_summary"]), 3)

    def test_manual_overrides_and_ledger_line_editing(self):
        self.client.post("/api/sample-stock")
        demo = self.client.post("/api/sample-demo?active_draw_date=01-12-2026").json()
        blocks = demo["blocks"]

        # Manually override block 1 True To (24349 -> 24344) even without a flag
        blocks[0]["to_number"] = "24344"
        blocks[0]["manual_to"] = True
        rev = self.client.post(
            "/api/revalidate",
            json={"blocks": blocks, "active_draw_date": "01-12-2026"},
        )
        self.assertEqual(rev.status_code, 200)
        b0 = rev.json()["blocks"][0]
        self.assertEqual(b0["to_number"], "24344")
        self.assertEqual(b0["unique_nos"], 15)
        self.assertEqual(b0["ticket_count"], 75)

        # Save to BI, then edit saved line directly via PUT /api/despatches/line/{id}
        save_r = self.client.post(
            "/api/despatches/save",
            json={"draw_date": "01-12-2026", "seller_code": "BI", "blocks": [b0]},
        )
        line_id = save_r.json()["saved_ids"][0]

        upd_r = self.client.put(
            f"/api/despatches/line/{line_id}",
            json={
                "draw_date": "01-12-2026",
                "item_code": "M5",
                "group_prefix": "69G",
                "from_num": 24330,
                "to_num": 24339,
            },
        )
        self.assertEqual(upd_r.status_code, 200)
        bi_item = upd_r.json()["overview"]["sellers"][0]["items"][0]
        self.assertEqual(bi_item["to_str"], "24339")
        self.assertEqual(bi_item["unique_nos"], 10)
        self.assertEqual(bi_item["qty"], 50)

        # Add a manual line directly in Daily Ledger
        add_r = self.client.post(
            "/api/despatches/line",
            json={
                "draw_date": "01-12-2026",
                "seller_code": "BI",
                "item_code": "E10",
                "group_prefix": "85A",
                "from_num": 45100,
                "to_num": 45109,
            },
        )
        self.assertEqual(add_r.status_code, 200)
        self.assertEqual(add_r.json()["overview"]["sellers"][0]["lines"], 2)


if __name__ == "__main__":
    unittest.main()
