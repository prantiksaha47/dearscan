import unittest
from app.schemas import RawLotteryBlock
from app.validator import (
    build_summary,
    cross_check_image_blocks,
    decode_phonetic_words,
    normalize_draw_date,
    normalize_draw_time,
    parse_serial,
    validate_block,
)


class ValidatorTests(unittest.TestCase):
    def test_decode_phonetic_words(self):
        self.assertEqual(
            decode_phonetic_words("SIX NIN TWO FOR THR THR ZRO"),
            "6924330",
        )
        self.assertEqual(
            decode_phonetic_words("EGT FVE FOR FVE ONE ONE EGT"),
            "8545118",
        )

    def test_parse_serial_and_ocr_fix(self):
        p, n, repairs = parse_serial("69G 24330")
        self.assertEqual(p, "69G")
        self.assertEqual(n, "24330")
        self.assertEqual(repairs, [])

        p2, n2, repairs2 = parse_serial("69G 2433O")
        self.assertEqual(p2, "69G")
        self.assertEqual(n2, "24330")
        self.assertTrue(len(repairs2) > 0)

    def test_dual_print_phonetic_tiebreak(self):
        raw = RawLotteryBlock(
            block_index=1,
            draw_time="1:00 PM",
            draw_date="01.12.2026",
            mrp=7.0,
            front_top_right_raw="69G 24380",  # misread 3 as 8
            front_bottom_left_raw="69G 24330",
            front_phonetic_words="SIX NIN TWO FOR THR THR ZRO",
            back_last_raw="69G 24345",
            back_phonetic_words="SIX NIN TWO FOR THR FOR FVE",
        )
        vb = validate_block(raw)
        self.assertEqual(vb.from_number, "24330")
        self.assertEqual(vb.to_number, "24345")
        self.assertEqual(vb.ticket_count, 16)
        self.assertEqual(vb.total_amount, 112.0)
        self.assertEqual(vb.status, "repaired")
        self.assertEqual(vb.draw_time, "1.00 P.M.")
        self.assertEqual(vb.draw_date, "01-12-2026")

    def test_catches_bad_range_and_prefix_mismatch(self):
        raw = RawLotteryBlock(
            block_index=2,
            front_top_right_raw="86A 50558",
            front_bottom_left_raw="86A 50558",
            back_last_raw="86B 50550",
        )
        vb = validate_block(raw)
        self.assertEqual(vb.status, "needs_review")
        self.assertTrue(any("Prefix mismatch" in i for i in vb.issues))
        self.assertTrue(any("Invalid range" in i for i in vb.issues))

    def test_catches_phonetic_mismatch(self):
        raw = RawLotteryBlock(
            block_index=3,
            front_top_right_raw="40A 11312",
            front_bottom_left_raw="40A 11312",
            front_phonetic_words="FOR ZRO ONE ONE THR ONE TWO",
            back_last_raw="40A 11814",  # 3 misread as 8
            back_phonetic_words="FOR ZRO ONE ONE THR ONE FOR",
        )
        vb = validate_block(raw)
        self.assertEqual(vb.status, "needs_review")
        self.assertTrue(any("phonetic code" in i for i in vb.issues))

    def test_cross_check_outlier_date_and_summary(self):
        b1 = validate_block(
            RawLotteryBlock(
                block_index=1,
                draw_time="1.00 P.M.",
                draw_date="01-12-2026",
                front_top_right_raw="69G 24330",
                front_bottom_left_raw="69G 24330",
                back_last_raw="69G 24345",
            )
        )
        b2 = validate_block(
            RawLotteryBlock(
                block_index=2,
                draw_time="1.00 P.M.",
                draw_date="01-12-2026",
                front_top_right_raw="86A 50550",
                front_bottom_left_raw="86A 50550",
                back_last_raw="86A 50558",
            )
        )
        b3 = validate_block(
            RawLotteryBlock(
                block_index=3,
                draw_time="8.00 P.M.",
                draw_date="07-12-2026",
                front_top_right_raw="62G 63550",
                front_bottom_left_raw="62G 63550",
                back_last_raw="62G 63565",
            )
        )
        warnings = cross_check_image_blocks([b1, b2, b3])
        self.assertEqual(len(warnings), 1)
        self.assertEqual(b3.status, "needs_review")

        summary = build_summary([b1, b2, b3])
        self.assertEqual(summary.total_blocks, 3)
        self.assertEqual(summary.total_tickets, 16 + 9 + 16)
        self.assertEqual(normalize_draw_time("8 PM"), "8.00 P.M.")
        self.assertEqual(normalize_draw_date("1/12/26"), "01-12-2026")


if __name__ == "__main__":
    unittest.main()
