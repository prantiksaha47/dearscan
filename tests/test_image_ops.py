import unittest
from pathlib import Path

from app.image_ops import crop_block_highres, load_oriented_image, prepare_for_fast_vision


SAMPLE_IMG = Path(__file__).resolve().parent.parent / "sample" / "dear_sample.jpg"


class ImageOpsTests(unittest.TestCase):
    def test_sample_preprocess_and_crop(self):
        self.assertTrue(SAMPLE_IMG.exists())
        img = load_oriented_image(SAMPLE_IMG.read_bytes())
        fast_bytes, w, h = prepare_for_fast_vision(img, max_edge=1920)
        self.assertGreater(len(fast_bytes), 10_000)
        self.assertGreater(w, 0)
        self.assertGreater(h, 0)

        crop = crop_block_highres(img, [148, 65, 338, 525])
        self.assertIsNotNone(crop)
        self.assertGreater(len(crop), 10_000)


if __name__ == "__main__":
    unittest.main()
