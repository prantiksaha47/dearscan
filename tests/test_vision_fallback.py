import unittest
from unittest.mock import AsyncMock, patch

from app.schemas import RawExtractionResponse, RawLotteryBlock
from app import vision_parser


class VisionFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_503_retries_and_falls_back_via_live_model_discovery(self):
        fake_resp = RawExtractionResponse(
            blocks=[
                RawLotteryBlock(
                    block_index=1,
                    front_top_right_raw="69G 24330",
                    front_bottom_left_raw="69G 24330",
                    back_last_raw="69G 24345",
                )
            ]
        )
        calls = []

        async def _mock_once(client, image_part, prompt, model, fast_mode):
            calls.append(model)
            if model == "gemini-3.8-flash":
                raise RuntimeError("503 UNAVAILABLE: high demand")
            return fake_resp

        with patch.object(vision_parser, "_call_gemini_once", side_effect=_mock_once), \
             patch.object(
                 vision_parser,
                 "discover_gemini_vision_models",
                 new=AsyncMock(return_value=["gemini-3.8-flash", "gemini-3.8-flash-lite", "gemini-3.8-pro"]),
             ), \
             patch("app.vision_parser.asyncio.sleep", new=AsyncMock()):
            res, used = await vision_parser._call_gemini(
                image_bytes=b"fakejpeg",
                prompt="test",
                api_key="dummy-key",
                model="gemini-3.8-flash",
                fast_mode=True,
            )

        self.assertEqual(used, "gemini-3.8-flash-lite")
        self.assertEqual(calls, ["gemini-3.8-flash", "gemini-3.8-flash-lite"])
        self.assertEqual(len(res.blocks), 1)


if __name__ == "__main__":
    unittest.main()
