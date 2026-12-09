"""Small S01 API suite; Python unittest, no algorithm packages required."""
from dataclasses import replace
from io import BytesIO
from tempfile import TemporaryDirectory
import sys
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app


def png(size=(320, 180), kind="PNG"):
    buffer = BytesIO()
    Image.new("RGB", size, (32, 32, 32)).save(buffer, format=kind)
    return buffer.getvalue()


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.runtime = TemporaryDirectory()
        self.addCleanup(self.runtime.cleanup)
        self.client = TestClient(create_app(replace(Settings(), runtime_root=self.runtime.name)))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def upload(self, content=None, **fields):
        data = dict(model="improved", view="Space", band_type="NIR")
        data.update(fields)
        return self.client.post("/api/detect", data=data,
            files={"image": ("example.png", png() if content is None else content, "image/png")})

    def test_health_and_models_are_honest(self):
        self.assertEqual(self.client.get("/api/health").json(), dict(
            status="ok", mode="mock", real_inference_available=False))
        options = self.client.get("/api/models").json()
        self.assertEqual([m["id"] for m in options], ["baseline", "improved"])
        self.assertFalse(any(m["real_model_loaded"] for m in options))

    def test_valid_deterministic_original_coordinates(self):
        one, two = self.upload(), self.upload()
        self.assertEqual(one.status_code, 200)
        data = one.json()
        repeated = two.json()
        self.assertNotEqual(data['record_id'], repeated['record_id'])
        self.assertEqual({k: v for k, v in data.items() if k != 'record_id'},
                         {k: v for k, v in repeated.items() if k != 'record_id'})
        self.assertEqual((data["image_width"], data["image_height"]), (320, 180))
        self.assertEqual(data["mode"], "mock")
        self.assertEqual(data["target_count"], len(data["detections"]))
        self.assertEqual(data["max_score"], max(d["score"] for d in data["detections"]))
        for det in data["detections"]:
            x1, y1, x2, y2 = det["bbox"]
            self.assertTrue(0 <= x1 < x2 <= 320 and 0 <= y1 < y2 <= 180)

    def test_jpeg_and_zero_target(self):
        self.assertEqual(self.upload(png(kind="JPEG")).status_code, 200)
        data = self.upload(png((8, 8))).json()
        self.assertEqual(data["target_count"], 0)
        self.assertIsNone(data["max_score"])

    def test_exif_orientation_matches_display_coordinates(self):
        buffer = BytesIO()
        with Image.new("RGB", (320, 180)) as image:
            exif = image.getexif()
            exif[274] = 6  # Display rotated 90 degrees clockwise.
            image.save(buffer, format="JPEG", exif=exif)
        data = self.upload(buffer.getvalue()).json()
        self.assertEqual((data["image_width"], data["image_height"]), (180, 320))
        x1, y1, x2, y2 = data["detections"][0]["bbox"]
        self.assertTrue(0 <= x1 < x2 <= 180 and 0 <= y1 < y2 <= 320)

    def test_reject_invalid_empty_missing_and_unsupported_image(self):
        self.assertEqual(self.upload(b"not an image").status_code, 400)
        self.assertEqual(self.upload(b"").status_code, 400)
        self.assertEqual(self.upload(png(kind="GIF")).status_code, 415)
        self.assertEqual(self.client.post("/api/detect", data={}).status_code, 422)
        self.assertEqual(self.upload(png()[:50]).status_code, 400)

    def test_reject_invalid_metadata_and_model(self):
        for key, value in (("view", "Unknown"), ("band_type", "RGB"), ("model", "other")):
            fields = dict(model="improved", view="Air", band_type="LWIR")
            fields[key] = value
            response = self.client.post("/api/detect", data=fields,
                                        files={"image": ("image.png", png(), "image/png")})
            self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.post("/api/detect", data={"model": "baseline"},
                         files={"image": ("image.png", png(), "image/png")}).status_code, 422)

    def test_reject_size_limits(self):
        with TestClient(create_app(replace(Settings(), max_upload_bytes=16))) as client:
            response = client.post("/api/detect", data=dict(model="baseline", view="Air", band_type="NIR"),
                                   files={"image": ("image.png", png(), "image/png")})
            self.assertEqual(response.status_code, 413)
        self.assertEqual(self.upload(png((8193, 1))).status_code, 422)
        self.assertEqual(self.upload(png((4001, 4000))).status_code, 422)

    def test_algorithm_packages_not_imported(self):
        self.assertFalse({"torch", "mmcv", "mmdet"}.intersection(sys.modules))

    def test_unimplemented_backend_never_falls_back(self):
        for backend in ("auxdet", "invalid"):
            with self.assertRaisesRegex(RuntimeError, "禁止自动降级"):
                with TestClient(create_app(Settings(detector_backend=backend))):
                    pass


if __name__ == "__main__":
    unittest.main()
