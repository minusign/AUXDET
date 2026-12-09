"""Lightweight adapter tests; they do not exercise real GPU inference."""
from contextlib import nullcontext
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock
import sys

from fastapi.testclient import TestClient
from PIL import Image
from app.config import Settings
from app.detectors.auxdet_detector import AuxDetDetector
from app.main import create_app

class Array:
    def __getitem__(self, key): return self

class Tensor:
    def __init__(self, values): self.values = values
    def cpu(self): return self
    def tolist(self): return self.values

class FakeModel:
    def __init__(self): self.calls = []
    def data_preprocessor(self, batch, training):
        self.calls.append(('preprocess', batch, training))
        return batch
    def __call__(self, inputs, data_samples, mode):
        self.calls.append(('forward', mode))
        pred = SimpleNamespace(bboxes=Tensor([[2, 3, 10, 12]]), scores=Tensor([0.8]), labels=Tensor([0]))
        return [SimpleNamespace(pred_instances=pred)]

class AdapterTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        (self.root / 'mmdet').mkdir()
        self.settings = replace(Settings(), detector_backend='auxdet', auxdet_root=str(self.root),
                                 runtime_root=str(self.root / 'runtime'))
        self.detector = AuxDetDetector(self.settings)

    def test_paths_missing_files_and_invalid_metadata(self):
        config, checkpoint = self.detector.model_paths('baseline')
        self.assertEqual(config, self.root / self.settings.baseline_config)
        self.assertEqual(checkpoint, self.root / self.settings.baseline_checkpoint)
        self.assertFalse(self.detector.files_available('baseline'))
        with self.assertRaisesRegex(RuntimeError, '不存在'):
            self.detector.detect(Image.new('RGB', (64, 32)), 'baseline', 'Air', 'NIR')
        self.assertIsNone(self.detector.loaded_model)
        absolute = replace(self.settings, baseline_checkpoint='/tmp/s02-test-weight.pth')
        self.assertEqual(AuxDetDetector(absolute).model_paths('baseline')[1], Path('/tmp/s02-test-weight.pth').resolve())
        with self.assertRaises(ValueError):
            self.detector.detect(Image.new('RGB', (64, 32)), 'baseline', 'Other', 'NIR')

    def test_missing_checkpoint_and_empty_result_api(self):
        image = BytesIO()
        Image.new('RGB', (64, 32)).save(image, format='PNG')
        fields = {'model': 'baseline', 'view': 'Air', 'band_type': 'NIR'}
        with TestClient(create_app(self.settings)) as client:
            self.assertEqual(client.get('/api/health').json()['mode'], 'auxdet')
            self.assertFalse(client.get('/api/models').json()[0]['files_available'])
            response = client.post('/api/detect', data=fields, files={'image': ('x.png', image.getvalue(), 'image/png')})
            self.assertEqual(response.status_code, 503)
            self.assertIn('不存在', response.json()['detail'])
            with mock.patch.object(client.app.state.detector, 'detect', return_value=[]):
                data = client.post('/api/detect', data=fields, files={'image': ('x.png', image.getvalue(), 'image/png')}).json()
            self.assertEqual(data['mode'], 'auxdet')
            self.assertEqual(data['target_count'], 0)
            self.assertIsNone(data['max_score'])
            self.assertEqual(data['detections'], [])

    def test_single_model_switch_and_metadata(self):
        loads = []
        def load(model_id):
            loads.append(model_id)
            self.detector._model = FakeModel()
            self.detector._pipeline = lambda d: {'inputs': 'pixels', 'data_samples': SimpleNamespace(metainfo=d)}
            self.detector.loaded_model = model_id
        fake_torch = SimpleNamespace(inference_mode=lambda: nullcontext(), cuda=SimpleNamespace(is_available=lambda: False))
        fake_numpy = SimpleNamespace(asarray=lambda image: Array(), ascontiguousarray=lambda x: x)
        with mock.patch.dict(sys.modules, {'torch': fake_torch, 'numpy': fake_numpy}), mock.patch.object(self.detector, '_load', side_effect=load):
            image = Image.new('RGB', (64, 32))
            one = self.detector.detect(image, 'improved', 'Space', 'NIR')
            model = self.detector._model
            self.detector.detect(image, 'improved', 'Space', 'NIR')
            self.assertIs(model, self.detector._model)
            self.assertEqual(one[0].bbox, (2, 3, 10, 12))
            self.assertEqual(model.calls[0][1]['data_samples'][0].metainfo['view'], 'Space')
            self.assertEqual(model.calls[0][1]['data_samples'][0].metainfo['width'], 64)
            self.assertEqual(model.calls[1], ('forward', 'predict'))
            self.detector.detect(image, 'baseline', 'Air', 'LWIR')
            self.assertEqual(loads, ['improved', 'baseline'])
            self.assertIsNot(model, self.detector._model)
