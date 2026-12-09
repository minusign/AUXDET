"""SQLite history tests use temporary roots and do not touch system/runtime."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import sqlite3
from unittest import mock

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.records import RecordStore


def png(size=(32, 24)):
    buf = BytesIO()
    Image.new('RGB', size, (20, 30, 40)).save(buf, 'PNG')
    return buf.getvalue()


class RecordAPITests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.settings = replace(Settings(), runtime_root=self.temp.name)
        self.client = TestClient(create_app(self.settings))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def detect(self, name='image.png', content=None):
        return self.client.post('/api/detect', data={'model': 'improved', 'view': 'Space', 'band_type': 'NIR'},
            files={'image': (name, png() if content is None else content, 'image/png')})

    def test_success_empty_and_database_reopen(self):
        one = self.detect('target.png').json()
        empty = self.detect('empty.png', png((8, 8))).json()
        self.assertRegex(one['record_id'], r'^[0-9a-f]{32}$')
        self.assertEqual(one['target_count'], 1)
        self.assertEqual(empty['target_count'], 0)
        self.assertIsNone(empty['max_score'])
        listing = self.client.get('/api/records').json()
        self.assertEqual(listing['total'], 2)
        self.assertEqual(listing['items'][0]['original_filename'], 'empty.png')
        self.assertTrue((Path(self.temp.name) / 'mock/images' / f"{one['record_id']}.png").is_file())
        with TestClient(create_app(self.settings)) as reopened:
            self.assertEqual(reopened.get('/api/records').json()['total'], 2)
            self.assertEqual(reopened.get('/api/records/' + one['record_id']).json()['detections'][0]['bbox'], [14, 10, 18, 14])

    def test_failed_inference_is_not_saved(self):
        with mock.patch.object(self.client.app.state.detector, 'detect', side_effect=RuntimeError('failed')):
            response = self.detect()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.detect(content=b'invalid').status_code, 400)
        self.assertEqual(self.client.get('/api/records').json()['total'], 0)

    def test_search_is_literal_and_pagination_is_bounded(self):
        for name in ('air_1.png', 'air_2.png', 'land.png'):
            self.assertEqual(self.detect(name).status_code, 200)
        page = self.client.get('/api/records', params={'keyword': 'AIR_', 'page': 2, 'page_size': 1}).json()
        self.assertEqual(page['total'], 2)
        self.assertIn(page['items'][0]['original_filename'], ('air_1.png', 'air_2.png'))
        next_page = self.client.get('/api/records', params={'keyword': 'AIR_', 'page': 1, 'page_size': 1}).json()
        self.assertNotEqual(page['items'][0]['record_id'], next_page['items'][0]['record_id'])
        self.assertEqual(self.client.get('/api/records?page=0').status_code, 422)
        self.assertEqual(self.client.get('/api/records?page_size=101').status_code, 422)
        literal = self.client.get('/api/records', params={'keyword': "%_' OR 1=1 --"}).json()
        self.assertEqual(literal['total'], 0)

    def test_detail_image_and_delete(self):
        record = self.detect('saved.png').json()
        detail = self.client.get('/api/records/' + record['record_id'])
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()['view'], 'Space')
        self.assertEqual(detail.json()['detections'], record['detections'])
        image = self.client.get('/api/records/' + record['record_id'] + '/image')
        self.assertEqual(image.headers['content-type'], 'image/png')
        with Image.open(BytesIO(image.content)) as saved:
            self.assertEqual(saved.size, (32, 24))
            self.assertEqual(saved.getpixel((0, 0)), (20, 30, 40))
        path = Path(self.temp.name) / 'mock/images' / f"{record['record_id']}.png"
        self.assertEqual(self.client.delete('/api/records/' + record['record_id']).status_code, 204)
        self.assertFalse(path.exists())
        self.assertEqual(self.client.get('/api/records/' + record['record_id']).status_code, 404)
        self.assertEqual(self.client.delete('/api/records/' + record['record_id']).status_code, 404)
        self.assertEqual(self.client.get('/api/records/not-an-id').status_code, 422)
        self.assertEqual(self.client.delete('/api/records/not-an-id').status_code, 422)
        self.assertEqual(self.client.get('/api/records/' + '0' * 32 + '/image').status_code, 404)

    def test_storage_failure_does_not_claim_success_or_leave_image(self):
        with mock.patch('app.records.sqlite3.connect', side_effect=sqlite3.OperationalError('disk full')):
            response = self.detect()
        self.assertEqual(response.status_code, 500)
        self.assertEqual(self.client.get('/api/records').json()['total'], 0)
        self.assertEqual(list((Path(self.temp.name) / 'mock/images').iterdir()), [])
        content = png()
        with mock.patch('PIL.Image.Image.save', side_effect=OSError('disk full')):
            self.assertEqual(self.detect(content=content).status_code, 500)
        self.assertEqual(self.client.get('/api/records').json()['total'], 0)
        self.assertEqual(list((Path(self.temp.name) / 'mock/images').iterdir()), [])

    def test_delete_failure_restores_record_and_image(self):
        record = self.detect().json()
        store = self.client.app.state.records
        path = store.image_path(record['record_id'])
        with sqlite3.connect(str(store.database)) as db:
            db.execute("CREATE TRIGGER fail_delete BEFORE DELETE ON records BEGIN SELECT RAISE(ABORT, 'test'); END")
        self.assertEqual(self.client.delete('/api/records/' + record['record_id']).status_code, 500)
        self.assertTrue(path.is_file())
        self.assertEqual(self.client.get('/api/records/' + record['record_id']).status_code, 200)
        self.assertEqual(list(store.images.glob('*.deleting')), [])

    def test_untrusted_database_path_and_symlink_cannot_read_or_delete_outside_image(self):
        record = self.detect().json()
        store = self.client.app.state.records
        path = store.image_path(record['record_id'])
        outside = Path(self.temp.name) / 'outside.png'
        outside.write_bytes(b'untouched')
        with sqlite3.connect(str(store.database)) as db:
            db.execute('UPDATE records SET image_name=? WHERE record_id=?', ('../outside.png', record['record_id']))
        self.assertEqual(self.client.get('/api/records/' + record['record_id'] + '/image').status_code, 500)
        self.assertEqual(self.client.delete('/api/records/' + record['record_id']).status_code, 500)
        with sqlite3.connect(str(store.database)) as db:
            db.execute('UPDATE records SET image_name=? WHERE record_id=?', (path.name, record['record_id']))
        path.unlink()
        path.symlink_to(outside)
        self.assertEqual(self.client.get('/api/records/' + record['record_id'] + '/image').status_code, 500)
        self.assertEqual(self.client.delete('/api/records/' + record['record_id']).status_code, 500)
        self.assertEqual(outside.read_bytes(), b'untouched')

    def test_mock_and_auxdet_stores_are_separate(self):
        mock_store = RecordStore(self.settings)
        aux_settings = replace(self.settings, detector_backend='auxdet')
        aux_store = RecordStore(aux_settings)
        self.assertNotEqual(mock_store.database, aux_store.database)
        self.assertNotEqual(mock_store.images, aux_store.images)
        result = self.detect().json()
        self.assertEqual(mock_store.get(result['record_id'])['mode'], 'mock')
        from app.records import RecordNotFound
        with self.assertRaises(RecordNotFound):
            aux_store.get(result['record_id'])


if __name__ == '__main__':
    unittest.main()
