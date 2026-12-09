"""Small SQLite record store. Images are normalized PNGs, not model inputs resized again."""
import json
import logging
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import RLock
from uuid import uuid4

logger = logging.getLogger(__name__)


class StorageError(Exception):
    pass


class RecordNotFound(Exception):
    pass


class RecordStore:
    def __init__(self, settings):
        self.mode = settings.detector_backend
        self.root = settings.storage_dir
        self.images = self.root / 'images'
        self.database = self.root / 'records.db'
        self._lock = RLock()
        try:
            if self.images.is_symlink():
                raise StorageError('历史图片目录不能为符号链接。')
            self.images.mkdir(parents=True, exist_ok=True)
            with self._connect() as db:
                db.execute('''CREATE TABLE IF NOT EXISTS records (
                    record_id TEXT PRIMARY KEY,
                    original_filename TEXT NOT NULL,
                    image_name TEXT NOT NULL UNIQUE,
                    model TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    view TEXT NOT NULL,
                    band_type TEXT NOT NULL,
                    image_width INTEGER NOT NULL,
                    image_height INTEGER NOT NULL,
                    target_count INTEGER NOT NULL,
                    max_score REAL,
                    detections_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )''')
                db.execute('CREATE INDEX IF NOT EXISTS records_time ON records(created_at DESC, record_id DESC)')
        except (OSError, sqlite3.Error) as exc:
            raise StorageError('历史记录存储初始化失败，请检查运行目录权限及磁盘空间。') from exc

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(str(self.database), timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def _image_path(self, record_id, image_name):
        # The database stores a server-generated basename. Never accept a path from a client.
        if not re.fullmatch(r'[0-9a-f]{32}', record_id) or image_name != record_id + '.png':
            raise StorageError('历史记录的图片路径无效，已拒绝访问。')
        path = self.images / image_name
        if self.images.is_symlink() or path.is_symlink() or path.resolve().parent != self.images.resolve():
            raise StorageError('历史记录的图片路径无效，已拒绝访问。')
        return path

    @staticmethod
    def _public(row, detail=False):
        data = dict(row)
        data.pop('image_name')
        detections = data.pop('detections_json', None)
        data['image_url'] = '/api/records/{}/image'.format(data['record_id'])
        if detail:
            data['detections'] = json.loads(detections)
            data['message'] = '模拟检测结果，非真实模型推理' if data['mode'] == 'mock' else '真实模型推理结果'
        return data

    def save(self, image, filename, result):
        record_id = uuid4().hex
        path = self._image_path(record_id, record_id + '.png')
        temporary = self.images / (record_id + '.tmp')
        if result.mode != self.mode:
            raise StorageError('检测模式与历史记录存储模式不一致。')
        values = (record_id, filename, path.name, result.model, result.mode, result.view,
                  result.band_type, result.image_width, result.image_height, result.target_count,
                  result.max_score, json.dumps([d.model_dump() for d in result.detections],
                                               ensure_ascii=False, allow_nan=False),
                  datetime.now(timezone.utc).isoformat(timespec='microseconds'))
        with self._lock:
            try:
                # Preserve the exact decoded RGB pixels used for detection, remove EXIF.
                with image.copy() as normalized:
                    normalized.info.clear()
                    normalized.save(temporary, format='PNG')
                temporary.replace(path)
                with self._connect() as db:
                    db.execute('INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)', values)
            except (OSError, sqlite3.Error) as exc:
                for candidate in (temporary, path):
                    try:
                        candidate.unlink(missing_ok=True)
                    except OSError:
                        logger.exception('Could not clean failed record image %s', candidate)
                raise StorageError('检测已完成，但历史记录保存失败；请检查磁盘空间和权限后重试。') from exc
        return record_id

    def list(self, keyword='', page=1, page_size=10):
        try:
            with self._connect() as db:
                # Literal substring search: %, _ and quotes are not SQL syntax or wildcards.
                where = ' WHERE instr(lower(original_filename), lower(?)) > 0 AND mode = ?'
                args = (keyword, self.mode)
                db.execute('BEGIN')
                total = db.execute('SELECT count(*) FROM records' + where, args).fetchone()[0]
                rows = db.execute('SELECT record_id, original_filename, image_name, model, mode, view, '
                                  'band_type, image_width, image_height, target_count, max_score, created_at '
                                  'FROM records' + where + ' ORDER BY created_at DESC, record_id DESC LIMIT ? OFFSET ?',
                                  args + (page_size, (page - 1) * page_size)).fetchall()
            return dict(items=[self._public(row) for row in rows], total=total,
                        page=page, page_size=page_size, mode=self.mode)
        except sqlite3.Error as exc:
            raise StorageError('历史记录读取失败，请检查数据库。') from exc

    def _row(self, db, record_id):
        row = db.execute('SELECT * FROM records WHERE record_id = ? AND mode = ?', (record_id, self.mode)).fetchone()
        if row is None:
            raise RecordNotFound('检测记录不存在或已删除。')
        return row

    def get(self, record_id):
        try:
            with self._connect() as db:
                return self._public(self._row(db, record_id), detail=True)
        except sqlite3.Error as exc:
            raise StorageError('历史记录读取失败，请检查数据库。') from exc

    def image_path(self, record_id):
        try:
            with self._connect() as db:
                row = self._row(db, record_id)
                path = self._image_path(record_id, row['image_name'])
            if not path.is_file():
                raise RecordNotFound('记录图片不存在，可能已被删除。')
            return path
        except (OSError, sqlite3.Error) as exc:
            raise StorageError('历史图片读取失败。') from exc

    def delete(self, record_id):
        with self._lock:
            path = staged = None
            try:
                with self._connect() as db:
                    db.execute('BEGIN IMMEDIATE')
                    row = self._row(db, record_id)
                    path = self._image_path(record_id, row['image_name'])
                    if path.exists():
                        staged = self.images / (record_id + '.' + uuid4().hex + '.deleting')
                        path.replace(staged)
                    db.execute('DELETE FROM records WHERE record_id = ? AND mode = ?', (record_id, self.mode))
            except (OSError, sqlite3.Error) as exc:
                # A failed transaction restores the image instead of leaving a broken record.
                if staged is not None and staged.exists():
                    try:
                        staged.replace(path)
                    except OSError:
                        logger.exception('Could not restore record image %s', path)
                raise StorageError('删除记录失败，请检查数据库和图片目录权限。') from exc
            if staged is not None:
                try:
                    staged.unlink()
                except OSError as exc:
                    raise StorageError('数据库记录已删除，但图片清理失败，请检查运行目录权限。') from exc
