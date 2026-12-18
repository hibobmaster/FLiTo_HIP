"""Lightweight SQLite + filesystem store for FLiTo_HIP images, 3D Gaussian assets, and jobs."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import sqlite3
import threading
import time
import uuid

from PIL import Image, ImageOps

from .flito import InvalidRequest

MAX_UPLOAD = 32 * 1024 * 1024
IMAGE_FORMATS = {'PNG': 'png', 'JPEG': 'jpg', 'WEBP': 'webp'}


def _make_thumb_webp(image: Image.Image, out_path: Path, max_side: int = 480):
    img = image.copy()
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    tmp = out_path.with_suffix('.tmp')
    img.save(tmp, format='WEBP', quality=88)
    tmp.replace(out_path)


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.media = self.root / 'media'
        self.runs = self.root / 'runs'
        self.media.mkdir(parents=True, exist_ok=True)
        self.runs.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / 'flito.db'
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self):
        con = sqlite3.connect(str(self.db_path), timeout=30)
        con.row_factory = sqlite3.Row
        con.execute('PRAGMA journal_mode=WAL')
        con.execute('PRAGMA foreign_keys=ON')
        return con

    def _init_db(self):
        with self._lock, self._conn() as con:
            con.executescript('''
                CREATE TABLE IF NOT EXISTS assets (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    extension TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    source TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    created REAL NOT NULL,
                    renamed INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    state TEXT NOT NULL,
                    stage TEXT NOT NULL DEFAULT '',
                    params_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    progress_json TEXT NOT NULL DEFAULT '{}',
                    input_id TEXT,
                    output_id TEXT,
                    error TEXT,
                    created REAL NOT NULL,
                    started REAL,
                    finished REAL,
                    hidden INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
            ''')
            con.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('library_revision', '0')")

    def _bump_revision(self, con):
        cur = con.execute("SELECT value FROM meta WHERE key = 'library_revision'").fetchone()
        val = int(cur['value']) + 1 if cur else 1
        con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('library_revision', ?)", (str(val),))

    def library_revision(self) -> int:
        with self._lock, self._conn() as con:
            row = con.execute("SELECT value FROM meta WHERE key = 'library_revision'").fetchone()
            return int(row['value']) if row else 0

    def _format_asset(self, row) -> dict:
        aid = row['id']
        ext = row['extension']
        mtype = row['media_type']
        item = {
            'id': aid,
            'name': row['name'],
            'extension': ext,
            'media_type': mtype,
            'source': row['source'],
            'width': row['width'],
            'height': row['height'],
            'size_bytes': row['size_bytes'],
            'created': row['created'],
            'renamed': bool(row['renamed']),
            'url': f'/media/{aid}.{ext}',
            'thumbnail': f'/media/{aid}.thumb.webp',
        }
        if mtype == '3d':
            item['spz_url'] = f'/media/{aid}.spz'
        return item

    def _format_job(self, row) -> dict:
        return {
            'id': row['id'],
            'kind': row['kind'],
            'state': row['state'],
            'stage': row['stage'],
            'params': json.loads(row['params_json']),
            'metrics': json.loads(row['metrics_json']),
            'progress': json.loads(row['progress_json']),
            'input_id': row['input_id'],
            'output_id': row['output_id'],
            'error': row['error'],
            'created': row['created'],
            'started': row['started'],
            'finished': row['finished'],
        }

    def asset(self, asset_id: str) -> dict:
        if not asset_id or not isinstance(asset_id, str):
            raise InvalidRequest('请指定有效的资产 ID。')
        with self._lock, self._conn() as con:
            row = con.execute('SELECT * FROM assets WHERE id = ?', (asset_id,)).fetchone()
            if not row:
                raise InvalidRequest('未找到指定资产。', code='not_found', status=404)
            return self._format_asset(row)

    def asset_path(self, asset_id: str) -> Path:
        a = self.asset(asset_id)
        return self.media / f"{a['id']}.{a['extension']}"

    def add_image(self, data: bytes, filename: str = 'upload.png') -> dict:
        if not data or len(data) > MAX_UPLOAD:
            raise InvalidRequest(f'图片为空或超过最大限制（{MAX_UPLOAD // (1024 * 1024)} MB）。')
        try:
            with Image.open(io.BytesIO(data)) as raw_img:
                fmt = (raw_img.format or '').upper()
                if fmt not in IMAGE_FORMATS:
                    raise InvalidRequest('仅支持 PNG、JPEG 或 WebP 格式图片。')
                img = ImageOps.exif_transpose(raw_img)
                w, h = img.size
                if w < 16 or h < 16 or w * h > 32_000_000:
                    raise InvalidRequest('图片尺寸超出允许范围（16×16 至 32MP）。')
                ext = IMAGE_FORMATS[fmt]
                # Re-encode if EXIF orientation changed so stored bytes match orientation
                out_buf = io.BytesIO()
                if img is not raw_img:
                    save_fmt = 'JPEG' if ext == 'jpg' else fmt
                    img.save(out_buf, format=save_fmt)
                    stored_bytes = out_buf.getvalue()
                else:
                    stored_bytes = data
                aid = hashlib.sha256(stored_bytes).hexdigest()
                file_path = self.media / f'{aid}.{ext}'
                thumb_path = self.media / f'{aid}.thumb.webp'
                if not file_path.is_file():
                    tmp = file_path.with_suffix('.tmp')
                    tmp.write_bytes(stored_bytes)
                    tmp.replace(file_path)
                if not thumb_path.is_file():
                    _make_thumb_webp(img, thumb_path)
        except InvalidRequest:
            raise
        except Exception as exc:
            raise InvalidRequest(f'无法解析上传图片：{exc}') from exc

        clean_name = Path(filename or 'upload.png').name[:120] or f'image.{ext}'
        now = time.time()
        with self._lock, self._conn() as con:
            existing = con.execute('SELECT * FROM assets WHERE id = ?', (aid,)).fetchone()
            if existing:
                return self._format_asset(existing)
            con.execute(
                '''INSERT INTO assets(id, name, extension, media_type, source, width, height, size_bytes, created)
                   VALUES (?, ?, ?, 'image', 'uploaded', ?, ?, ?, ?)''',
                (aid, clean_name, ext, w, h, len(stored_bytes), now),
            )
            self._bump_revision(con)
            row = con.execute('SELECT * FROM assets WHERE id = ?', (aid,)).fetchone()
            return self._format_asset(row)

    def library(self, *, media_type='3d', page=1, limit=60, query='') -> dict:
        page = max(1, int(page))
        limit = max(1, min(100, int(limit)))
        where, args = [], []
        if media_type in ('image', '3d'):
            where.append('media_type = ?')
            args.append(media_type)
        if query:
            where.append('name LIKE ?')
            args.append(f'%{query}%')
        clause = ('WHERE ' + ' AND '.join(where)) if where else ''
        with self._lock, self._conn() as con:
            total = con.execute(f'SELECT COUNT(*) FROM assets {clause}', args).fetchone()[0]
            rows = con.execute(
                f'SELECT * FROM assets {clause} ORDER BY created DESC LIMIT ? OFFSET ?',
                [*args, limit, (page - 1) * limit],
            ).fetchall()
            items = [self._format_asset(r) for r in rows]
        pages = max(1, (total + limit - 1) // limit) if total else 0
        return {'items': items, 'total': total, 'page': page, 'pages': pages}

    def rename_asset(self, asset_id: str, name: str) -> dict:
        clean = (name or '').strip()[:120]
        if not clean:
            raise InvalidRequest('名称不能为空。')
        with self._lock, self._conn() as con:
            row = con.execute('SELECT * FROM assets WHERE id = ?', (asset_id,)).fetchone()
            if not row:
                raise InvalidRequest('未找到指定资产。', code='not_found', status=404)
            con.execute('UPDATE assets SET name = ?, renamed = 1 WHERE id = ?', (clean, asset_id))
            self._bump_revision(con)
            row = con.execute('SELECT * FROM assets WHERE id = ?', (asset_id,)).fetchone()
            return self._format_asset(row)

    def delete_asset(self, asset_id: str):
        with self._lock, self._conn() as con:
            row = con.execute('SELECT * FROM assets WHERE id = ?', (asset_id,)).fetchone()
            if not row:
                raise InvalidRequest('未找到指定资产。', code='not_found', status=404)
            busy = con.execute(
                "SELECT id FROM jobs WHERE state IN ('queued','running','cancelling') AND (input_id = ? OR output_id = ?)",
                (asset_id, asset_id),
            ).fetchone()
            if busy:
                raise InvalidRequest('资产正在被运行中的任务使用，请稍后再删除。', code='conflict', status=409)
            con.execute('UPDATE jobs SET hidden = 1 WHERE output_id = ?', (asset_id,))
            con.execute('DELETE FROM assets WHERE id = ?', (asset_id,))
            self._bump_revision(con)
        for suffix in (f".{row['extension']}", '.spz', '.thumb.webp'):
            (self.media / f'{asset_id}{suffix}').unlink(missing_ok=True)

    def asset_context(self, asset_id: str):
        with self._lock, self._conn() as con:
            row = con.execute('SELECT * FROM assets WHERE id = ?', (asset_id,)).fetchone()
            if not row:
                return None
            asset = self._format_asset(row)
            jrow = con.execute(
                'SELECT * FROM jobs WHERE output_id = ? ORDER BY created DESC LIMIT 1', (asset_id,)
            ).fetchone()
            job = self._format_job(jrow) if jrow else None
            input_asset = None
            if job and job.get('input_id'):
                irow = con.execute('SELECT * FROM assets WHERE id = ?', (job['input_id'],)).fetchone()
                if irow:
                    input_asset = self._format_asset(irow)
            return {'asset': asset, 'job': job, 'input_asset': input_asset}

    def enqueue(self, kind: str, params: dict, input_id: str) -> dict:
        jid = uuid.uuid4().hex
        now = time.time()
        with self._lock, self._conn() as con:
            con.execute(
                '''INSERT INTO jobs(id, kind, state, stage, params_json, input_id, created)
                   VALUES (?, ?, 'queued', '排队等待显卡', ?, ?, ?)''',
                (jid, kind, json.dumps(params, ensure_ascii=False), input_id, now),
            )
            row = con.execute('SELECT * FROM jobs WHERE id = ?', (jid,)).fetchone()
            return self._format_job(row)

    def recover_interrupted(self):
        with self._lock, self._conn() as con:
            con.execute(
                "UPDATE jobs SET state = 'failed', stage = '服务重启中断', error = '服务重启导致任务中断', finished = ? "
                "WHERE state IN ('running', 'cancelling')",
                (time.time(),),
            )

    def dequeue(self):
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT * FROM jobs WHERE state = 'queued' ORDER BY created ASC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            con.execute(
                "UPDATE jobs SET state = 'running', started = ?, stage = '准备引擎' WHERE id = ?",
                (time.time(), row['id']),
            )
            row = con.execute('SELECT * FROM jobs WHERE id = ?', (row['id'],)).fetchone()
            return self._format_job(row)

    def job_state(self, job_id: str) -> str:
        with self._lock, self._conn() as con:
            row = con.execute('SELECT state FROM jobs WHERE id = ?', (job_id,)).fetchone()
            return row['state'] if row else 'canceled'

    def update(self, job_id: str, *, stage=None, progress=None, state=None, error=None, metrics=None, finished=None):
        sets, args = [], []
        if stage is not None:
            sets.append('stage = ?'); args.append(stage)
        if progress is not None:
            sets.append('progress_json = ?'); args.append(json.dumps(progress, ensure_ascii=False))
        if state is not None:
            sets.append('state = ?'); args.append(state)
        if error is not None:
            sets.append('error = ?'); args.append(error)
        if metrics is not None:
            sets.append('metrics_json = ?'); args.append(json.dumps(metrics, ensure_ascii=False))
        if finished is not None:
            sets.append('finished = ?'); args.append(finished)
        if not sets:
            return
        args.append(job_id)
        with self._lock, self._conn() as con:
            con.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", args)

    def cancel(self, job_id: str) -> dict:
        with self._lock, self._conn() as con:
            row = con.execute('SELECT * FROM jobs WHERE id = ?', (job_id,)).fetchone()
            if not row:
                raise InvalidRequest('未找到任务。', code='not_found', status=404)
            if row['state'] == 'queued':
                con.execute(
                    "UPDATE jobs SET state = 'canceled', stage = '已取消', finished = ? WHERE id = ?",
                    (time.time(), job_id),
                )
            elif row['state'] == 'running':
                con.execute("UPDATE jobs SET state = 'cancelling', stage = '正在取消' WHERE id = ?", (job_id,))
            row = con.execute('SELECT * FROM jobs WHERE id = ?', (job_id,)).fetchone()
            return self._format_job(row)

    def commit_flito_job(self, job_id: str, ply_path: Path, spz_path: Path, preview_path: Path, name: str, metrics: dict):
        if self.job_state(job_id) in ('cancelling', 'canceled'):
            return None
        aid = hashlib.sha256((job_id + ':' + str(time.time_ns())).encode()).hexdigest()
        dest_ply = self.media / f'{aid}.ply'
        dest_spz = self.media / f'{aid}.spz'
        dest_thumb = self.media / f'{aid}.thumb.webp'
        shutil.move(str(ply_path), str(dest_ply))
        if spz_path.is_file():
            shutil.move(str(spz_path), str(dest_spz))
        with Image.open(preview_path) as img:
            w, h = img.size
            _make_thumb_webp(img, dest_thumb, max_side=600)
        preview_path.unlink(missing_ok=True)
        now = time.time()
        with self._lock, self._conn() as con:
            con.execute(
                '''INSERT INTO assets(id, name, extension, media_type, source, width, height, size_bytes, created)
                   VALUES (?, ?, 'ply', '3d', 'generated', ?, ?, ?, ?)''',
                (aid, name[:120], w, h, dest_ply.stat().st_size, now),
            )
            con.execute(
                '''UPDATE jobs SET state = 'succeeded', stage = '已完成', output_id = ?,
                   metrics_json = ?, progress_json = '{}', finished = ? WHERE id = ?''',
                (aid, json.dumps(metrics, ensure_ascii=False), now, job_id),
            )
            self._bump_revision(con)
        return aid

    def snapshot(self, *, capabilities: dict, residency: dict) -> dict:
        with self._lock, self._conn() as con:
            jrows = con.execute(
                'SELECT * FROM jobs WHERE hidden = 0 ORDER BY created DESC LIMIT 40'
            ).fetchall()
            jobs = [self._format_job(r) for r in jrows]
            need_ids = set()
            for j in jobs:
                if j.get('input_id'):
                    need_ids.add(j['input_id'])
                if j.get('output_id'):
                    need_ids.add(j['output_id'])
            assets = {}
            if need_ids:
                qs = ','.join('?' for _ in need_ids)
                for arow in con.execute(f'SELECT * FROM assets WHERE id IN ({qs})', list(need_ids)).fetchall():
                    a = self._format_asset(arow)
                    assets[a['id']] = a
            rev_row = con.execute("SELECT value FROM meta WHERE key = 'library_revision'").fetchone()
            rev = int(rev_row['value']) if rev_row else 0
        return {
            'flito_jobs': jobs,
            'assets': assets,
            'flito_capabilities': capabilities,
            'flito_library_revision': rev,
            'residency': residency,
            'server_time': time.time(),
        }
