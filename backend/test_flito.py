"""Unit tests for standalone FLiTo_HIP validation, SQLite store lifecycle, and HTTP API."""
import http.client
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer

from PIL import Image

from . import flito
from .server import App, make_handler
from .store import InvalidRequest, Store


def _png_bytes(color=(120, 160, 210), size=(128, 128)):
    buf = io.BytesIO()
    Image.new('RGB', size, color).save(buf, format='PNG')
    return buf.getvalue()


def _write_fake_outputs(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    ply = directory / 'model.ply'
    spz = directory / 'model.spz'
    prev = directory / 'preview.png'
    ply.write_bytes(b'ply\nformat binary_little_endian 1.0\nelement vertex 1\nend_header\n' + b'\x00' * 16)
    spz.write_bytes(b'\x1f\x8b\x08\x00fake-spz-v3')
    prev.write_bytes(_png_bytes((24, 26, 30), (600, 600)))
    return ply, spz, prev


class FlitoStandaloneTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name))
        self.src = self.store.add_image(_png_bytes(), 'chibi.png')

    def tearDown(self):
        self.temp.cleanup()

    def test_validation_fast_and_teacher_quality(self):
        kind, params, iid = flito.validate_flito_job({'input_id': self.src['id']}, self.store)
        self.assertEqual(kind, 'image_to_3d')
        self.assertEqual(iid, self.src['id'])
        self.assertEqual(params['quality'], 'fast')
        self.assertEqual(params['steps'], 1)

        _, qparams, _ = flito.validate_flito_job(
            {'input_id': self.src['id'], 'quality': 'quality', 'steps': 25, 'cfg_scale': 3.5},
            self.store,
        )
        self.assertEqual(qparams['quality'], 'quality')
        self.assertEqual(qparams['steps'], 25)
        self.assertEqual(qparams['cfg_scale'], 3.5)
        self.assertEqual(qparams['checkpoint'], flito.TEACHER_CKPT)

        with self.assertRaises(InvalidRequest):
            flito.validate_flito_job({'input_id': self.src['id'], 'quality': 'quality', 'steps': 5}, self.store)
        with self.assertRaises(InvalidRequest):
            flito.validate_flito_job({'input_id': self.src['id'], 'quality': 'quality', 'cfg_scale': 9.0}, self.store)

    def test_http_lifecycle(self):
        app = App(Path(self.temp.name) / 'http', start_worker=False)
        srv = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(app))
        port = srv.server_port
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            def req(path, method='GET', body=None, headers=None):
                conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
                try:
                    conn.request(method, path, body=body, headers=headers or {})
                    resp = conn.getresponse()
                    raw = resp.read()
                    ct = resp.getheader('Content-Type') or ''
                    return resp.status, (json.loads(raw) if 'application/json' in ct else raw)
                finally:
                    conn.close()

            with patch.object(flito, 'availability', lambda: {'ready': True}):
                st, health = req('/api/health')
                self.assertEqual(st, 200)
                self.assertTrue(health['ready'])

                st, uploaded = req('/api/assets', 'POST', _png_bytes(), {'Content-Type': 'image/png', 'X-Filename': 'cup.png'})
                self.assertEqual(st, 201)

                st, job = req(
                    '/api/3d/jobs', 'POST',
                    json.dumps({'input_id': uploaded['id'], 'quality': 'quality', 'steps': 25, 'cfg_scale': 3.0}).encode(),
                    {'Content-Type': 'application/json'},
                )
                self.assertEqual(st, 201)
                self.assertEqual(job['params']['quality'], 'quality')

                app.store.dequeue()
                ply, spz, prev = _write_fake_outputs(app.store.runs / job['id'])
                aid = app.store.commit_flito_job(job['id'], ply, spz, prev, 'cup.ply', {'flito': {'num_gaussians': 500000}})
                self.assertIsNotNone(aid)

                st, lib = req('/api/3d/library')
                self.assertEqual(st, 200)
                self.assertEqual(len(lib['items']), 1)

                for ext in ('.ply', '.spz', '.thumb.webp'):
                    st, raw = req(f'/media/{aid}{ext}')
                    self.assertEqual(st, 200)
                    self.assertGreater(len(raw), 0)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == '__main__':
    unittest.main()
