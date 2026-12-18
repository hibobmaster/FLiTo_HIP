"""Standalone HTTP server + single-GPU worker for FLiTo_HIP."""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
from pathlib import Path
import shutil
import tempfile
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit
import uuid

from . import flito
from .store import InvalidRequest, Store

PHASES = {
    'flito_preprocess': '预处理输入图片',
    'flito_load_rmbg': '加载主体分割模型',
    'flito_remove_bg': '提取主体并移除背景',
    'flito_load_dino': '加载 DINOv2 视觉编码器',
    'flito_encode_image': '提取 518×518 视觉特征',
    'flito_load_dit': '加载 FLiTo 3D DiT 模型',
    'flito_sample_latent': '生成 3D 隐空间表示',
    'flito_load_decoder': '加载稀疏体素与高斯解码器',
    'flito_decode_voxels': '解码稀疏 3D 空间结构',
    'flito_decode_gaussians': '解码 3D 高斯点云',
    'flito_export_3d': '导出 PLY / SPZ 与 3D 预览',
}


class Canceled(Exception):
    pass


class FlitoEngine:
    def __init__(self, store: Store, *, idle_seconds=600):
        self.store = store
        self.resident = flito.FlitoResident(idle_seconds=idle_seconds)
        self._gpu_lock = threading.Lock()
        self._segment_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='flito-seg')
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._loop, name='flito-gpu-worker', daemon=True)

    def start(self):
        self.store.recover_interrupted()
        self._worker.start()

    def notify(self):
        self._wake.set()

    def shutdown(self):
        self._stop.set()
        self._wake.set()
        self.resident.stop('服务关闭，已释放显存')
        self._segment_executor.shutdown(wait=False)

    def cancel(self, job_id: str):
        job = self.store.cancel(job_id)
        self.resident.cancel(job_id)
        return job

    def segment(self, input_path: Path, *, remove_bg=True, subject_selection=None):
        """Run interactive SAM 2.1 / RMBG-1.4 cutout on a persistent thread (safe with PR_SET_PDEATHSIG)."""
        return self._segment_executor.submit(
            self._segment_sync, input_path, remove_bg=remove_bg, subject_selection=subject_selection,
        ).result()

    def _segment_sync(self, input_path: Path, *, remove_bg=True, subject_selection=None):
        flito.check_files()
        if not self._gpu_lock.acquire(blocking=False):
            raise InvalidRequest(
                '当前显卡正在执行 3D 生成任务，请稍后再预览抠图（您仍可直接应用选区并排队生成）。',
                code='gpu_busy', status=409,
            )
        try:
            with tempfile.TemporaryDirectory(prefix='flito-seg-') as tmp_dir:
                tmp = Path(tmp_dir)
                request = {
                    'action': 'segment',
                    'input': str(input_path),
                    'output': str(tmp),
                    'paths': flito.paths(),
                    'params': {
                        'remove_bg': bool(remove_bg),
                        'subject_selection': subject_selection,
                    },
                }
                log = io.StringIO()
                metrics = self.resident.execute(
                    'seg-' + uuid.uuid4().hex[:10], request, log, lambda _e: None, lambda: None,
                )
                cutout = tmp / 'cutout.png'
                if not cutout.is_file():
                    raise RuntimeError('未能生成主体抠图预览。')
                return cutout.read_bytes(), metrics
        finally:
            self._gpu_lock.release()

    def _loop(self):
        while not self._stop.is_set():
            job = self.store.dequeue()
            if not job:
                self.resident.expire_idle()
                self._wake.wait(timeout=1.0)
                self._wake.clear()
                continue
            self._run_job(job)

    def _run_job(self, job):
        jid = job['id']
        params = job['params']
        out_dir = self.store.runs / jid
        out_dir.mkdir(parents=True, exist_ok=True)

        def check_canceled():
            if self.store.job_state(jid) in ('cancelling', 'canceled'):
                raise Canceled()

        def on_event(event):
            ev = event.get('event')
            if ev == 'phase':
                ph = event.get('phase', '')
                self.store.update(jid, stage=PHASES.get(ph, ph), progress={'phase': ph, 'kind': 'activity'})
            elif ev == 'progress':
                ph = event.get('phase', 'flito_sample_latent')
                self.store.update(
                    jid,
                    stage=PHASES.get(ph, '生成 3D 隐空间表示'),
                    progress={
                        'phase': ph,
                        'kind': 'sampling',
                        'current': event.get('step', 0),
                        'total': event.get('steps', params['steps']),
                    },
                )

        with self._gpu_lock:
            try:
                flito.check_files()
                check_canceled()
                request = {
                    'input': str(self.store.asset_path(job['input_id'])),
                    'output': str(out_dir),
                    'paths': flito.paths(),
                    'cache_key': flito.cache_key(params, job['input_id']),
                    'params': {
                        'quality': params.get('quality', flito.DEFAULT_QUALITY),
                        'remove_bg': params['remove_bg'],
                        'crop': params['crop'],
                        'fill_ratio': params['fill_ratio'],
                        'steps': params['steps'],
                        'cfg_scale': params.get('cfg_scale', 1.0),
                        'seed': params['seed'],
                        'subject_selection': params.get('subject_selection'),
                    },
                }
                with open(out_dir / 'worker.log', 'w', encoding='utf-8') as log:
                    flito_metrics = self.resident.execute(jid, request, log, on_event, check_canceled)
                check_canceled()
                ply_path = out_dir / 'model.ply'
                spz_path = out_dir / 'model.spz'
                preview_path = out_dir / 'preview.png'
                if not ply_path.is_file():
                    raise RuntimeError('FLiTo 引擎未生成 PLY 文件。')
                aid = self.store.commit_flito_job(
                    jid, ply_path, spz_path, preview_path, params['label'] + '.ply',
                    metrics={'flito': flito_metrics},
                )
                if aid is None:
                    raise Canceled()
            except Canceled:
                self.store.update(jid, state='canceled', stage='已取消', finished=time.time())
            except Exception as exc:
                self.store.update(jid, state='failed', stage='生成失败', error=str(exc), finished=time.time())
            finally:
                shutil.rmtree(out_dir, ignore_errors=True)


class App:
    def __init__(self, data_dir: Path, *, idle_seconds=600, start_worker=True):
        self.store = Store(data_dir)
        self.engine = FlitoEngine(self.store, idle_seconds=idle_seconds)
        self.web_dist = flito.PROJECT / 'web' / 'dist'
        if start_worker:
            self.engine.start()


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):
            pass

        def _send(self, status: int, body: bytes, ctype: str, headers=None):
            self.send_response(status)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store' if ctype.startswith('application/json') else 'public, max-age=3600')
            if headers:
                for k, v in headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(body)

        def _json(self, obj, status=200):
            self._send(status, json.dumps(obj, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')

        def _read_body(self, limit=32 * 1024 * 1024):
            length = int(self.headers.get('Content-Length', '0') or '0')
            if length < 0 or length > limit:
                raise InvalidRequest('请求内容过大。', status=413)
            return self.rfile.read(length) if length else b''

        def _read_json(self):
            raw = self._read_body(1024 * 1024)
            try:
                return json.loads(raw.decode('utf-8')) if raw else {}
            except ValueError as exc:
                raise InvalidRequest('JSON 格式不正确。') from exc

        def _serve_file(self, path: Path, *, cache='public, max-age=3600'):
            if not path.is_file():
                self._json({'error': 'Not found'}, 404)
                return
            ctype, _ = mimetypes.guess_type(str(path))
            if path.suffix in ('.ply', '.spz'):
                ctype = 'application/octet-stream'
            data = path.read_bytes()
            self._send(200, data, ctype or 'application/octet-stream', {'Cache-Control': cache})

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            try:
                parsed = urlsplit(self.path)
                path = parsed.path
                q = parse_qs(parsed.query)

                if path == '/api/health':
                    caps = flito.capabilities()
                    self._json({'status': 'ok', 'ready': caps['ready'], 'message': caps.get('message')})
                    return
                if path == '/api/state':
                    self._json(app.store.snapshot(
                        capabilities=flito.capabilities(),
                        residency=app.engine.resident.status(),
                    ))
                    return
                if path in ('/api/3d/library', '/api/library'):
                    mtype = q.get('media_type', ['3d' if path == '/api/3d/library' else 'image'])[0]
                    page = int(q.get('page', ['1'])[0])
                    limit = int(q.get('limit', ['60'])[0])
                    query = q.get('q', [''])[0]
                    self._json(app.store.library(media_type=mtype, page=page, limit=limit, query=query))
                    return
                if path.startswith('/api/3d/library/') and path.endswith('/context'):
                    aid = unquote(path[len('/api/3d/library/'):-len('/context')])
                    ctx = app.store.asset_context(aid)
                    if ctx is None:
                        self._json({'error': '未找到指定 3D 资产。'}, 404)
                    else:
                        self._json(ctx)
                    return
                if path.startswith('/media/'):
                    name = Path(unquote(path[len('/media/'):])).name
                    self._serve_file(app.store.media / name)
                    return

                # Serve static React SPA from web/dist
                rel = path.lstrip('/') or 'index.html'
                target = (app.web_dist / rel).resolve()
                if str(target).startswith(str(app.web_dist.resolve())) and target.is_file():
                    self._serve_file(target, cache='no-cache' if target.name == 'index.html' else 'public, max-age=31536000')
                else:
                    index = app.web_dist / 'index.html'
                    if index.is_file():
                        self._serve_file(index, cache='no-cache')
                    else:
                        self._json({'error': 'Frontend not built. Run: cd web && npm install && npm run build'}, 503)
            except InvalidRequest as exc:
                self._json({'error': exc.message, 'code': exc.code}, exc.status)
            except Exception as exc:
                self._json({'error': str(exc)}, 500)

        def do_POST(self):
            try:
                path = urlsplit(self.path).path
                if path == '/api/assets':
                    raw = self._read_body()
                    fname = unquote(self.headers.get('X-Filename', 'upload.png'))
                    asset = app.store.add_image(raw, fname)
                    self._json(asset, 201)
                    return
                if path in ('/api/3d/jobs', '/api/jobs'):
                    caps = flito.capabilities()
                    if not caps['ready']:
                        raise InvalidRequest(caps.get('message') or '引擎尚未就绪。', status=503)
                    kind, params, input_id = flito.validate_flito_job(self._read_json(), app.store)
                    job = app.store.enqueue(kind, params, input_id)
                    app.engine.notify()
                    self._json(job, 201)
                    return
                if path in ('/api/3d/segment', '/api/segment'):
                    body = self._read_json()
                    asset = app.store.asset(body.get('input_id'))
                    if asset['media_type'] != 'image':
                        raise InvalidRequest('仅支持对图片进行主体抠图预览。')
                    remove_bg = body.get('remove_bg', True)
                    if type(remove_bg) is not bool:
                        raise InvalidRequest('remove_bg 必须为布尔值。')
                    sel = flito.validate_subject_selection(body.get('subject_selection'), asset, allow_empty=True)
                    png_bytes, metrics = app.engine.segment(
                        app.store.asset_path(asset['id']), remove_bg=remove_bg, subject_selection=sel,
                    )
                    self._send(200, png_bytes, 'image/png', {
                        'Cache-Control': 'no-store',
                        'X-Flito-Segment-Metrics': json.dumps(metrics, ensure_ascii=False),
                    })
                    return
                if path.startswith('/api/jobs/') and path.endswith('/cancel'):
                    jid = unquote(path[len('/api/jobs/'):-len('/cancel')])
                    self._json(app.engine.cancel(jid))
                    return
                if path.startswith('/api/assets/') and path.endswith('/rename'):
                    aid = unquote(path[len('/api/assets/'):-len('/rename')])
                    body = self._read_json()
                    self._json(app.store.rename_asset(aid, body.get('name', '')))
                    return
                if path.startswith('/api/assets/') and path.endswith('/delete'):
                    aid = unquote(path[len('/api/assets/'):-len('/delete')])
                    app.store.delete_asset(aid)
                    self._json({'deleted': aid})
                    return
                self._json({'error': 'Not found'}, 404)
            except InvalidRequest as exc:
                self._json({'error': exc.message, 'code': exc.code}, exc.status)
            except Exception as exc:
                self._json({'error': str(exc)}, 500)

    return Handler


def serve(*, host='127.0.0.1', port=8790, data_dir: Path, idle_seconds=600):
    app = App(data_dir, idle_seconds=idle_seconds, start_worker=True)
    server = ThreadingHTTPServer((host, port), make_handler(app))
    print(f'FLiTo_HIP Studio running at http://{host}:{port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.engine.shutdown()
