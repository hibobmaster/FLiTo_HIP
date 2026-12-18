"""Single-request resident C++ HIP subprocess supervisor with bounded idle residency."""
import json
import os
import queue
import signal
import subprocess
import threading
import time


class ResidentOutputError(RuntimeError):
    """Raised when a healthy resident worker reports an output-level validation failure."""


class ResidentProcess:
    def __init__(self, command, *, cwd, env=None, idle_seconds=600, timeout=900):
        self.command, self.cwd, self.env = command, cwd, env
        self.idle_seconds, self.timeout = idle_seconds, timeout
        self._lock = threading.Lock()
        self._proc = None
        self._job_id = None
        self._reader = None
        self._lines = None
        self._last_used = None
        self._expires_at = None
        self._state = 'unloaded'
        self._memory = {}
        self._reason = '未加载'

    def status(self):
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            return {
                'state': self._state if alive else 'unloaded',
                'pid': self._proc.pid if alive else None,
                'idle_seconds': self.idle_seconds,
                'expires_at': self._expires_at if alive else None,
                'memory': dict(self._memory) if alive else {},
                'reason': self._reason,
            }

    @staticmethod
    def _signal(proc, sig):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass

    def cancel(self, job_id):
        with self._lock:
            if self._proc is not None and self._job_id == job_id:
                self._signal(self._proc, signal.SIGTERM)

    def stop(self, reason='已释放显存'):
        with self._lock:
            proc, reader = self._proc, self._reader
            self._state, self._reason = 'unloading', reason
        if proc is not None:
            self._signal(proc, signal.SIGTERM)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
            self._signal(proc, signal.SIGKILL)
            proc.wait(timeout=10)
            proc.stdin.close()
            reader.join(timeout=3)
        with self._lock:
            self._proc = self._reader = self._lines = self._job_id = None
            self._last_used = self._expires_at = None
            self._memory, self._state = {}, 'unloaded'

    def expire_idle(self):
        with self._lock:
            expired = (
                self._proc is not None
                and self._job_id is None
                and self._last_used is not None
                and time.monotonic() - self._last_used >= self.idle_seconds
            )
            died = self._proc is not None and self._proc.poll() is not None
        if expired or died:
            self.stop('空闲到期，已释放显存' if expired else '进程已退出，下次请求重新加载')

    def _start(self):
        lines = queue.Queue()
        proc = subprocess.Popen(
            self.command,
            cwd=self.cwd,
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )

        def read():
            try:
                for line in proc.stdout:
                    lines.put(line)
            finally:
                proc.stdout.close()
                lines.put(None)

        reader = threading.Thread(target=read, name='flito-worker-events', daemon=True)
        with self._lock:
            self._proc, self._lines, self._reader = proc, lines, reader
            self._state, self._reason = 'loading', ''
        reader.start()

    def execute(self, job_id, request, log, on_event, check_canceled):
        check_canceled()
        self.expire_idle()
        if self._proc is None:
            self._start()
        with self._lock:
            proc, lines = self._proc, self._lines
            self._job_id, self._expires_at = job_id, None
            if self._state == 'resident':
                self._state = 'running'
        try:
            check_canceled()
            proc.stdin.write(json.dumps({'job_id': job_id, **request}, ensure_ascii=False) + '\n')
            proc.stdin.flush()
            deadline = time.monotonic() + self.timeout
            while True:
                check_canceled()
                if time.monotonic() >= deadline:
                    raise RuntimeError('3D 推理超时，已释放模型；下次请求会自动重新加载。')
                try:
                    line = lines.get(timeout=0.2)
                except queue.Empty:
                    check_canceled()
                    if proc.poll() is not None:
                        raise RuntimeError(f'FLiTo 常驻进程意外退出（exit={proc.returncode}）。')
                    continue
                check_canceled()
                if line is None:
                    raise RuntimeError('FLiTo 常驻进程已断开。')
                log.write(line)
                log.flush()
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get('job_id') not in (None, job_id):
                    raise RuntimeError('常驻进程返回了错误的任务 ID。')
                with self._lock:
                    if 'memory' in event:
                        self._memory = event['memory']
                    if event.get('event') == 'ready':
                        self._state = 'running'
                if event.get('event') == 'error':
                    msg = event.get('message', '3D 推理失败。')
                    if event.get('kind') == 'output':
                        with self._lock:
                            self._job_id, self._state = None, 'resident'
                            self._last_used = time.monotonic()
                            self._expires_at = time.time() + self.idle_seconds
                        raise ResidentOutputError(msg)
                    raise RuntimeError(msg)
                on_event(event)
                if event.get('event') == 'result':
                    check_canceled()
                    with self._lock:
                        self._job_id, self._state = None, 'resident'
                        self._last_used = time.monotonic()
                        self._expires_at = time.time() + self.idle_seconds
                    return event['metrics']
        except ResidentOutputError:
            raise
        except BaseException:
            self.stop('任务中断，已释放显存')
            raise
