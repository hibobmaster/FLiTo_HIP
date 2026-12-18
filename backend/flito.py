"""Pinned Apple FLiTo assets, C++ HIP resident worker, and request validation."""
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys

from .resident import ResidentProcess

PROJECT = Path(__file__).resolve().parent.parent
MODEL_ID = 'flito'
MODEL = 'apple/FLiTo'
REVISION = 'v1.0'
TRELLIS_REPO = 'microsoft/TRELLIS-image-large'
RMBG_REPO = 'briaai/RMBG-1.4'
SAM2_REPO = 'facebook/sam2.1-hiera-base-plus'
SAM2_REV = 'b7320756a13354e7530a63935656d35b2f91a290'
DINOV2_URL = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth'

FLITO_KINDS = ('image_to_3d',)
QUALITIES = ('fast', 'quality')
DEFAULT_QUALITY = 'fast'
SUPPORTED_STEPS = (1, 2, 4)
DEFAULT_STEPS = 1
DEFAULT_TEACHER_STEPS = 25
MIN_TEACHER_STEPS = 10
MAX_TEACHER_STEPS = 50
DEFAULT_CFG_SCALE = 3.0
DEFAULT_FILL_RATIO = 0.8

ROOT = PROJECT / '.runtime'
BINARY = ROOT / 'flito-worker'
NATIVE = PROJECT / 'native' / 'flito'
THIRDPARTY = PROJECT / 'native' / 'thirdparty'
MODELS = Path(os.environ.get('FLITO_MODELS_DIR', str(Path.home() / '.local/share/models/flito'))).expanduser()
PACKED = MODELS / 'packed'

CKPT = 'flito_1step.ckpt'
TEACHER_CKPT = 'flito_teacher_fm.ckpt'
LICENSE = 'LICENSE'
DINO_RAW = 'dinov2_vitl14_reg4_pretrain.pth'
TRELLIS_DEC = 'ckpts/ss_dec_conv3d_16l8_fp16.safetensors'
TRELLIS_CFG = 'ckpts/ss_dec_conv3d_16l8_fp16.json'
RMBG_RAW = 'rmbg-1.4/model.safetensors'
SAM2_RAW = 'sam2.1-hiera-base-plus/model.safetensors'

PACKED_DINO = 'flito_dino_bf16.safetensors'
PACKED_DIT = 'flito_dit_bf16.safetensors'
PACKED_TEACHER_DIT = 'flito_teacher_fm_bf16.safetensors'
PACKED_DECODER = 'flito_decoder_bf16.safetensors'
PACKED_RMBG = 'rmbg14_fused_fp16.safetensors'
PACKED_SAM2 = 'sam2_bplus_bf16.safetensors'

ASSETS = {
    CKPT: (4061199807, 'c60b0d0f33de5add2bd1e2e8c1ce5235b118c73766671aca38c73d9409415492'),
    TEACHER_CKPT: (3609873021, '1c1261da6daf2337d2d654116d24874c0aa2592d74538a05be5cc39e91fc7c6f'),
    LICENSE: (5815, '343c50837f76e2536440b8fd0faf5038cf75e883b49334b79a2f826f55510c5b'),
    DINO_RAW: (1217607321, '36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51'),
    TRELLIS_DEC: (147591972, '1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a'),
    TRELLIS_CFG: (245, '646781293f1cda74720de85d1cef50a957fb4aebd9a4bd014e454e32f2330ac5'),
    RMBG_RAW: (176381984, '46ef7fe46f2ae284d8f1aaa24bfa5fca5ef25a34e2c7caa890a0029eb100e87f'),
    SAM2_RAW: (323476296, '2012733a0de5d03efd1bba550a2847c4551be9ef2e0d497c83074df66189f780'),
}

IDENTITY = {
    'model': MODEL,
    'revision': REVISION,
    'checkpoint': CKPT,
    'backend': 'flito-cpp-hip',
    'precision': 'BF16 / FP16',
    'compute': 'AMD HIP (RDNA / ROCm)',
    'quantization': 'BF16 (fused w13 SwiGLU / fused RMBG-1.4)',
    'compile': 'native-cpp-hip',
    'input_resolution': 518,
    'output_format': '3DGS PLY + SPZ',
}


class InvalidRequest(Exception):
    def __init__(self, message, *, code='invalid_request', status=400):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status


def fingerprint(path: Path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns]


@lru_cache(maxsize=64)
def file_hash(path_str: str, _stat):
    h = hashlib.sha256()
    with open(path_str, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def paths():
    return {
        'dino': str(PACKED / PACKED_DINO),
        'dit': str(PACKED / PACKED_DIT),
        'teacher_dit': str(PACKED / PACKED_TEACHER_DIT),
        'decoder': str(PACKED / PACKED_DECODER),
        'rmbg': str(PACKED / PACKED_RMBG),
        'sam2': str(PACKED / PACKED_SAM2),
    }


def runtime_files():
    sources = sorted(p for p in NATIVE.iterdir() if p.suffix in ('.h', '.cpp', '.hip')) if NATIVE.is_dir() else []
    return [BINARY, *sources, *(Path(p) for p in paths().values())]


def check_files():
    if not os.access(BINARY, os.X_OK) or not (ROOT / 'manifest.json').is_file():
        raise ValueError('请先运行 python install.py 编译 FLiTo C++ HIP 引擎并准备模型权重。')
    records = json.loads((ROOT / 'manifest.json').read_text())
    if not isinstance(records, dict):
        raise ValueError('安装清单损坏，请重新运行 python install.py。')
    files = runtime_files()
    if set(records) != {str(p) for p in files}:
        raise ValueError('引擎文件列表已变化，请重新运行 python install.py。')
    for path in files:
        record = records.get(str(path), {})
        if not isinstance(record, dict) or record.get('stat') != fingerprint(path):
            raise ValueError(f'文件已变化，请重新运行 python install.py 校验：{path.name}')
        if path.parent == NATIVE or path == BINARY:
            if file_hash(str(path), tuple(record['stat'])) != record.get('sha256'):
                raise ValueError(f'文件校验失败：{path.name}')


def availability():
    try:
        check_files()
        return {'ready': True}
    except (OSError, ValueError) as exc:
        return {'ready': False, 'message': str(exc)}


def capabilities():
    status = availability()
    return {
        'ready': bool(status['ready']),
        'message': status.get('message'),
        'model': MODEL,
        'revision': REVISION,
        'checkpoint': CKPT,
        'backend': IDENTITY['backend'],
        'precision': IDENTITY['precision'],
        'compute': IDENTITY['compute'],
        'input_resolution': 518,
        'qualities': list(QUALITIES),
        'default_quality': DEFAULT_QUALITY,
        'default_steps': DEFAULT_STEPS,
        'supported_steps': list(SUPPORTED_STEPS),
        'default_teacher_steps': DEFAULT_TEACHER_STEPS,
        'default_cfg_scale': DEFAULT_CFG_SCALE,
        'default_remove_bg': True,
        'default_crop': True,
        'default_fill_ratio': DEFAULT_FILL_RATIO,
        'output_formats': ['ply', 'spz'],
    }


def validate_subject_selection(value, asset, *, allow_empty=False):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise InvalidRequest('主体选区格式不正确。')
    allowed = {'width', 'height', 'mode', 'box', 'points', 'strokes', 'feather'}
    if set(value) - allowed:
        raise InvalidRequest('主体选区包含未知字段。')
    width = value.get('width', asset['width'])
    height = value.get('height', asset['height'])
    if (width, height) != (asset['width'], asset['height']):
        raise InvalidRequest('主体选区与原图尺寸不匹配，请重新选择主体。')
    mode = value.get('mode', 'smart')
    if mode not in ('smart', 'manual'):
        raise InvalidRequest('主体选择模式仅支持 smart 或 manual。')
    feather = value.get('feather', 2)
    if type(feather) is not int or not 0 <= feather <= 16:
        raise InvalidRequest('主体边缘羽化支持 0–16 像素。')

    box = value.get('box')
    cleaned_box = None
    if box is not None:
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= float(v) <= 1 for v in box)
        ):
            raise InvalidRequest('框选区域坐标格式不正确。')
        x0, y0, x1, y1 = [round(float(v), 5) for v in box]
        if x1 - x0 < 0.02 or y1 - y0 < 0.02:
            raise InvalidRequest('框选区域过小，请框选完整主体。')
        cleaned_box = [x0, y0, x1, y1]

    raw_points = value.get('points', [])
    if not isinstance(raw_points, list) or len(raw_points) > 16:
        raise InvalidRequest('主体点击标记最多支持 16 个。')
    cleaned_points = []
    for pt in raw_points:
        if not isinstance(pt, list) or len(pt) not in (2, 3):
            raise InvalidRequest('主体点击坐标格式不正确。')
        if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= float(v) <= 1 for v in pt[:2]):
            raise InvalidRequest('主体点击坐标须位于图片内。')
        label = 1
        if len(pt) == 3:
            if type(pt[2]) is not int or pt[2] not in (0, 1):
                raise InvalidRequest('主体点击标记类型须为 0（排除）或 1（保留）。')
            label = pt[2]
        cleaned_points.append([round(float(pt[0]), 5), round(float(pt[1]), 5), label])

    raw_strokes = value.get('strokes', [])
    if not isinstance(raw_strokes, list) or len(raw_strokes) > 64:
        raise InvalidRequest('主体精修笔刷最多支持 64 笔。')
    cleaned_strokes, total_pts = [], 0
    for st in raw_strokes:
        if not isinstance(st, dict):
            raise InvalidRequest('笔刷笔画格式不正确。')
        size, erase, pts = st.get('size'), st.get('erase', False), st.get('points')
        if (
            type(size) not in (int, float)
            or not math.isfinite(size)
            or not 0.004 <= float(size) <= 0.5
            or type(erase) is not bool
            or not isinstance(pts, list)
            or not pts
        ):
            raise InvalidRequest('笔刷参数格式不正确。')
        total_pts += len(pts)
        if total_pts > 2000:
            raise InvalidRequest('主体选区过于复杂，请简化笔画。')
        cpts = []
        for pt in pts:
            if (
                not isinstance(pt, list)
                or len(pt) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= float(v) <= 1 for v in pt)
            ):
                raise InvalidRequest('笔刷坐标须位于图片内。')
            cpts.append([round(float(pt[0]), 5), round(float(pt[1]), 5)])
        cleaned_strokes.append({'size': round(float(size), 4), 'erase': erase, 'points': cpts})

    if mode == 'manual' and not any(not s['erase'] for s in cleaned_strokes):
        raise InvalidRequest('手动涂抹模式请至少使用保留笔刷涂抹主体区域。')
    if not allow_empty and cleaned_box is None and not cleaned_points and not cleaned_strokes:
        return None
    return {
        'width': asset['width'],
        'height': asset['height'],
        'mode': mode,
        'box': cleaned_box,
        'points': cleaned_points,
        'strokes': cleaned_strokes,
        'feather': feather,
    }


def validate_flito_job(payload, store):
    if not isinstance(payload, dict) or payload.get('kind', 'image_to_3d') not in FLITO_KINDS:
        raise InvalidRequest('仅支持 image_to_3d 任务。')
    allowed = {
        'kind', 'input_id', 'quality', 'remove_bg', 'crop', 'fill_ratio',
        'steps', 'cfg_scale', 'seed', 'label', 'subject_selection',
    }
    if set(payload) - allowed:
        raise InvalidRequest('请求包含未知字段。')
    input_id = payload.get('input_id')
    asset = store.asset(input_id)
    if asset['media_type'] != 'image':
        raise InvalidRequest('请选择 PNG、JPEG 或 WebP 图片进行 3D 生成。')

    quality = payload.get('quality', DEFAULT_QUALITY)
    if quality not in QUALITIES:
        raise InvalidRequest('生成品质仅支持 fast（极速 1-step）或 quality（高质量精雕 Teacher FM）。')

    remove_bg = payload.get('remove_bg', True)
    if type(remove_bg) is not bool:
        raise InvalidRequest('背景移除参数格式不正确。')

    crop = payload.get('crop', True)
    if type(crop) is not bool:
        raise InvalidRequest('自动居中裁切参数格式不正确。')

    fill_ratio = payload.get('fill_ratio', DEFAULT_FILL_RATIO)
    if type(fill_ratio) not in (int, float) or not 0.5 <= float(fill_ratio) <= 0.95:
        raise InvalidRequest('主体占比须在 0.50 到 0.95 之间。')
    fill_ratio = round(float(fill_ratio), 2)

    if quality == 'quality':
        steps = payload.get('steps', DEFAULT_TEACHER_STEPS)
        if type(steps) is not int or not MIN_TEACHER_STEPS <= steps <= MAX_TEACHER_STEPS:
            raise InvalidRequest(f'高质量精雕模式步数须为 {MIN_TEACHER_STEPS}–{MAX_TEACHER_STEPS} 的整数（推荐 25 步）。')
        cfg_scale = payload.get('cfg_scale', DEFAULT_CFG_SCALE)
        if type(cfg_scale) not in (int, float) or not math.isfinite(cfg_scale) or not 1.0 <= float(cfg_scale) <= 7.0:
            raise InvalidRequest('CFG 引导强度须在 1.0 到 7.0 之间（推荐 3.0）。')
        cfg_scale = round(float(cfg_scale), 2)
    else:
        steps = payload.get('steps', DEFAULT_STEPS)
        if type(steps) is not int or steps not in SUPPORTED_STEPS:
            raise InvalidRequest('极速模式步数支持 1、2 或 4 步（推荐 1 步）。')
        cfg_scale = 1.0

    seed = payload.get('seed')
    if seed is not None:
        if type(seed) is not int or not 0 <= seed < 2 ** 32:
            raise InvalidRequest('随机种子须为 0 至 4294967295 的整数。')
    else:
        seed = secrets.randbelow(2 ** 32)

    subject_selection = validate_subject_selection(payload.get('subject_selection'), asset)

    label = payload.get('label', '')
    if not isinstance(label, str):
        raise InvalidRequest('作品名称格式不正确。')
    base_name = re.sub(r'\.(png|jpe?g|webp|svg|ply|spz)$', '', asset['name'], flags=re.IGNORECASE).strip()
    label = label.strip()[:40] or f'{base_name[:28]} · 3D'.strip(' ·')

    identity = dict(IDENTITY)
    if quality == 'quality':
        identity['checkpoint'] = TEACHER_CKPT
        identity['quantization'] = 'BF16 (Teacher FM 28-block Heun + CFG)'

    return 'image_to_3d', {
        'label': label,
        'quality': quality,
        'remove_bg': remove_bg,
        'crop': crop,
        'fill_ratio': fill_ratio,
        'steps': steps,
        'cfg_scale': cfg_scale,
        'seed': seed,
        'subject_selection': subject_selection,
        'source_width': asset['width'],
        'source_height': asset['height'],
        **identity,
    }, input_id


def cache_key(params, input_id):
    values = [2, REVISION, input_id, params['remove_bg'], params['crop'], params['fill_ratio'],
              params.get('subject_selection')]
    return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def discover_lib_paths():
    """Find LibTorch + ROCm shared library directories from the active Python environment."""
    libs = []
    try:
        import sysconfig
        purelib = Path(sysconfig.get_path('purelib'))
    except Exception:
        purelib = Path(sys.prefix) / 'lib'
    for candidate in (
        purelib / 'torch/lib',
        purelib / '_rocm_sdk_core/lib',
        purelib / '_rocm_sdk_libraries/lib',
        purelib / '_rocm_sdk_core/lib/rocm_sysdeps/lib',
        purelib / '_rocm_sdk_core/lib/host-math/lib',
        Path('/opt/rocm/lib'),
    ):
        if candidate.is_dir():
            libs.append(str(candidate))
    existing = os.environ.get('LD_LIBRARY_PATH')
    if existing:
        libs.append(existing)
    return os.pathsep.join(libs)


class FlitoResident(ResidentProcess):
    def __init__(self, *, idle_seconds=600):
        env = dict(
            os.environ,
            MIOPEN_FIND_MODE='FAST',
            OMP_NUM_THREADS='4',
            LD_LIBRARY_PATH=discover_lib_paths(),
        )
        super().__init__([str(BINARY)], cwd=PROJECT, env=env, idle_seconds=idle_seconds, timeout=600)
