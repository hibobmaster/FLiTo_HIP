#!/usr/bin/env python3
"""Build the native C++20/HIP Apple FLiTo inference engine and download/verify/pack pinned weights."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile
import urllib.request

from backend import flito as model
from backend.flito_pack import pack_all

ROOT, NATIVE, THIRDPARTY, MODELS, PACKED = model.ROOT, model.NATIVE, model.THIRDPARTY, model.MODELS, model.PACKED
MANIFEST = ROOT / 'manifest.json'
BUILD = ROOT / 'build.json'


def digest(path: Path) -> str:
    return model.file_hash(str(path), tuple(model.fingerprint(path)))


def build_hashes() -> dict:
    return {str(p): digest(p) for p in model.runtime_files() if p.parent in (NATIVE, ROOT)}


def detect_gpu_arch(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    env_arch = os.environ.get('HIP_ARCH', '').strip()
    if env_arch:
        return env_arch
    try:
        import torch
        if torch.cuda.is_available():
            arch = getattr(torch.cuda.get_device_properties(0), 'gcnArchName', '') or ''
            arch = arch.split(':', 1)[0].strip()
            if arch.startswith('gfx'):
                return arch
    except Exception:
        pass
    return 'gfx1201'


def build(work: Path, *, arch: str, tests: bool = False):
    torch_dir = Path(sysconfig.get_path('purelib')) / 'torch'
    rocm_root = Path(os.environ.get('ROCM_PATH', '/opt/rocm'))
    flags = [
        '-std=c++20', '-O3', '-DNDEBUG', '-D__HIP_PLATFORM_AMD__',
        '-isystem', str(THIRDPARTY),
        f'-I{torch_dir}/include', f'-I{torch_dir}/include/torch/csrc/api/include',
        f'-I{rocm_root}/include',
    ]
    print(f'Compiling kernels.hip for {arch}...', flush=True)
    subprocess.run([
        'hipcc', '-O3', '-std=c++20', f'--offload-arch={arch}',
        '-c', str(NATIVE / 'kernels.hip'), '-o', str(work / 'kernels.o'),
    ], check=True)
    entry = [NATIVE / 'test_flito.cpp'] if tests else [NATIVE / 'worker.cpp']
    target = ROOT / 'test-flito' if tests else model.BINARY
    print(f'Linking {target.name}...', flush=True)
    subprocess.run([
        'c++', *flags, *map(str, entry), str(NATIVE / 'image.cpp'), str(work / 'kernels.o'),
        f'-L{torch_dir}/lib', f'-L{rocm_root}/lib',
        '-Wl,--allow-shlib-undefined', '-Wl,--no-as-needed',
        '-ltorch_hip', '-ltorch_cpu', '-lc10', '-lc10_hip', '-lamdhip64',
        '-lz', '-lwebp', '-o', str(work / 'worker'),
    ], check=True)
    (work / 'worker').replace(target)
    if not tests:
        BUILD.write_text(json.dumps({'arch': arch, 'hashes': build_hashes()}, indent=2))
    print(f'Built {target}', flush=True)


def require(path: Path, size: int, sha: str):
    if not path.is_file() or path.stat().st_size != size or digest(path) != sha:
        raise ValueError(f'Missing or SHA-256 mismatch: {path}')


def prepare_asset(name: str, size: int, sha: str):
    path = MODELS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        if name == model.DINO_RAW:
            print(f'Downloading {name}...', flush=True)
            tmp = path.with_suffix('.tmp')
            urllib.request.urlretrieve(model.DINOV2_URL, tmp)
            tmp.replace(path)
        else:
            from huggingface_hub import hf_hub_download
            token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
            if name in (model.CKPT, model.TEACHER_CKPT, model.LICENSE):
                repo, revision, source, target_dir = model.MODEL, model.REVISION, name, MODELS
            elif name in (model.TRELLIS_DEC, model.TRELLIS_CFG):
                repo, revision, source, target_dir = model.TRELLIS_REPO, 'main', name, MODELS
            elif name == model.RMBG_RAW:
                repo, revision, source, target_dir = model.RMBG_REPO, 'main', 'model.safetensors', MODELS / 'rmbg-1.4'
            elif name == model.SAM2_RAW:
                repo, revision, source, target_dir = model.SAM2_REPO, model.SAM2_REV, 'model.safetensors', MODELS / 'sam2.1-hiera-base-plus'
            else:
                raise ValueError(f'Unknown asset: {name}')
            print(f'Downloading {repo}/{source}...', flush=True)
            result = Path(hf_hub_download(repo, source, revision=revision, local_dir=target_dir, token=token))
            if result != path:
                result.replace(path)
    require(path, size, sha)
    print(f'Verified {name}', flush=True)


def install(repack: bool = False):
    if not BUILD.is_file() or json.loads(BUILD.read_text()).get('hashes') != build_hashes():
        raise ValueError('Please compile the native engine first with: python install.py')
    for name, (size, sha) in model.ASSETS.items():
        prepare_asset(name, size, sha)
    packed_paths = [Path(p) for p in model.paths().values()]
    if repack or not all(p.is_file() for p in packed_paths):
        pack_all(MODELS, PACKED)
    records = {str(p): {'stat': model.fingerprint(p), 'sha256': digest(p)} for p in model.runtime_files()}
    temp = MANIFEST.with_suffix('.tmp')
    temp.write_text(json.dumps(records, indent=2))
    temp.replace(MANIFEST)
    model.check_files()
    print('FLiTo_HIP engine and packed weights are ready.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--build-only', action='store_true', help='Compile C++/HIP binaries only')
    action.add_argument('--build-tests', action='store_true', help='Compile native unit tests only')
    action.add_argument('--weights-only', action='store_true', help='Verify and pack weights only')
    parser.add_argument('--repack', action='store_true', help='Force repacking safetensors weights')
    parser.add_argument('--arch', default=None, help='Target AMD GPU arch (default: auto-detect, e.g. gfx1201)')
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    gpu_arch = detect_gpu_arch(args.arch)
    if not args.weights_only:
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            build(Path(directory), arch=gpu_arch, tests=args.build_tests)
    if not args.build_only and not args.build_tests:
        install(args.repack)
