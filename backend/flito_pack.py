"""Convert Apple FLiTo, DINOv2, TRELLIS SS decoder, BRIA RMBG-1.4, and SAM 2.1 Base+ into fused safetensors for C++ HIP."""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def _fuse_conv_bn(conv_w, conv_b, bn_w, bn_b, bn_mean, bn_var, eps=1e-5):
    inv_std = torch.rsqrt(bn_var.float() + eps)
    scale = bn_w.float() * inv_std
    w = conv_w.float() * scale.view(-1, 1, 1, 1)
    b = (conv_b.float() - bn_mean.float()) * scale + bn_b.float()
    return w.to(torch.float16).contiguous(), b.to(torch.float16).contiguous()


def pack_rmbg(raw_path: Path, out_path: Path):
    sd = load_file(str(raw_path))
    packed = {}
    conv_prefixes = set()
    for k in sd:
        if k.endswith('.conv_s1.weight'):
            conv_prefixes.add(k[:-len('.conv_s1.weight')])
    for prefix in sorted(conv_prefixes):
        w, b = _fuse_conv_bn(
            sd[f'{prefix}.conv_s1.weight'],
            sd[f'{prefix}.conv_s1.bias'],
            sd[f'{prefix}.bn_s1.weight'],
            sd[f'{prefix}.bn_s1.bias'],
            sd[f'{prefix}.bn_s1.running_mean'],
            sd[f'{prefix}.bn_s1.running_var'],
        )
        packed[f'{prefix}.weight'] = w
        packed[f'{prefix}.bias'] = b
    for k in ('conv_in.weight', 'conv_in.bias',
              *(f'side{i}.{s}' for i in range(1, 7) for s in ('weight', 'bias'))):
        packed[k] = sd[k].to(torch.float16).contiguous()
    tmp = out_path.with_suffix('.tmp')
    save_file(packed, str(tmp), metadata={'format': 'rmbg14_fused_fp16'})
    tmp.replace(out_path)
    print(f'Packed RMBG-1.4 ({len(packed)} tensors) -> {out_path.name}', flush=True)


def pack_dino(dino_pth: Path, flito_sd: dict, out_path: Path):
    sd = torch.load(str(dino_pth), map_location='cpu', weights_only=True)
    packed = {}
    for k, v in sd.items():
        if k == 'mask_token':
            continue
        if k in ('norm.weight', 'norm.bias'):
            continue
        # Keep LayerScale gammas and LayerNorm params in BF16 (accumulated in FP32 in kernels)
        packed['dino.' + k] = v.to(torch.bfloat16).contiguous()
    for k in ('patch_encoder.learnable_paddings',
              'patch_encoder.learnable_model.weight',
              'patch_encoder.learnable_model.bias'):
        packed[k] = flito_sd[k].to(torch.bfloat16).contiguous()
    tmp = out_path.with_suffix('.tmp')
    save_file(packed, str(tmp), metadata={
        'format': 'flito_dino_bf16',
        'layers': '4,11,17,23',
        'image_size': '518',
        'patch_size': '14',
        'num_registers': '4',
    })
    tmp.replace(out_path)
    print(f'Packed DINOv2 + patch_encoder ({len(packed)} tensors) -> {out_path.name}', flush=True)


def pack_dit(flito_sd: dict, hp: dict, out_path: Path):
    prefix = 'velocity_estimator_ema.module.'
    packed = {}
    num_blocks = int(hp['velocity_estimator_config']['params']['num_shared_blocks'])
    for k, v in flito_sd.items():
        if not k.startswith(prefix):
            continue
        rel = k[len(prefix):]
        # Fuse w1 and w3 into w13 for single-GEMM SwiGLU on gfx1201
        if '.mlp.w1.weight' in rel or '.mlp.w3.weight' in rel:
            continue
        if rel.endswith('.freqs'):
            packed[rel] = v.to(torch.float32).contiguous()
        else:
            packed[rel] = v.to(torch.bfloat16).contiguous()
    for i in range(num_blocks):
        w1 = flito_sd[f'{prefix}shared_blocks.{i}.mlp.w1.weight']
        w3 = flito_sd[f'{prefix}shared_blocks.{i}.mlp.w3.weight']
        packed[f'shared_blocks.{i}.mlp.w13.weight'] = torch.cat([w1, w3], dim=0).to(torch.bfloat16).contiguous()
    p = hp['velocity_estimator_config']['params']
    meta = {
        'format': 'flito_dit_bf16',
        'num_latent': str(hp['num_latent']),
        'dim_latent': '32',
        'dim_hidden': str(p['dim_hidden']),
        'num_heads': str(p['num_self_heads']),
        'num_blocks': str(num_blocks),
        'num_time_start_tokens': str(p['num_time_start_tokens']),
        'num_time_end_tokens': str(p['num_time_end_tokens']),
        'num_time_delta_tokens': str(p['num_time_delta_tokens']),
        'latent_mean': f"{float(hp['latent_mean']):.10g}",
        'latent_std': f"{float(hp['latent_std']):.10g}",
    }
    tmp = out_path.with_suffix('.tmp')
    save_file(packed, str(tmp), metadata=meta)
    tmp.replace(out_path)
    print(f'Packed FLiTo DiT ({len(packed)} tensors) -> {out_path.name}', flush=True)


def pack_teacher_fm(ckpt_path: Path, out_path: Path):
    """Pack Apple FLiTo Teacher Flow Matching DiT (28 blocks, CFG) + its matching patch_encoder branch."""
    print(f'Loading {ckpt_path.name} for Teacher FM weight packing...', flush=True)
    ckpt = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
    sd = ckpt['state_dict']
    hp = ckpt['hyper_parameters']
    p = hp['velocity_estimator_config']['params']
    prefix = 'velocity_estimator_ema.module.'
    num_blocks = int(p['num_blocks'])
    packed = {}

    # Prebake pos_embed = pos_proj(pos_mtx) if pos_proj is present (matches DiffusionTransformer.forward_features)
    pos_mtx = sd[prefix + 'pos_mtx'].float()
    if (prefix + 'pos_proj.weight') in sd:
        pos_embed = F.linear(pos_mtx, sd[prefix + 'pos_proj.weight'].float(), sd[prefix + 'pos_proj.bias'].float())
    else:
        pos_embed = pos_mtx
    packed['pos_embed'] = pos_embed.to(torch.bfloat16).contiguous()

    skip_rel = {'pos_mtx', 'pos_proj.weight', 'pos_proj.bias'}
    for k, v in sd.items():
        if not k.startswith(prefix):
            continue
        rel = k[len(prefix):]
        if rel in skip_rel or '.mlp.w1.weight' in rel or '.mlp.w3.weight' in rel:
            continue
        if rel == 't_embedder.freq_bands':
            packed[rel] = v.to(torch.float32).contiguous()
        else:
            packed[rel] = v.to(torch.bfloat16).contiguous()

    for i in range(num_blocks):
        w1 = sd[f'{prefix}blocks.{i}.mlp.w1.weight']
        w3 = sd[f'{prefix}blocks.{i}.mlp.w3.weight']
        packed[f'blocks.{i}.mlp.w13.weight'] = torch.cat([w1, w3], dim=0).to(torch.bfloat16).contiguous()

    # Teacher FM has its own learned RGBA patch_encoder weights (frozen DINOv2 backbone is shared)
    for k in ('patch_encoder.learnable_paddings',
              'patch_encoder.learnable_model.weight',
              'patch_encoder.learnable_model.bias'):
        packed[k] = sd[k].to(torch.bfloat16).contiguous()

    meta = {
        'format': 'flito_teacher_fm_bf16',
        'num_latent': str(p['num_latent']),
        'dim_latent': str(p['dim_latent']),
        'dim_hidden': str(p['dim_hidden']),
        'num_heads': str(p['num_self_heads']),
        'num_blocks': str(num_blocks),
        't_eps': f"{float(hp.get('t_eps', 0.0001)):.10g}",
        'latent_mean': f"{float(hp['latent_mean']):.10g}",
        'latent_std': f"{float(hp['latent_std']):.10g}",
    }
    tmp = out_path.with_suffix('.tmp')
    save_file(packed, str(tmp), metadata=meta)
    tmp.replace(out_path)
    print(f'Packed FLiTo Teacher FM ({len(packed)} tensors, {out_path.stat().st_size / 1e6:.1f} MB) -> {out_path.name}', flush=True)
    del ckpt, sd


def pack_decoder(flito_sd: dict, trellis_path: Path, out_path: Path):
    packed = {}
    # 1. Prebake voxel_decoder 16^3 init_query + FourierEmbed(zyx)
    vp = 'pretrained_tokenizer.voxel_decoder.'
    q = 16
    coords_1d = (torch.arange(q, dtype=torch.float32) + 0.5) * (2.0 / q) - 1.0
    gz, gy, gx = torch.meshgrid(coords_1d, coords_1d, coords_1d, indexing='ij')
    zyx = torch.stack([gz, gy, gx], dim=-1)  # (16, 16, 16, 3)
    freq_bands = flito_sd[vp + 'net.zyx_pos_encoder.freq_bands'].float()  # (128,)
    ang = zyx.unsqueeze(-1) * freq_bands  # (16, 16, 16, 3, 128)
    pose = torch.cat([zyx, torch.sin(ang).reshape(q, q, q, -1), torch.cos(ang).reshape(q, q, q, -1)], dim=-1)
    init_q = flito_sd[vp + 'net.init_query'].float() + F.linear(
        pose,
        flito_sd[vp + 'net.init_query_linear.weight'].float(),
        flito_sd[vp + 'net.init_query_linear.bias'].float(),
    )
    packed['voxel.init_query'] = init_q.reshape(q * q * q, -1).to(torch.bfloat16).contiguous()

    skip_voxel = {
        vp + 'net.init_query',
        vp + 'net.zyx_pos_encoder.freq_bands',
        vp + 'net.init_query_linear.weight',
        vp + 'net.init_query_linear.bias',
    }
    for k, v in flito_sd.items():
        if k.startswith(vp) and k not in skip_voxel:
            rel = k[len(vp):]
            packed['voxel.' + rel] = v.to(torch.bfloat16).contiguous()

    # 2. GaussianDecoderXv
    gp = 'pretrained_tokenizer.gs_decoder.'
    for k, v in flito_sd.items():
        if k.startswith(gp):
            rel = k[len(gp):]
            if rel == 'xyz_encoding.freq_bands':
                packed['gs.' + rel] = v.to(torch.float32).contiguous()
            else:
                packed['gs.' + rel] = v.to(torch.bfloat16).contiguous()

    # 3. TRELLIS SparseStructureDecoder (keep FP16/FP32 exact as trained, cast convs to BF16/FP16? Keep exact dtype!)
    tsd = load_file(str(trellis_path))
    for k, v in tsd.items():
        # Store conv weights in BF16 and norms/out_layer in FP32 for numerical stability on gfx1201
        if '.norm' in k or k.startswith('out_layer.') or k.startswith('input_layer.'):
            packed['ss.' + k] = v.to(torch.float32).contiguous()
        else:
            packed['ss.' + k] = v.to(torch.bfloat16).contiguous()

    tmp = out_path.with_suffix('.tmp')
    save_file(packed, str(tmp), metadata={
        'format': 'flito_decoder_bf16',
        'voxel_blocks': '4',
        'gs_blocks': '6',
        'gs_expansion_ratio': '64',
        'region_scaling': '0.05',
        'scaling_scalar': '0.01',
        'min_scaling': '0.001',
        'opacity_logit_bias': '0.1',
        'self_cell_width': '0.25',
    })
    tmp.replace(out_path)
    print(f'Packed Voxel + TRELLIS + Gaussian decoders ({len(packed)} tensors) -> {out_path.name}', flush=True)


def pack_sam2(src_path: Path, out_path: Path):
    """Pack SAM 2.1 Hiera Base+ image encoder + prompt encoder + mask decoder in BF16 (prebaked pos embeds)."""
    out = {}
    with safe_open(str(src_path), framework='pt', device='cpu') as f:
        pe = f.get_tensor('vision_encoder.backbone.pos_embed').float()
        pe_w = f.get_tensor('vision_encoder.backbone.pos_embed_window').float()
        pe_256 = F.interpolate(pe, size=(256, 256), mode='bicubic', align_corners=False)
        pe_256 = pe_256 + pe_w.repeat(1, 1, 32, 32)
        out['vision.pos_embed_256'] = pe_256.permute(0, 2, 3, 1).contiguous().to(torch.bfloat16)

        mat = f.get_tensor('shared_image_embedding.positional_embedding').float()
        grid = torch.ones((64, 64), dtype=torch.float32)
        y = (grid.cumsum(dim=0) - 0.5) / 64.0
        x = (grid.cumsum(dim=1) - 0.5) / 64.0
        coords = (2.0 * torch.stack([x, y], dim=-1) - 1.0) @ mat * (2.0 * math.pi)
        image_pe = torch.cat([coords.sin(), coords.cos()], dim=-1).permute(2, 0, 1).unsqueeze(0)
        out['prompt.image_pe_64'] = image_pe.contiguous().to(torch.bfloat16)
        out['prompt.pe_matrix'] = mat.contiguous()

        no_mem = f.get_tensor('no_memory_embedding').float().view(1, 256, 1, 1)
        out['vision.no_memory_embedding'] = no_mem.contiguous().to(torch.bfloat16)

        for k in f.keys():
            if k in ('vision_encoder.backbone.pos_embed', 'vision_encoder.backbone.pos_embed_window',
                     'shared_image_embedding.positional_embedding', 'prompt_encoder.shared_embedding.positional_embedding',
                     'no_memory_embedding'):
                continue
            if k.startswith(('vision_encoder.', 'mask_decoder.')) or k in (
                'prompt_encoder.point_embed.weight',
                'prompt_encoder.not_a_point_embed.weight',
                'prompt_encoder.no_mask_embed.weight',
            ):
                out[k] = f.get_tensor(k).to(torch.bfloat16).contiguous()

    tmp = out_path.with_suffix('.tmp')
    save_file(out, str(tmp), metadata={'format': 'sam2_bplus_bf16'})
    tmp.replace(out_path)
    print(f'Packed SAM 2.1 Base+ ({len(out)} tensors, {out_path.stat().st_size / 1e6:.1f} MB) -> {out_path.name}', flush=True)


def pack_all(models_dir: Path, packed_dir: Path):
    packed_dir.mkdir(parents=True, exist_ok=True)
    if not all((packed_dir / name).is_file() for name in (
        'flito_dino_bf16.safetensors', 'flito_dit_bf16.safetensors', 'flito_decoder_bf16.safetensors'
    )):
        print('Loading flito_1step.ckpt for weight packing...', flush=True)
        ckpt = torch.load(str(models_dir / 'flito_1step.ckpt'), map_location='cpu', weights_only=False)
        sd = ckpt['state_dict']
        hp = ckpt['hyper_parameters']
        pack_dino(models_dir / 'dinov2_vitl14_reg4_pretrain.pth', sd, packed_dir / 'flito_dino_bf16.safetensors')
        pack_dit(sd, hp, packed_dir / 'flito_dit_bf16.safetensors')
        pack_decoder(sd, models_dir / 'ckpts/ss_dec_conv3d_16l8_fp16.safetensors', packed_dir / 'flito_decoder_bf16.safetensors')
        del ckpt, sd
    if not (packed_dir / 'rmbg14_fused_fp16.safetensors').is_file():
        pack_rmbg(models_dir / 'rmbg-1.4/model.safetensors', packed_dir / 'rmbg14_fused_fp16.safetensors')
    if not (packed_dir / 'sam2_bplus_bf16.safetensors').is_file():
        pack_sam2(models_dir / 'sam2.1-hiera-base-plus/model.safetensors', packed_dir / 'sam2_bplus_bf16.safetensors')
    if not (packed_dir / 'flito_teacher_fm_bf16.safetensors').is_file():
        pack_teacher_fm(models_dir / 'flito_teacher_fm.ckpt', packed_dir / 'flito_teacher_fm_bf16.safetensors')
    print('All FLiTo packed weights ready.', flush=True)
