// Dedicated AMD Radeon RX 9070 XT (RDNA 4 / gfx1201, wave32) HIP kernels for Apple FLiTo.
// Uses wave32 warp-shuffle reductions (__shfl_xor 16..1) and LDS to eliminate intermediate
// global memory passes across DiT, DINOv2, VoxelDecoder, and GaussianDecoderXv.
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

using BF = __hip_bfloat16;

__device__ inline float wave32_sum(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ inline float block256_sum(float v, float *smem) {
    v = wave32_sum(v);
    const int tid = threadIdx.x;
    if ((tid & 31) == 0) smem[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        float lane = (tid < 8) ? smem[tid] : 0.f;
        lane += __shfl_xor(lane, 4);
        lane += __shfl_xor(lane, 2);
        lane += __shfl_xor(lane, 1);
        if (tid == 0) smem[0] = lane;
    }
    __syncthreads();
    return smem[0];
}

// 1. Single-pass FP32-accumulated RMSNorm for BF16 rows (one 256-thread block = 8 wave32s per row).
__global__ void rmsnorm_bf16_k(const BF *__restrict__ x, const BF *__restrict__ scale,
                               BF *__restrict__ out, int dim, float eps) {
    __shared__ float smem[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const BF *xr = x + int64_t(row) * dim;
    BF *orow = out + int64_t(row) * dim;

    float acc = 0.f;
    for (int i = tid; i < dim; i += 256) {
        float v = __bfloat162float(xr[i]);
        acc += v * v;
    }
    float inv_rms = rsqrtf(block256_sum(acc, smem) / float(dim) + eps);
    for (int i = tid; i < dim; i += 256) {
        float v = __bfloat162float(xr[i]) * inv_rms * __bfloat162float(scale[i]);
        orow[i] = __float2bfloat16(v);
    }
}

// 2. Fused Q/K RMSNorm + split + [N, 3*D] -> [H, N, Dh] transpose in one kernel launch.
// Eliminates split + 2x RMSNorm + 3x transpose/contiguous passes in every DiT / Perceiver block.
__global__ void qkv_rmsnorm_split_bf16_k(const BF *__restrict__ qkv,
                                         const BF *__restrict__ q_scale,
                                         const BF *__restrict__ k_scale,
                                         BF *__restrict__ q_out,
                                         BF *__restrict__ k_out,
                                         BF *__restrict__ v_out,
                                         int rows, int num_heads, int head_dim, float eps) {
    __shared__ float smem_q[8];
    __shared__ float smem_k[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int D = num_heads * head_dim;
    const BF *base = qkv + int64_t(row) * (3 * D);
    const BF *qr = base;
    const BF *kr = base + D;
    const BF *vr = base + 2 * D;

    float sq = 0.f, sk = 0.f;
    for (int i = tid; i < D; i += 256) {
        float qv = __bfloat162float(qr[i]);
        float kv = __bfloat162float(kr[i]);
        sq += qv * qv;
        sk += kv * kv;
    }
    float inv_q = rsqrtf(block256_sum(sq, smem_q) / float(D) + eps);
    float inv_k = rsqrtf(block256_sum(sk, smem_k) / float(D) + eps);

    for (int i = tid; i < D; i += 256) {
        int h = i / head_dim;
        int d = i - h * head_dim;
        int64_t dst = (int64_t(h) * rows + row) * head_dim + d;
        float qv = __bfloat162float(qr[i]) * inv_q * __bfloat162float(q_scale[i]);
        float kv = __bfloat162float(kr[i]) * inv_k * __bfloat162float(k_scale[i]);
        q_out[dst] = __float2bfloat16(qv);
        k_out[dst] = __float2bfloat16(kv);
        v_out[dst] = vr[i];
    }
}

// 2b. Batched fused Q/K RMSNorm + split + [B, N, 3*D] -> [B, H, N, Dh] transpose (for CFG B=2 Teacher FM).
__global__ void batched_qkv_rmsnorm_split_bf16_k(const BF *__restrict__ qkv,
                                                 const BF *__restrict__ q_scale,
                                                 const BF *__restrict__ k_scale,
                                                 BF *__restrict__ q_out,
                                                 BF *__restrict__ k_out,
                                                 BF *__restrict__ v_out,
                                                 int seq, int num_heads, int head_dim, float eps) {
    __shared__ float smem_q[8];
    __shared__ float smem_k[8];
    const int row = blockIdx.x;
    const int b = row / seq;
    const int s = row - b * seq;
    const int tid = threadIdx.x;
    const int D = num_heads * head_dim;
    const BF *base = qkv + int64_t(row) * (3 * D);
    const BF *qr = base;
    const BF *kr = base + D;
    const BF *vr = base + 2 * D;

    float sq = 0.f, sk = 0.f;
    for (int i = tid; i < D; i += 256) {
        float qv = __bfloat162float(qr[i]);
        float kv = __bfloat162float(kr[i]);
        sq += qv * qv;
        sk += kv * kv;
    }
    float inv_q = rsqrtf(block256_sum(sq, smem_q) / float(D) + eps);
    float inv_k = rsqrtf(block256_sum(sk, smem_k) / float(D) + eps);

    for (int i = tid; i < D; i += 256) {
        int h = i / head_dim;
        int d = i - h * head_dim;
        int64_t dst = (((int64_t(b) * num_heads + h) * seq + s) * head_dim) + d;
        float qv = __bfloat162float(qr[i]) * inv_q * __bfloat162float(q_scale[i]);
        float kv = __bfloat162float(kr[i]) * inv_k * __bfloat162float(k_scale[i]);
        q_out[dst] = __float2bfloat16(qv);
        k_out[dst] = __float2bfloat16(kv);
        v_out[dst] = vr[i];
    }
}

// 2c. Single-read wave32 no-affine LayerNorm + PixArt AdaLN modulate:
//   nval = (x - mean) * rsqrt(var + eps)
//   out = nval * (1 + scale) + shift
//   if (x_norm_out != nullptr) x_norm_out = nval  (supports in-place x_norm_out == x).
__global__ void adaln_modulate_bf16_k(const BF *__restrict__ x,
                                      const BF *__restrict__ shift,
                                      const BF *__restrict__ scale,
                                      BF *__restrict__ out,
                                      BF *__restrict__ x_norm_out,
                                      int dim, float eps) {
    __shared__ float smem[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const BF *xr = x + int64_t(row) * dim;
    BF *orow = out + int64_t(row) * dim;
    BF *nrow = x_norm_out ? (x_norm_out + int64_t(row) * dim) : nullptr;

    float vals[8];
    int count = 0;
    float sum = 0.f;
    for (int i = tid; i < dim; i += 256) {
        float v = __bfloat162float(xr[i]);
        if (count < 8) vals[count] = v;
        ++count;
        sum += v;
    }
    float mean = block256_sum(sum, smem) / float(dim);

    float var_sum = 0.f;
    if (count <= 8) {
        for (int k = 0; k < count; ++k) {
            float d = vals[k] - mean;
            var_sum += d * d;
        }
    } else {
        for (int i = tid; i < dim; i += 256) {
            float d = __bfloat162float(xr[i]) - mean;
            var_sum += d * d;
        }
    }
    float inv_std = rsqrtf(block256_sum(var_sum, smem) / float(dim) + eps);

    if (count <= 8) {
        int k = 0;
        for (int i = tid; i < dim; i += 256, ++k) {
            float nv = (vals[k] - mean) * inv_std;
            if (nrow) nrow[i] = __float2bfloat16(nv);
            float mv = nv * (1.f + __bfloat162float(scale[i])) + __bfloat162float(shift[i]);
            orow[i] = __float2bfloat16(mv);
        }
    } else {
        for (int i = tid; i < dim; i += 256) {
            float nv = (__bfloat162float(xr[i]) - mean) * inv_std;
            if (nrow) nrow[i] = __float2bfloat16(nv);
            float mv = nv * (1.f + __bfloat162float(scale[i])) + __bfloat162float(shift[i]);
            orow[i] = __float2bfloat16(mv);
        }
    }
}

// 3. Fused SwiGLU on concatenated [N, 2*H] BF16 GEMM output: out[n, h] = silu(in[n, h]) * in[n, H + h].
__global__ void swiglu_bf16_k(const BF *__restrict__ in, BF *__restrict__ out, int rows, int hidden) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(rows) * hidden;
    if (idx >= total) return;
    int row = int(idx / hidden);
    int col = int(idx - int64_t(row) * hidden);
    const BF *src = in + int64_t(row) * (2 * hidden);
    float a = __bfloat162float(src[col]);
    float b = __bfloat162float(src[hidden + col]);
    float s = a / (1.f + expf(-a));
    out[idx] = __float2bfloat16(s * b);
}

// 4. Fused gated residual add: x[n, d] += scale[d] * y[n, d] (DiT attn_scale/mlp_scale & DINO LayerScale).
__global__ void scaled_res_add_bf16_k(BF *__restrict__ x, const BF *__restrict__ y,
                                      const BF *__restrict__ scale, int rows, int dim) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(rows) * dim;
    if (idx >= total) return;
    int col = int(idx % dim);
    float xv = __bfloat162float(x[idx]);
    float yv = __bfloat162float(y[idx]);
    float sv = __bfloat162float(scale[col]);
    x[idx] = __float2bfloat16(xv + sv * yv);
}

// 5a. Bucketed voxel-windowed attention pack: gathers Q, K, V from [H, N, Dh] into [C, H, max_len, Dh].
__global__ void voxel_pack_qkv_bf16_k(const BF *__restrict__ q_in,
                                      const BF *__restrict__ k_in,
                                      const BF *__restrict__ v_in,
                                      const int32_t *__restrict__ src_idx,
                                      const int32_t *__restrict__ dst_cell,
                                      const int32_t *__restrict__ dst_pos,
                                      BF *__restrict__ q_out,
                                      BF *__restrict__ k_out,
                                      BF *__restrict__ v_out,
                                      int count, int total_tokens, int num_heads, int max_len, int head_dim) {
    int tid = threadIdx.x;
    int item = blockIdx.x;
    if (item >= count) return;
    int tok = src_idx[item];
    int cell = dst_cell[item];
    int pos = dst_pos[item];
    int D = num_heads * head_dim;
    for (int i = tid; i < D; i += 256) {
        int h = i / head_dim;
        int d = i - h * head_dim;
        int64_t src_off = (int64_t(h) * total_tokens + tok) * head_dim + d;
        int64_t dst_off = ((int64_t(cell) * num_heads + h) * max_len + pos) * head_dim + d;
        q_out[dst_off] = q_in[src_off];
        k_out[dst_off] = k_in[src_off];
        v_out[dst_off] = v_in[src_off];
    }
}

// 5b. Bucketed voxel-windowed attention unpad: scatters [C, H, max_len, Dh] -> [N, H*Dh].
__global__ void voxel_unpad_bf16_k(const BF *__restrict__ attn_in,
                                   const int32_t *__restrict__ src_idx,
                                   const int32_t *__restrict__ dst_cell,
                                   const int32_t *__restrict__ dst_pos,
                                   BF *__restrict__ out,
                                   int count, int num_heads, int max_len, int head_dim) {
    int tid = threadIdx.x;
    int item = blockIdx.x;
    if (item >= count) return;
    int tok = src_idx[item];
    int cell = dst_cell[item];
    int pos = dst_pos[item];
    int D = num_heads * head_dim;
    BF *orow = out + int64_t(tok) * D;
    for (int i = tid; i < D; i += 256) {
        int h = i / head_dim;
        int d = i - h * head_dim;
        int64_t src_off = ((int64_t(cell) * num_heads + h) * max_len + pos) * head_dim + d;
        orow[i] = attn_in[src_off];
    }
}

// 6. Fused GaussianDecoderXv activation + PLY float32[N, 62] packing + preview attribute extraction.
// Matches lito.models.point_decoder.GaussianDecoderXv.decode_gs and plibs.gs_utils.Gaussians.save_ply.
__global__ void decode_gs_ply_k(const BF *__restrict__ shape_raw,
                                const BF *__restrict__ color_raw,
                                const float *__restrict__ voxel_xyz,
                                float *__restrict__ ply_out,
                                float *__restrict__ prev_xyz,
                                float *__restrict__ prev_rgb,
                                float *__restrict__ prev_alpha,
                                float *__restrict__ prev_rad,
                                int num_voxels, int expansion,
                                float region_scaling, float scaling_scalar,
                                float min_scaling, float opacity_bias) {
    int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(num_voxels) * expansion;
    if (g >= total) return;

    int v = int(g / expansion);
    const BF *s = shape_raw + g * 10;   // xyz(3), quat(4), scale_logit(3)
    const BF *c = color_raw + g * 49;   // opacity_logit(1), rgb_sh(16*3)
    const float *vc = voxel_xyz + int64_t(v) * 3;
    float *p = ply_out + g * 62;

    // Position: (sigmoid(raw_xyz)*2 - 1) * region_scaling + voxel_coord
    float px = (2.f / (1.f + expf(-__bfloat162float(s[0]))) - 1.f) * region_scaling + vc[0];
    float py = (2.f / (1.f + expf(-__bfloat162float(s[1]))) - 1.f) * region_scaling + vc[1];
    float pz = (2.f / (1.f + expf(-__bfloat162float(s[2]))) - 1.f) * region_scaling + vc[2];
    p[0] = px; p[1] = py; p[2] = pz;
    p[3] = 0.f; p[4] = 0.f; p[5] = 0.f;  // nx, ny, nz

    // DC SH (3) + rest SH (45 channel-major: R[1..15], G[1..15], B[1..15])
    float dc0 = __bfloat162float(c[1]);
    float dc1 = __bfloat162float(c[2]);
    float dc2 = __bfloat162float(c[3]);
    p[6] = dc0; p[7] = dc1; p[8] = dc2;
    for (int k = 0; k < 15; ++k) {
        p[9 + k]      = __bfloat162float(c[1 + (k + 1) * 3 + 0]);
        p[9 + 15 + k] = __bfloat162float(c[1 + (k + 1) * 3 + 1]);
        p[9 + 30 + k] = __bfloat162float(c[1 + (k + 1) * 3 + 2]);
    }

    // Opacity: raw + opacity_bias; sigmoid -> logit equals clamped raw + opacity_bias
    float op_logit = __bfloat162float(c[0]) + opacity_bias;
    float op = 1.f / (1.f + expf(-op_logit));
    float op_clamped = fminf(fmaxf(op_logit, -15.f), 15.f);
    p[54] = op_clamped;

    // Scaling: sqrt((sigmoid(raw)*scaling_scalar)^2 + min_scaling^2), saved as log(scale)
    float sx = (1.f / (1.f + expf(-__bfloat162float(s[7])))) * scaling_scalar;
    float sy = (1.f / (1.f + expf(-__bfloat162float(s[8])))) * scaling_scalar;
    float sz = (1.f / (1.f + expf(-__bfloat162float(s[9])))) * scaling_scalar;
    sx = sqrtf(sx * sx + min_scaling * min_scaling);
    sy = sqrtf(sy * sy + min_scaling * min_scaling);
    sz = sqrtf(sz * sz + min_scaling * min_scaling);
    p[55] = logf(sx);
    p[56] = logf(sy);
    p[57] = logf(sz);

    // Quaternion: normalized (w, x, y, z)
    float q0 = __bfloat162float(s[3]);
    float q1 = __bfloat162float(s[4]);
    float q2 = __bfloat162float(s[5]);
    float q3 = __bfloat162float(s[6]);
    float inv_q = rsqrtf(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3 + 1e-12f);
    p[58] = q0 * inv_q;
    p[59] = q1 * inv_q;
    p[60] = q2 * inv_q;
    p[61] = q3 * inv_q;

    // Preview attributes (in Y-up Three.js space: rotateX(-pi/2) -> (x, z, -y))
    prev_xyz[g * 3 + 0] = px;
    prev_xyz[g * 3 + 1] = pz;
    prev_xyz[g * 3 + 2] = -py;
    constexpr float SH_C0 = 0.28209479177387814f;
    prev_rgb[g * 3 + 0] = fminf(fmaxf(0.5f + SH_C0 * dc0, 0.f), 1.f);
    prev_rgb[g * 3 + 1] = fminf(fmaxf(0.5f + SH_C0 * dc1, 0.f), 1.f);
    prev_rgb[g * 3 + 2] = fminf(fmaxf(0.5f + SH_C0 * dc2, 0.f), 1.f);
    prev_alpha[g] = op;
    prev_rad[g] = (sx + sy + sz) * (1.f / 3.f);
}

// 7a. Project splats for crisp GPU studio thumbnail preview (camera looking at origin, Y-up).
__global__ void project_splats_k(const float *__restrict__ xyz,
                                 const float *__restrict__ rad,
                                 float *__restrict__ depth_out,
                                 float *__restrict__ proj_xy_r,
                                 int n, int width, int height,
                                 float cam_x, float cam_y, float cam_z, float focal) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Camera basis looking from cam -> (0,0,0) with world up = (0,1,0)
    float inv_dist = rsqrtf(cam_x * cam_x + cam_y * cam_y + cam_z * cam_z);
    float fx = -cam_x * inv_dist, fy = -cam_y * inv_dist, fz = -cam_z * inv_dist;
    // right = normalize(cross(forward, up(0,1,0))) = normalize((-fz, 0, fx))
    float rlen = rsqrtf(fz * fz + fx * fx + 1e-12f);
    float rx = -fz * rlen, ry = 0.f, rz = fx * rlen;
    // up = cross(right, forward)
    float ux = ry * fz - rz * fy;
    float uy = rz * fx - rx * fz;
    float uz = rx * fy - ry * fx;

    float dx = xyz[i * 3 + 0] - cam_x;
    float dy = xyz[i * 3 + 1] - cam_y;
    float dz = xyz[i * 3 + 2] - cam_z;

    float cx = dx * rx + dy * ry + dz * rz;
    float cy = dx * ux + dy * uy + dz * uz;
    float cz = dx * fx + dy * fy + dz * fz;

    if (cz <= 0.1f) {
        depth_out[i] = 1e9f;
        proj_xy_r[i * 3 + 0] = -1e6f;
        proj_xy_r[i * 3 + 1] = -1e6f;
        proj_xy_r[i * 3 + 2] = 0.f;
        return;
    }
    float u = width * 0.5f + (cx / cz) * focal;
    float v = height * 0.5f - (cy / cz) * focal;
    float pr = fminf(fmaxf((rad[i] / cz) * focal * 1.45f, 0.8f), 14.f);
    depth_out[i] = cz;
    proj_xy_r[i * 3 + 0] = u;
    proj_xy_r[i * 3 + 1] = v;
    proj_xy_r[i * 3 + 2] = pr;
}

// 7b. Front-to-back tiled pixel rasterizer for studio 3D thumbnail preview (600x600 RGBA).
// Uses coarse screen-space culling + early transmittance termination.
__global__ void rasterize_preview_k(const int32_t *__restrict__ sorted_idx,
                                    const float *__restrict__ proj_xy_r,
                                    const float *__restrict__ rgb,
                                    const float *__restrict__ alpha,
                                    uint8_t *__restrict__ out_rgba,
                                    int n, int width, int height) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) return;
    const float fx = px + 0.5f;
    const float fy = py + 0.5f;

    float acc_r = 0.f, acc_g = 0.f, acc_b = 0.f;
    float T = 1.f;
    for (int k = 0; k < n; ++k) {
        int idx = sorted_idx[k];
        float a0 = alpha[idx];
        if (a0 < 0.02f) continue;
        float pr = proj_xy_r[idx * 3 + 2];
        if (pr <= 0.f) continue;
        float dx = fx - proj_xy_r[idx * 3 + 0];
        float dy = fy - proj_xy_r[idx * 3 + 1];
        float cut = 2.6f * pr;
        if (fabsf(dx) > cut || fabsf(dy) > cut) continue;
        float d2 = (dx * dx + dy * dy) / (pr * pr);
        if (d2 > 6.76f) continue;
        float a = fminf(0.99f, a0 * expf(-0.5f * d2));
        if (a < 1.f / 255.f) continue;
        float w = T * a;
        acc_r += w * rgb[idx * 3 + 0];
        acc_g += w * rgb[idx * 3 + 1];
        acc_b += w * rgb[idx * 3 + 2];
        T *= (1.f - a);
        if (T < 0.004f) break;
    }

    // Subtle dark studio gradient backdrop behind transparent regions
    float bg_t = float(py) / float(height);
    float bg = 0.085f + 0.045f * (1.f - bg_t);
    float r = fminf(fmaxf(acc_r + T * bg, 0.f), 1.f);
    float g = fminf(fmaxf(acc_g + T * (bg + 0.005f), 0.f), 1.f);
    float b = fminf(fmaxf(acc_b + T * (bg + 0.015f), 0.f), 1.f);
    int64_t o = (int64_t(py) * width + px) * 4;
    out_rgba[o + 0] = uint8_t(r * 255.f + 0.5f);
    out_rgba[o + 1] = uint8_t(g * 255.f + 0.5f);
    out_rgba[o + 2] = uint8_t(b * 255.f + 0.5f);
    out_rgba[o + 3] = 255;
}

extern "C" {

int flito_rmsnorm_bf16(const void *x, const void *scale, void *out, int rows, int dim, float eps) {
    if (rows <= 0) return 0;
    rmsnorm_bf16_k<<<rows, 256>>>((const BF *)x, (const BF *)scale, (BF *)out, dim, eps);
    return hipGetLastError();
}

int flito_qkv_rmsnorm_split_bf16(const void *qkv, const void *q_scale, const void *k_scale,
                                 void *q_out, void *k_out, void *v_out,
                                 int rows, int num_heads, int head_dim, float eps) {
    if (rows <= 0) return 0;
    qkv_rmsnorm_split_bf16_k<<<rows, 256>>>(
        (const BF *)qkv, (const BF *)q_scale, (const BF *)k_scale,
        (BF *)q_out, (BF *)k_out, (BF *)v_out, rows, num_heads, head_dim, eps);
    return hipGetLastError();
}

int flito_batched_qkv_rmsnorm_split_bf16(const void *qkv, const void *q_scale, const void *k_scale,
                                         void *q_out, void *k_out, void *v_out,
                                         int batch, int seq, int num_heads, int head_dim, float eps) {
    int rows = batch * seq;
    if (rows <= 0) return 0;
    batched_qkv_rmsnorm_split_bf16_k<<<rows, 256>>>(
        (const BF *)qkv, (const BF *)q_scale, (const BF *)k_scale,
        (BF *)q_out, (BF *)k_out, (BF *)v_out, seq, num_heads, head_dim, eps);
    return hipGetLastError();
}

int flito_adaln_modulate_bf16(const void *x, const void *shift, const void *scale,
                              void *out, void *x_norm_out, int rows, int dim, float eps) {
    if (rows <= 0) return 0;
    adaln_modulate_bf16_k<<<rows, 256>>>(
        (const BF *)x, (const BF *)shift, (const BF *)scale,
        (BF *)out, (BF *)x_norm_out, dim, eps);
    return hipGetLastError();
}

int flito_swiglu_bf16(const void *in, void *out, int rows, int hidden) {
    int64_t total = int64_t(rows) * hidden;
    if (total <= 0) return 0;
    int blocks = int((total + 255) / 256);
    swiglu_bf16_k<<<blocks, 256>>>((const BF *)in, (BF *)out, rows, hidden);
    return hipGetLastError();
}

int flito_scaled_res_add_bf16(void *x, const void *y, const void *scale, int rows, int dim) {
    int64_t total = int64_t(rows) * dim;
    if (total <= 0) return 0;
    int blocks = int((total + 255) / 256);
    scaled_res_add_bf16_k<<<blocks, 256>>>((BF *)x, (const BF *)y, (const BF *)scale, rows, dim);
    return hipGetLastError();
}

int flito_voxel_pack_qkv_bf16(const void *q_in, const void *k_in, const void *v_in,
                              const int32_t *src_idx, const int32_t *dst_cell, const int32_t *dst_pos,
                              void *q_out, void *k_out, void *v_out,
                              int count, int total_tokens, int num_heads, int max_len, int head_dim) {
    if (count <= 0) return 0;
    voxel_pack_qkv_bf16_k<<<count, 256>>>(
        (const BF *)q_in, (const BF *)k_in, (const BF *)v_in,
        src_idx, dst_cell, dst_pos,
        (BF *)q_out, (BF *)k_out, (BF *)v_out,
        count, total_tokens, num_heads, max_len, head_dim);
    return hipGetLastError();
}

int flito_voxel_unpad_bf16(const void *attn_in, const int32_t *src_idx, const int32_t *dst_cell,
                           const int32_t *dst_pos, void *out,
                           int count, int num_heads, int max_len, int head_dim) {
    if (count <= 0) return 0;
    voxel_unpad_bf16_k<<<count, 256>>>(
        (const BF *)attn_in, src_idx, dst_cell, dst_pos, (BF *)out,
        count, num_heads, max_len, head_dim);
    return hipGetLastError();
}

int flito_decode_gs_ply(const void *shape_raw_bf16, const void *color_raw_bf16, const float *voxel_xyz,
                        float *ply_out, float *preview_xyz, float *preview_rgb, float *preview_alpha,
                        float *preview_rad, int num_voxels, int expansion,
                        float region_scaling, float scaling_scalar, float min_scaling, float opacity_bias) {
    int64_t total = int64_t(num_voxels) * expansion;
    if (total <= 0) return 0;
    int blocks = int((total + 255) / 256);
    decode_gs_ply_k<<<blocks, 256>>>(
        (const BF *)shape_raw_bf16, (const BF *)color_raw_bf16, voxel_xyz,
        ply_out, preview_xyz, preview_rgb, preview_alpha, preview_rad,
        num_voxels, expansion, region_scaling, scaling_scalar, min_scaling, opacity_bias);
    return hipGetLastError();
}

int flito_project_splats(const float *xyz, const float *rad, float *depth_out, float *proj_xy_r,
                         int num_gaussians, int width, int height,
                         float cam_x, float cam_y, float cam_z, float fov_deg) {
    if (num_gaussians <= 0) return 0;
    float focal = 0.5f * float(height) / tanf(fov_deg * 0.5f * 3.1415926535f / 180.f);
    int blocks = (num_gaussians + 255) / 256;
    project_splats_k<<<blocks, 256>>>(xyz, rad, depth_out, proj_xy_r, num_gaussians, width, height,
                                      cam_x, cam_y, cam_z, focal);
    return hipGetLastError();
}

int flito_rasterize_preview(const int32_t *sorted_idx, const float *proj_xy_r, const float *rgb,
                            const float *alpha, uint8_t *out_rgba,
                            int num_gaussians, int width, int height) {
    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);
    rasterize_preview_k<<<grid, block>>>(sorted_idx, proj_xy_r, rgb, alpha, out_rgba,
                                         num_gaussians, width, height);
    return hipGetLastError();
}

}  // extern "C"
