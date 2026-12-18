#pragma once

#include "weights.h"
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

namespace flito {

struct GaussianOutput {
    Tensor ply_vertices_cpu;   // (N, 62) float32 on pinned/CPU host memory
    Tensor preview_rgba_cpu;   // (600, 600, 4) uint8 on CPU
    int64_t num_voxels = 0;
    int64_t num_gaussians = 0;
};

// Bucketed voxel-windowed self-attention plan (computed once per shift, reused across all 6 decoder blocks).
struct VoxelBucket {
    int max_len = 0;
    int num_cells = 0;
    int count = 0;
    Tensor src_idx;    // (count,) int32 on GPU
    Tensor dst_cell;   // (count,) int32 on GPU
    Tensor dst_pos;    // (count,) int32 on GPU
    Tensor attn_mask;  // (num_cells, 1, 1, max_len) bool on GPU
};

struct VoxelPlan {
    int total_tokens = 0;
    std::vector<VoxelBucket> buckets;

    static VoxelPlan build(const float *xyz_cpu, int n, float cell_width, float shift) {
        VoxelPlan plan;
        plan.total_tokens = n;
        if (n <= 0) return plan;

        // Group token indices by voxel cell floor((coord + shift) / cell_width)
        std::unordered_map<int64_t, std::vector<int32_t>> cells;
        cells.reserve(size_t(n / 8 + 16));
        const float inv_cw = 1.f / cell_width;
        for (int i = 0; i < n; ++i) {
            int64_t ix = int64_t(std::floor((xyz_cpu[i * 3 + 0] + shift) * inv_cw)) + 1024;
            int64_t iy = int64_t(std::floor((xyz_cpu[i * 3 + 1] + shift) * inv_cw)) + 1024;
            int64_t iz = int64_t(std::floor((xyz_cpu[i * 3 + 2] + shift) * inv_cw)) + 1024;
            int64_t key = (iz << 40) | (iy << 20) | ix;
            cells[key].push_back(int32_t(i));
        }

        // Bin cells by length into tight buckets to slash wasted SDPA padding on gfx1201
        static constexpr int LIMITS[] = {16, 32, 64, 128, 256, 512, 1024, 4096};
        constexpr int NB = int(sizeof(LIMITS) / sizeof(LIMITS[0]));
        std::vector<std::vector<std::vector<int32_t>>> binned(NB + 1);
        int overflow_max = 0;
        for (auto &[key, toks] : cells) {
            int sz = int(toks.size());
            int b = NB;
            for (int k = 0; k < NB; ++k) {
                if (sz <= LIMITS[k]) {
                    b = k;
                    break;
                }
            }
            if (b == NB) overflow_max = std::max(overflow_max, sz);
            binned[b].push_back(std::move(toks));
        }

        for (int b = 0; b <= NB; ++b) {
            if (binned[b].empty()) continue;
            int num_cells = int(binned[b].size());
            int actual_max = 0;
            int total_cnt = 0;
            for (const auto &c : binned[b]) {
                actual_max = std::max(actual_max, int(c.size()));
                total_cnt += int(c.size());
            }
            // Align max_len up to multiple of 8 (or actual_max if <= 8) for efficient SDPA
            int max_len = actual_max <= 8 ? actual_max : ((actual_max + 7) / 8) * 8;
            if (b < NB) max_len = std::min(max_len, LIMITS[b]);

            std::vector<int32_t> h_src, h_cell, h_pos;
            h_src.reserve(total_cnt);
            h_cell.reserve(total_cnt);
            h_pos.reserve(total_cnt);
            std::vector<uint8_t> h_mask(size_t(num_cells) * max_len, 0);

            for (int ci = 0; ci < num_cells; ++ci) {
                const auto &toks = binned[b][ci];
                for (int pi = 0; pi < int(toks.size()); ++pi) {
                    h_src.push_back(toks[pi]);
                    h_cell.push_back(ci);
                    h_pos.push_back(pi);
                    h_mask[size_t(ci) * max_len + pi] = 1;
                }
            }

            VoxelBucket vb;
            vb.max_len = max_len;
            vb.num_cells = num_cells;
            vb.count = total_cnt;
            vb.src_idx = at::from_blob(h_src.data(), {total_cnt}, at::kInt).to(gpu(at::kInt));
            vb.dst_cell = at::from_blob(h_cell.data(), {total_cnt}, at::kInt).to(gpu(at::kInt));
            vb.dst_pos = at::from_blob(h_pos.data(), {total_cnt}, at::kInt).to(gpu(at::kInt));
            vb.attn_mask = at::from_blob(h_mask.data(), {num_cells, 1, 1, max_len}, at::kByte)
                               .to(gpu(at::kBool));
            plan.buckets.push_back(std::move(vb));
        }
        return plan;
    }
};

// Complete LiTo Tokenizer Decoder: SSLatentDecoder + TRELLIS SparseStructureDecoder + GaussianDecoderXv.
class FlitoDecoder : public Weights {
    int voxel_blocks_ = 4;
    int gs_blocks_ = 6;
    int gs_expansion_ = 64;
    float region_scaling_ = 0.05f;
    float scaling_scalar_ = 0.01f;
    float min_scaling_ = 0.001f;
    float opacity_bias_ = 0.1f;
    float self_cell_width_ = 0.25f;

    Tensor cross_attn_bf16(const Tensor &q_in, const Tensor &kv_in, const string &p,
                           int num_heads, int head_dim) const {
        const int nq = int(q_in.size(0));
        const int nkv = int(kv_in.size(0));
        const int d_qkv = num_heads * head_dim;

        auto qn = layer_norm(q_in, p + ".layernorm_q", 1e-5);
        auto kvn = layer_norm(kv_in, p + ".layernorm_kv", 1e-5);
        auto q = rms_norm(linear(qn, p + ".linear_q"), p + ".rmsnorm_q", 1e-8)
                     .view({1, nq, num_heads, head_dim})
                     .transpose(1, 2);  // (1, H, nq, Dh)
        auto kv_proj = linear(kvn, p + ".linear_kv");
        auto kv_pair = kv_proj.chunk(2, -1);
        auto k = rms_norm(kv_pair[0], p + ".rmsnorm_k", 1e-8)
                     .view({1, nkv, num_heads, head_dim})
                     .transpose(1, 2);
        auto v = kv_pair[1].view({1, nkv, num_heads, head_dim}).transpose(1, 2);

        auto out = at::scaled_dot_product_attention(q, k, v)
                       .squeeze(0)
                       .transpose(0, 1)
                       .reshape({nq, d_qkv});
        return linear(out, p + ".linear_out");
    }

    Tensor global_self_attn_bf16(const Tensor &x, const string &p, int num_heads, int head_dim) const {
        const int n = int(x.size(0));
        const int d_qkv = num_heads * head_dim;
        auto qkv = linear(x, p + ".linear_qkv").contiguous();
        auto q = at::empty({1, num_heads, n, head_dim}, gpu());
        auto k = at::empty({1, num_heads, n, head_dim}, gpu());
        auto v = at::empty({1, num_heads, n, head_dim}, gpu());
        if (flito_qkv_rmsnorm_split_bf16(
                qkv.data_ptr(),
                (*this)[p + ".rmsnorm_q.scale"].data_ptr(),
                (*this)[p + ".rmsnorm_k.scale"].data_ptr(),
                q.data_ptr(), k.data_ptr(), v.data_ptr(),
                n, num_heads, head_dim, 1e-8f))
            throw std::runtime_error("gfx1201 global_self_attn QKV split failed");
        auto out = at::scaled_dot_product_attention(q, k, v)
                       .squeeze(0)
                       .transpose(0, 1)
                       .reshape({n, d_qkv});
        return linear(out, p + ".linear_out");
    }

    Tensor voxel_self_attn_bf16(const Tensor &x, const string &p, const VoxelPlan &plan,
                                int num_heads, int head_dim) const {
        const int n = int(x.size(0));
        const int d_qkv = num_heads * head_dim;
        auto qkv = linear(x, p + ".linear_qkv").contiguous();
        auto q = at::empty({num_heads, n, head_dim}, gpu());
        auto k = at::empty({num_heads, n, head_dim}, gpu());
        auto v = at::empty({num_heads, n, head_dim}, gpu());
        if (flito_qkv_rmsnorm_split_bf16(
                qkv.data_ptr(),
                (*this)[p + ".rmsnorm_q.scale"].data_ptr(),
                (*this)[p + ".rmsnorm_k.scale"].data_ptr(),
                q.data_ptr(), k.data_ptr(), v.data_ptr(),
                n, num_heads, head_dim, 1e-8f))
            throw std::runtime_error("gfx1201 voxel_self_attn QKV split failed");

        auto out = at::empty({n, d_qkv}, gpu());
        for (const auto &vb : plan.buckets) {
            auto pq = at::zeros({vb.num_cells, num_heads, vb.max_len, head_dim}, gpu());
            auto pk = at::zeros({vb.num_cells, num_heads, vb.max_len, head_dim}, gpu());
            auto pv = at::zeros({vb.num_cells, num_heads, vb.max_len, head_dim}, gpu());
            if (flito_voxel_pack_qkv_bf16(
                    q.data_ptr(), k.data_ptr(), v.data_ptr(),
                    vb.src_idx.data_ptr<int32_t>(), vb.dst_cell.data_ptr<int32_t>(),
                    vb.dst_pos.data_ptr<int32_t>(),
                    pq.data_ptr(), pk.data_ptr(), pv.data_ptr(),
                    vb.count, n, num_heads, vb.max_len, head_dim))
                throw std::runtime_error("gfx1201 voxel pack failed");

            auto attn = at::scaled_dot_product_attention(pq, pk, pv, vb.attn_mask).contiguous();
            if (flito_voxel_unpad_bf16(
                    attn.data_ptr(),
                    vb.src_idx.data_ptr<int32_t>(), vb.dst_cell.data_ptr<int32_t>(),
                    vb.dst_pos.data_ptr<int32_t>(),
                    out.data_ptr(),
                    vb.count, num_heads, vb.max_len, head_dim))
                throw std::runtime_error("gfx1201 voxel unpad failed");
        }
        return linear(out, p + ".linear_out");
    }

    Tensor timm_mlp(const Tensor &x, const string &p) const {
        return linear(at::gelu(linear(x, p + ".fc1"), "tanh"), p + ".fc2");
    }

    Tensor swiglu_mlp(const Tensor &x, const string &p) const {
        return linear(swiglu_bf16(linear(x, p + ".w12")), p + ".w3");
    }

    Tensor output_swiglu_mlp(const Tensor &x, const string &p) const {
        auto h = layer_norm(x, p + ".0", 1e-6);
        h = swiglu_mlp(h, p + ".1");
        h = layer_norm(h, p + ".2.norm_final", 1e-6);
        return linear(h, p + ".2.linear");
    }

    // ChannelLayerNorm32 for 5D tensor (B, C, D, H, W)
    Tensor channel_ln32_5d(const Tensor &x, const string &p) const {
        auto orig_dtype = x.scalar_type();
        auto perm = x.permute({0, 2, 3, 4, 1}).contiguous().to(at::kFloat);
        auto normed = at::layer_norm(perm, {perm.size(-1)}, (*this)[p + ".weight"], (*this)[p + ".bias"], 1e-5);
        return normed.to(orig_dtype).permute({0, 4, 1, 2, 3}).contiguous();
    }

    Tensor resblock3d(const Tensor &x, const string &p) const {
        auto h = at::silu(channel_ln32_5d(x, p + ".norm1"));
        h = at::conv3d(h, (*this)[p + ".conv1.weight"], (*this)[p + ".conv1.bias"], {1, 1, 1}, {1, 1, 1});
        h = at::silu(channel_ln32_5d(h, p + ".norm2"));
        h = at::conv3d(h, (*this)[p + ".conv2.weight"], (*this)[p + ".conv2.bias"], {1, 1, 1}, {1, 1, 1});
        return h + x;
    }

    Tensor upsample3d(const Tensor &x, const string &p) const {
        auto h = at::conv3d(x, (*this)[p + ".conv.weight"], (*this)[p + ".conv.bias"], {1, 1, 1}, {1, 1, 1});
        int64_t B = h.size(0), C = h.size(1) / 8, D = h.size(2), H = h.size(3), W = h.size(4);
        return h.view({B, C, 2, 2, 2, D, H, W})
            .permute({0, 1, 5, 2, 6, 3, 7, 4})
            .reshape({B, C, D * 2, H * 2, W * 2})
            .contiguous();
    }

public:
    explicit FlitoDecoder(const string &file, const Check &check) : Weights(file, check) {
        if (!meta("voxel_blocks").empty()) voxel_blocks_ = std::stoi(meta("voxel_blocks"));
        if (!meta("gs_blocks").empty()) gs_blocks_ = std::stoi(meta("gs_blocks"));
        if (!meta("gs_expansion_ratio").empty()) gs_expansion_ = std::stoi(meta("gs_expansion_ratio"));
        if (!meta("region_scaling").empty()) region_scaling_ = std::stof(meta("region_scaling"));
        if (!meta("scaling_scalar").empty()) scaling_scalar_ = std::stof(meta("scaling_scalar"));
        if (!meta("min_scaling").empty()) min_scaling_ = std::stof(meta("min_scaling"));
        if (!meta("opacity_logit_bias").empty()) opacity_bias_ = std::stof(meta("opacity_logit_bias"));
        if (!meta("self_cell_width").empty()) self_cell_width_ = std::stof(meta("self_cell_width"));
    }

    // Step 1: Decode LiTo latent tokens (1, 8192, 32) -> occupied 64^3 voxel centers [M, 3] FP32 on GPU.
    Tensor decode_voxels(const Tensor &latent, const Check &check) const {
        auto kv = linear(latent.squeeze(0), "voxel.input_linear");  // (8192, 512)
        auto q = (*this)["voxel.init_query"].clone();               // (4096, 512)

        for (int i = 0; i < voxel_blocks_; ++i) {
            if (check) check();
            const string p = "voxel.net.encoder.blocks." + std::to_string(i);
            q = q + cross_attn_bf16(q, kv, p + ".ca_layer", /*heads=*/8, /*dh=*/128);
            q = q + timm_mlp(layer_norm(q, p + ".ca_ln", 1e-6), p + ".ca_mlp");
            for (int j = 0; j < 2; ++j) {
                string js = std::to_string(j);
                q = q + global_self_attn_bf16(layer_norm(q, p + ".ln1_layers." + js, 1e-6),
                                              p + ".sa_layers." + js, /*heads=*/8, /*dh=*/128);
                q = q + timm_mlp(layer_norm(q, p + ".ln2_layers." + js, 1e-6), p + ".mlp_layers." + js);
            }
        }
        auto ss_flat = linear(layer_norm(q, "voxel.final_layer.norm_final", 1e-6), "voxel.final_layer.linear");
        auto ss_lat = ss_flat.view({1, 16, 16, 16, 8}).permute({0, 4, 1, 2, 3}).contiguous().to(at::kFloat);

        // TRELLIS SparseStructureDecoder (16^3 -> 32^3 -> 64^3)
        if (check) check();
        auto h = at::conv3d(ss_lat, (*this)["ss.input_layer.weight"], (*this)["ss.input_layer.bias"],
                            {1, 1, 1}, {1, 1, 1})
                     .to(at::kBFloat16);
        h = resblock3d(h, "ss.middle_block.0");
        h = resblock3d(h, "ss.middle_block.1");
        h = resblock3d(h, "ss.blocks.0");
        h = resblock3d(h, "ss.blocks.1");
        h = upsample3d(h, "ss.blocks.2");  // 32^3, 128ch
        if (check) check();
        h = resblock3d(h, "ss.blocks.3");
        h = resblock3d(h, "ss.blocks.4");
        h = upsample3d(h, "ss.blocks.5");  // 64^3, 32ch
        if (check) check();
        h = resblock3d(h, "ss.blocks.6");
        h = resblock3d(h, "ss.blocks.7");
        auto out_h = at::silu(channel_ln32_5d(h.to(at::kFloat), "ss.out_layer.0"));
        auto logits = at::conv3d(out_h, (*this)["ss.out_layer.2.weight"], (*this)["ss.out_layer.2.bias"],
                                 {1, 1, 1}, {1, 1, 1});  // (1, 1, 64, 64, 64)

        // (z, y, x) -> (x, y, z) matching lito_trainer.py line 1499
        auto occ = (logits.select(0, 0).select(0, 0) >= 0.f).permute({2, 1, 0}).contiguous();
        auto ijk = at::nonzero(occ);  // (M, 3) int64
        if (ijk.size(0) == 0) {
            // Safeguard: fallback to top-1024 highest-logit cells if threshold yielded 0
            auto flat = logits.select(0, 0).select(0, 0).permute({2, 1, 0}).reshape({-1});
            auto top = std::get<1>(flat.topk(1024));
            auto ix = top.floor_divide(64 * 64);
            auto rem = top.remainder(64 * 64);
            auto iy = rem.floor_divide(64);
            auto iz = rem.remainder(64);
            ijk = at::stack({ix, iy, iz}, 1);
        }
        return ((ijk.to(at::kFloat) + 0.5f) * (2.f / 64.f) - 1.f).contiguous();  // (M, 3) FP32
    }

    // Step 2: Decode LiTo latent + occupied voxel coords -> 3D Gaussians PLY buffer + studio preview.
    GaussianOutput decode_gaussians(const Tensor &latent, const Tensor &voxel_xyz, const Check &check) const {
        const int M = int(voxel_xyz.size(0));
        auto latent_2d = latent.squeeze(0).contiguous();  // (8192, 32)

        // Build bucketed voxel-windowed self-attention plans for shift=0 and shift=0.5*cell_width
        auto xyz_cpu = voxel_xyz.cpu().contiguous();
        VoxelPlan plan_even = VoxelPlan::build(xyz_cpu.data_ptr<float>(), M, self_cell_width_, 0.f);
        VoxelPlan plan_odd = VoxelPlan::build(xyz_cpu.data_ptr<float>(), M, self_cell_width_,
                                              0.5f * self_cell_width_);

        // Query coordinate Fourier encoding: cat([xyz(3), sin(xyz*freq)(96), cos(xyz*freq)(96)]) = 195
        const auto &freqs = (*this)["gs.xyz_encoding.freq_bands"];  // (32,) FP32
        auto ang = voxel_xyz.unsqueeze(-1) * freqs;                 // (M, 3, 32)
        auto init_feat = at::cat({voxel_xyz, ang.sin().reshape({M, 96}), ang.cos().reshape({M, 96})}, -1)
                             .to(at::kBFloat16);
        auto q = linear(init_feat, "gs.point_linear");  // (M, 512)
        q = output_swiglu_mlp(q, "gs.point_mlp");       // (M, 512)

        for (int i = 0; i < gs_blocks_; ++i) {
            if (check) check();
            const string p = "gs.perceiver.blocks." + std::to_string(i);
            auto kv = linear(latent_2d, p + ".kv_linear");  // (8192, 32)
            q = q + cross_attn_bf16(q, kv, p + ".ca_layer", /*heads=*/8, /*dh=*/64);
            q = q + swiglu_mlp(layer_norm(q, p + ".ca_ln", 1e-6), p + ".ca_mlp");

            for (int j = 0; j < 2; ++j) {
                string js = std::to_string(j);
                const VoxelPlan &plan = (j % 2 == 0) ? plan_even : plan_odd;
                auto h = layer_norm(q, p + ".ln1_layers." + js, 1e-6);
                q = q + voxel_self_attn_bf16(h, p + ".sa_layers." + js, plan, /*heads=*/8, /*dh=*/64);
                q = q + swiglu_mlp(layer_norm(q, p + ".ln2_layers." + js, 1e-6), p + ".mlp_layers." + js);
            }
        }

        if (check) check();
        auto shape_raw = output_swiglu_mlp(q, "gs.gs_output_shape_mlp").contiguous();  // (M, 640)
        auto color_raw = output_swiglu_mlp(q, "gs.gs_output_color_mlp").contiguous();  // (M, 3136)

        const int64_t N = int64_t(M) * gs_expansion_;
        auto ply_gpu = at::empty({N, 62}, gpu(at::kFloat));
        auto prev_xyz = at::empty({N, 3}, gpu(at::kFloat));
        auto prev_rgb = at::empty({N, 3}, gpu(at::kFloat));
        auto prev_alpha = at::empty({N}, gpu(at::kFloat));
        auto prev_rad = at::empty({N}, gpu(at::kFloat));

        if (flito_decode_gs_ply(
                shape_raw.data_ptr(), color_raw.data_ptr(), voxel_xyz.data_ptr<float>(),
                ply_gpu.data_ptr<float>(), prev_xyz.data_ptr<float>(), prev_rgb.data_ptr<float>(),
                prev_alpha.data_ptr<float>(), prev_rad.data_ptr<float>(),
                M, gs_expansion_, region_scaling_, scaling_scalar_, min_scaling_, opacity_bias_))
            throw std::runtime_error("gfx1201 decode_gs_ply kernel failed");

        // Render crisp 600x600 studio preview thumbnail on GPU (front-3/4 view matching FLiTo demo).
        // Filter out nearly-transparent / offscreen splats before depth sorting & rasterization.
        constexpr int PW = 600, PH = 600;
        auto depth = at::empty({N}, gpu(at::kFloat));
        auto proj = at::empty({N, 3}, gpu(at::kFloat));
        if (flito_project_splats(prev_xyz.data_ptr<float>(), prev_rad.data_ptr<float>(),
                                 depth.data_ptr<float>(), proj.data_ptr<float>(),
                                 int(N), PW, PH, 2.25f, 0.55f, 0.85f, 45.f))
            throw std::runtime_error("gfx1201 splat projection failed");
        auto vis = (prev_alpha > 0.08f) & (depth < 1e8f);
        auto vis_idx = at::nonzero(vis).squeeze(-1);  // (Nv,) int64
        auto vis_order = at::argsort(depth.index_select(0, vis_idx), /*dim=*/0, /*descending=*/false);
        auto sorted_idx = vis_idx.index_select(0, vis_order).to(at::kInt).contiguous();
        auto prev_rgba_gpu = at::empty({PH, PW, 4}, gpu(at::kByte));
        if (flito_rasterize_preview(sorted_idx.data_ptr<int32_t>(), proj.data_ptr<float>(),
                                    prev_rgb.data_ptr<float>(), prev_alpha.data_ptr<float>(),
                                    prev_rgba_gpu.data_ptr<uint8_t>(), int(sorted_idx.numel()), PW, PH))
            throw std::runtime_error("gfx1201 splat preview rasterizer failed");

        GaussianOutput out;
        out.ply_vertices_cpu = ply_gpu.cpu().contiguous();
        out.preview_rgba_cpu = prev_rgba_gpu.cpu().contiguous();
        out.num_voxels = M;
        out.num_gaussians = N;
        return out;
    }
};

}  // namespace flito
