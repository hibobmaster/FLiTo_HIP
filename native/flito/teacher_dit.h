#pragma once

#include "weights.h"
#include <cmath>
#include <vector>

namespace flito {

// Native C++ HIP implementation of Apple FLiTo's Teacher Flow Matching DiffusionTransformer
// (flito_teacher_fm.ckpt: 28 blocks, dim=1152, 16 heads, head_dim=72, SwiGLU, Heun ODE + CFG).
// Optimized for AMD RX 9070 XT (gfx1201, wave32):
//  - Precomputes cross-attention K/V for all 28 blocks once before the ODE loop
//  - Reduces unconditional CFG cross-attention to a single exact precomputed [1, 1152] vector per block
//  - Single-read wave32 AdaLN LayerNorm + PixArt modulate kernel (and in-place norm2 + modulate)
//  - Batched [2, 8192, 1152] CFG self-attention & SwiGLU GEMMs + fused batched QKV RMSNorm split
class FlitoTeacherDiT : public Weights {
    int num_latent_ = 8192;
    int dim_latent_ = 32;
    int dim_hidden_ = 1152;
    int num_heads_ = 16;
    int head_dim_ = 72;
    int num_blocks_ = 28;
    float t_eps_ = 0.0001f;
    float latent_mean_ = 0.0661f;
    float latent_std_ = 1.6464f;

    struct CrossAttnCache {
        std::vector<Tensor> k_cond;         // [num_blocks] of (1, 16, 1374, 72) BF16
        std::vector<Tensor> v_cond;         // [num_blocks] of (1, 16, 1374, 72) BF16
        std::vector<Tensor> uncond_ca_out;  // [num_blocks] of (1, 1152) BF16
    };

    CrossAttnCache build_cross_attn_cache(const Tensor &cond_tokens, bool use_cfg, const Check &check) const {
        CrossAttnCache cache;
        cache.k_cond.reserve(num_blocks_);
        cache.v_cond.reserve(num_blocks_);
        if (use_cfg) cache.uncond_ca_out.reserve(num_blocks_);

        // Embed conditioning tokens once: y_proj (Linear -> GELU-tanh -> Linear)
        auto cond_2d = cond_tokens.squeeze(0);  // (1374, 5120)
        auto cond_emb = linear(at::gelu(linear(cond_2d, "cond_embedder.y_proj.fc1"), "tanh"),
                               "cond_embedder.y_proj.fc2");  // (1374, 1152)
        const int64_t cond_len = cond_emb.size(0);

        Tensor uncond_vec;
        if (use_cfg) {
            auto y_emb = (*this)["cond_embedder.y_embedding"].unsqueeze(0);  // (1, 5120)
            uncond_vec = linear(at::gelu(linear(y_emb, "cond_embedder.y_proj.fc1"), "tanh"),
                                "cond_embedder.y_proj.fc2");  // (1, 1152)
        }

        for (int i = 0; i < num_blocks_; ++i) {
            if (check) check();
            const string p = "blocks." + std::to_string(i) + ".cross_attn";

            auto kv_in = layer_norm(cond_emb, p + ".layernorm_kv", 1e-5);
            auto kv = linear(kv_in, p + ".linear_kv");  // (1374, 2304)
            auto chunks = kv.chunk(2, -1);
            auto k_c = rms_norm(chunks[0], p + ".rmsnorm_k", 1e-8)
                           .view({1, cond_len, num_heads_, head_dim_})
                           .transpose(1, 2)
                           .contiguous();
            auto v_c = chunks[1]
                           .view({1, cond_len, num_heads_, head_dim_})
                           .transpose(1, 2)
                           .contiguous();
            cache.k_cond.push_back(std::move(k_c));
            cache.v_cond.push_back(std::move(v_c));

            if (use_cfg) {
                // All 1374 unconditional tokens equal uncond_vec -> identical K and V across sequence
                // -> softmax weights are uniform 1/1374 -> SDPA output is identically V_0 for every query!
                auto ukv_in = layer_norm(uncond_vec, p + ".layernorm_kv", 1e-5);
                auto ukv = linear(ukv_in, p + ".linear_kv");  // (1, 2304)
                auto v_u = ukv.narrow(-1, dim_hidden_, dim_hidden_);
                cache.uncond_ca_out.push_back(linear(v_u, p + ".linear_out").contiguous());  // (1, 1152)
            }
        }
        return cache;
    }

    Tensor eval_velocity(const Tensor &z_fp32, float t_val, bool use_cfg, float cfg_scale,
                         const CrossAttnCache &cache, Tensor &h_buf, Tensor &q_buf, Tensor &k_buf, Tensor &v_buf,
                         const Check &check) const {
        const int B = use_cfg ? 2 : 1;
        const int rows = B * num_latent_;

        // 1. Timestep Fourier embedding -> t_proj (1, 1152) -> t0 (6, 1152)
        const auto &freqs = (*this)["t_embedder.freq_bands"];  // (32,) FP32
        auto ang = freqs * t_val;
        auto t_fourier = at::cat({ang.sin(), ang.cos()}, 0).unsqueeze(0).to(at::kBFloat16);  // (1, 64)
        auto t_proj = linear(at::silu(linear(t_fourier, "t_proj.0")), "t_proj.2");           // (1, 1152)
        auto t0 = linear(at::silu(t_proj), "t0_proj.1").view({6, dim_hidden_});              // (6, 1152)

        // 2. Latent projection + z_proj_ln + prebaked pos_embed (shared by cond & uncond)
        auto lat = layer_norm(linear(z_fp32.to(at::kBFloat16), "z_proj"), "z_proj_ln", 1e-6) + (*this)["pos_embed"];
        Tensor x = use_cfg ? at::stack({lat, lat}, 0).contiguous() : lat.unsqueeze(0).contiguous();  // (B, 8192, 1152)

        // 3. 28 DiTBlocks
        for (int i = 0; i < num_blocks_; ++i) {
            if (check) check();
            const string p = "blocks." + std::to_string(i);
            auto mod = ((*this)[p + ".scale_shift_table"] + t0).contiguous();  // (6, 1152)

            // 3a. Self-Attention with PixArt AdaLN
            if (flito_adaln_modulate_bf16(x.data_ptr(), mod[0].data_ptr(), mod[1].data_ptr(),
                                          h_buf.data_ptr(), nullptr, rows, dim_hidden_, 1e-6f))
                throw std::runtime_error("gfx1201 Teacher AdaLN-MSA failed");

            auto qkv = linear(h_buf, p + ".attn.linear_qkv").contiguous();  // (B, 8192, 3456)
            if (flito_batched_qkv_rmsnorm_split_bf16(
                    qkv.data_ptr(),
                    (*this)[p + ".attn.rmsnorm_q.scale"].data_ptr(),
                    (*this)[p + ".attn.rmsnorm_k.scale"].data_ptr(),
                    q_buf.data_ptr(), k_buf.data_ptr(), v_buf.data_ptr(),
                    B, num_latent_, num_heads_, head_dim_, 1e-8f))
                throw std::runtime_error("gfx1201 Teacher batched QKV RMSNorm split failed");

            auto attn = at::scaled_dot_product_attention(q_buf, k_buf, v_buf)
                            .transpose(1, 2)
                            .reshape({B, num_latent_, dim_hidden_});
            attn = linear(attn, p + ".attn.linear_out");
            scaled_res_add_inplace(x, attn, mod[2]);

            // 3b. Cross-Attention: full SDPA for cond (b=0), exact precomputed vector add for uncond (b=1)
            const string cp = p + ".cross_attn";
            auto x_c = x.select(0, 0);  // (8192, 1152) view into x[0]
            auto q_in = layer_norm(x_c, cp + ".layernorm_q", 1e-5);
            auto q_c = rms_norm(linear(q_in, cp + ".linear_q"), cp + ".rmsnorm_q", 1e-8)
                           .view({1, num_latent_, num_heads_, head_dim_})
                           .transpose(1, 2);
            auto ca_c = at::scaled_dot_product_attention(q_c, cache.k_cond[i], cache.v_cond[i])
                            .squeeze(0)
                            .transpose(0, 1)
                            .reshape({num_latent_, dim_hidden_});
            x_c.add_(linear(ca_c, cp + ".linear_out"));
            if (use_cfg) {
                x.select(0, 1).add_(cache.uncond_ca_out[i]);
            }

            // 3c. norm2 (in-place on x!) + PixArt AdaLN modulate + SwiGLU FFN
            if (flito_adaln_modulate_bf16(x.data_ptr(), mod[3].data_ptr(), mod[4].data_ptr(),
                                          h_buf.data_ptr(), x.data_ptr(), rows, dim_hidden_, 1e-6f))
                throw std::runtime_error("gfx1201 Teacher AdaLN-MLP failed");

            auto gate_up = linear(h_buf, p + ".mlp.w13");  // (B, 8192, 6144)
            auto mid = swiglu_bf16(gate_up);               // (B, 8192, 3072)
            auto mlp_out = linear(mid, p + ".mlp.w2");     // (B, 8192, 1152) with bias
            scaled_res_add_inplace(x, mlp_out, mod[5]);
        }

        // 4. FinalLayer: AdaLN(shift, scale) -> Linear(1152 -> 32)
        auto fl_mod = linear(at::silu(linear(t_proj, "final_layer.adaLN_modulation.0")),
                             "final_layer.adaLN_modulation.2")
                          .view({2, dim_hidden_})
                          .contiguous();
        if (flito_adaln_modulate_bf16(x.data_ptr(), fl_mod[0].data_ptr(), fl_mod[1].data_ptr(),
                                      h_buf.data_ptr(), nullptr, rows, dim_hidden_, 1e-6f))
            throw std::runtime_error("gfx1201 Teacher FinalLayer AdaLN failed");

        auto out = linear(h_buf, "final_layer.linear").to(at::kFloat);  // (B, 8192, 32)
        if (use_cfg) {
            auto v_c = out.select(0, 0);
            auto v_u = out.select(0, 1);
            return v_u + cfg_scale * (v_c - v_u);
        }
        return out.select(0, 0);
    }

public:
    explicit FlitoTeacherDiT(const string &file, const Check &check) : Weights(file, check) {
        if (!meta("num_latent").empty()) num_latent_ = std::stoi(meta("num_latent"));
        if (!meta("dim_latent").empty()) dim_latent_ = std::stoi(meta("dim_latent"));
        if (!meta("dim_hidden").empty()) dim_hidden_ = std::stoi(meta("dim_hidden"));
        if (!meta("num_heads").empty()) num_heads_ = std::stoi(meta("num_heads"));
        if (!meta("num_blocks").empty()) num_blocks_ = std::stoi(meta("num_blocks"));
        if (!meta("t_eps").empty()) t_eps_ = std::stof(meta("t_eps"));
        if (!meta("latent_mean").empty()) latent_mean_ = std::stof(meta("latent_mean"));
        if (!meta("latent_std").empty()) latent_std_ = std::stof(meta("latent_std"));
        head_dim_ = dim_hidden_ / num_heads_;
    }

    // Runs 2nd-order Heun ODE integration with CFG and returns unnormalized LiTo latents [1, 8192, 32] BF16.
    Tensor sample(const Tensor &cond_tokens, int num_steps, float cfg_scale, uint32_t seed,
                  const Check &check, const std::function<void(int)> &progress) const {
        const bool use_cfg = std::abs(cfg_scale - 1.0f) > 1e-4f;
        const int B = use_cfg ? 2 : 1;

        auto cache = build_cross_attn_cache(cond_tokens, use_cfg, check);

        auto h_buf = at::empty({B, num_latent_, dim_hidden_}, gpu());
        auto q_buf = at::empty({B, num_heads_, num_latent_, head_dim_}, gpu());
        auto k_buf = at::empty({B, num_heads_, num_latent_, head_dim_}, gpu());
        auto v_buf = at::empty({B, num_heads_, num_latent_, head_dim_}, gpu());

        at::manual_seed(seed);
        auto z = at::randn({num_latent_, dim_latent_}, gpu(at::kFloat));  // FP32 ODE state

        for (int step = 0; step < num_steps; ++step) {
            if (check) check();
            float t0 = t_eps_ + (1.0f - t_eps_) * (float(step) / float(num_steps));
            float t1 = t_eps_ + (1.0f - t_eps_) * (float(step + 1) / float(num_steps));
            float hi = t1 - t0;

            auto v1 = eval_velocity(z, t0, use_cfg, cfg_scale, cache, h_buf, q_buf, k_buf, v_buf, check);
            auto z_pred = z + hi * v1;
            auto v2 = eval_velocity(z_pred, t1, use_cfg, cfg_scale, cache, h_buf, q_buf, k_buf, v_buf, check);
            z = z + (0.5f * hi) * (v1 + v2);

            if (progress) progress(step + 1);
        }

        if (!at::isfinite(z).all().item<bool>())
            throw std::runtime_error("FLiTo Teacher FM 采样输出包含非有限数值。");

        auto unnorm = (z * latent_std_ + latent_mean_).to(at::kBFloat16).unsqueeze(0).contiguous();
        return unnorm;  // (1, 8192, 32)
    }
};

}  // namespace flito
