#pragma once

#include "weights.h"
#include <cmath>
#include <vector>

namespace flito {

// Native C++ HIP implementation of Apple FLiTo's MultiHeadFullSelfDiffusionTransformer.
// Optimized for AMD RX 9070 XT (gfx1201, wave32):
//  - Single-pass wave32 RMSNorm
//  - Fused QK-RMSNorm + QKV split + [H, N, Dh] transpose in 1 kernel launch
//  - Fused w13 GEMM + gfx1201 SwiGLU kernel
//  - Fused scaled residual add (attn_scale / mlp_scale)
class FlitoDiT : public Weights {
    int num_latent_ = 8192;
    int dim_latent_ = 32;
    int dim_hidden_ = 1536;
    int num_heads_ = 24;
    int head_dim_ = 64;
    int num_blocks_ = 30;
    int n_ts_ = 32, n_te_ = 32, n_td_ = 32;
    float latent_mean_ = 0.0661f;
    float latent_std_ = 1.6464f;

    Tensor embed_time(const string &name, float t_val) const {
        const auto &freqs = (*this)["time_embedder_dict." + name + ".freqs"];  // (128,) fp32
        auto args = freqs * t_val;
        auto sin_cos = at::cat({args.cos(), args.sin()}, 0).unsqueeze(0).to(at::kBFloat16);  // (1, 256)
        auto h = at::silu(linear(sin_cos, "time_embedder_dict." + name + ".mlp.0"));
        return linear(h, "time_embedder_dict." + name + ".mlp.2");  // (1, 1536)
    }

    Tensor dit_block(Tensor x, int idx) const {
        const string p = "shared_blocks." + std::to_string(idx);
        const int rows = int(x.size(0));

        // 1. Pre-RMSNorm -> QKV projection -> fused QK-RMSNorm + split + transpose -> Flash SDPA -> out_proj
        auto h = rms_norm(x, p + ".norm1", 1e-6);
        auto qkv = linear(h, p + ".attn.linear_qkv").contiguous();  // (N, 3*D)
        auto q = at::empty({1, num_heads_, rows, head_dim_}, gpu());
        auto k = at::empty({1, num_heads_, rows, head_dim_}, gpu());
        auto v = at::empty({1, num_heads_, rows, head_dim_}, gpu());
        if (flito_qkv_rmsnorm_split_bf16(
                qkv.data_ptr(),
                (*this)[p + ".attn.rmsnorm_q.scale"].data_ptr(),
                (*this)[p + ".attn.rmsnorm_k.scale"].data_ptr(),
                q.data_ptr(), k.data_ptr(), v.data_ptr(),
                rows, num_heads_, head_dim_, 1e-8f))
            throw std::runtime_error("gfx1201 QKV RMSNorm split failed");

        auto attn = at::scaled_dot_product_attention(q, k, v)
                        .squeeze(0)
                        .transpose(0, 1)
                        .reshape({rows, dim_hidden_});
        attn = linear(attn, p + ".attn.linear_out");
        scaled_res_add_inplace(x, attn, (*this)[p + ".attn_scale"]);

        // 2. Pre-RMSNorm -> Fused w13 GEMM -> gfx1201 SwiGLU -> w2 -> scaled residual add
        h = rms_norm(x, p + ".norm2", 1e-6);
        auto gate_up = linear(h, p + ".mlp.w13");  // (N, 2*3072)
        auto mid = swiglu_bf16(gate_up);           // (N, 3072)
        auto mlp_out = linear(mid, p + ".mlp.w2");
        scaled_res_add_inplace(x, mlp_out, (*this)[p + ".mlp_scale"]);
        return x;
    }

public:
    explicit FlitoDiT(const string &file, const Check &check) : Weights(file, check) {
        if (!meta("num_latent").empty()) num_latent_ = std::stoi(meta("num_latent"));
        if (!meta("dim_latent").empty()) dim_latent_ = std::stoi(meta("dim_latent"));
        if (!meta("dim_hidden").empty()) dim_hidden_ = std::stoi(meta("dim_hidden"));
        if (!meta("num_heads").empty()) num_heads_ = std::stoi(meta("num_heads"));
        if (!meta("num_blocks").empty()) num_blocks_ = std::stoi(meta("num_blocks"));
        if (!meta("num_time_start_tokens").empty()) n_ts_ = std::stoi(meta("num_time_start_tokens"));
        if (!meta("num_time_end_tokens").empty()) n_te_ = std::stoi(meta("num_time_end_tokens"));
        if (!meta("num_time_delta_tokens").empty()) n_td_ = std::stoi(meta("num_time_delta_tokens"));
        if (!meta("latent_mean").empty()) latent_mean_ = std::stof(meta("latent_mean"));
        if (!meta("latent_std").empty()) latent_std_ = std::stof(meta("latent_std"));
        head_dim_ = dim_hidden_ / num_heads_;
    }

    // Runs MeanFlow sampling (default 1 step) and returns unnormalized LiTo latents [1, 8192, 32] BF16.
    Tensor sample(const Tensor &cond_tokens, int num_steps, uint32_t seed,
                  const Check &check, const std::function<void(int)> &progress) const {
        // Embed conditioning tokens once: ConditionEmbedder.y_proj (Linear -> GELU-tanh -> Linear)
        auto cond_2d = cond_tokens.squeeze(0);  // (1374, 5120)
        auto cond_h = at::gelu(linear(cond_2d, "cond_embedder.y_proj.fc1"), "tanh");
        auto cond_emb = linear(cond_h, "cond_embedder.y_proj.fc2");  // (1374, 1536)

        at::manual_seed(seed);
        auto z = at::randn({num_latent_, dim_latent_}, gpu(at::kFloat));  // FP32 state accumulation

        for (int step = 0; step < num_steps; ++step) {
            if (check) check();
            float t_start = float(step) / float(num_steps);
            float t_end = float(step + 1) / float(num_steps);
            float t_delta = t_end - t_start;

            auto ts_tok = embed_time("time_start", t_start).expand({n_ts_, dim_hidden_});
            auto te_tok = embed_time("time_end", t_end).expand({n_te_, dim_hidden_});
            auto td_tok = embed_time("time_delta", t_delta).expand({n_td_, dim_hidden_});
            auto time_cond = at::cat({ts_tok, te_tok, td_tok}, 0) + (*this)["cond_pos_mtx"];  // (96, 1536)

            auto lat = linear(z.to(at::kBFloat16), "z_proj") + (*this)["pos_mtx"];  // (8192, 1536)
            auto x = at::cat({lat, cond_emb, time_cond}, 0).contiguous();           // (9662, 1536)

            for (int b = 0; b < num_blocks_; ++b) {
                if (check) check();
                x = dit_block(std::move(x), b);
            }

            auto lat_out = x.narrow(0, 0, num_latent_);
            auto u = linear(rms_norm(lat_out, "modality_final_layers.0.norm", 1e-6),
                            "modality_final_layers.0.linear");  // (8192, 32)
            z.add_(u.to(at::kFloat), t_delta);
            if (progress) progress(step + 1);
        }

        if (!at::isfinite(z).all().item<bool>())
            throw std::runtime_error("FLiTo DiT 采样输出包含非有限数值。");

        // Unnormalize: latent = z * latent_std + latent_mean
        auto unnorm = (z * latent_std_ + latent_mean_).to(at::kBFloat16).unsqueeze(0).contiguous();
        return unnorm;  // (1, 8192, 32)
    }
};

}  // namespace flito
