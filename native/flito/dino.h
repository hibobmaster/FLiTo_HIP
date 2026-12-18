#pragma once

#include "weights.h"
#include <array>
#include <vector>

namespace flito {

// Native C++ HIP implementation of SpatialDinov2 ("dinov2_vitl14_reg_rgba_4_11_17_23").
// Runs DINOv2 ViT-L/14+reg (24 blocks, 16 heads, dim=1024, exact GELU, LayerScale) on 518x518
// images, captures blocks [4, 11, 17, 23], applies non-affine LayerNorm, and concatenates the
// 1024-dim RGBA Conv2d patch branch with learnable CLS/register paddings -> [1, 1374, 5120].
class DinoEncoder : public Weights {
    static constexpr int EMBED_DIM = 1024;
    static constexpr int NUM_HEADS = 16;
    static constexpr int HEAD_DIM = 64;
    static constexpr int NUM_BLOCKS = 24;
    static constexpr int NUM_REGS = 4;

    Tensor dino_block(Tensor x, int idx) const {
        const string p = "dino.blocks." + std::to_string(idx);
        const int64_t n = x.size(1);

        // Pre-LN -> Multi-head self-attention (no QK-norm) -> LayerScale residual
        auto h = layer_norm(x, p + ".norm1", 1e-6);
        auto qkv = linear(h, p + ".attn.qkv").view({1, n, 3, NUM_HEADS, HEAD_DIM});
        auto q = qkv.select(2, 0).transpose(1, 2);  // (1, 16, n, 64)
        auto k = qkv.select(2, 1).transpose(1, 2);
        auto v = qkv.select(2, 2).transpose(1, 2);
        auto attn = at::scaled_dot_product_attention(q, k, v)
                        .transpose(1, 2)
                        .reshape({1, n, EMBED_DIM});
        attn = linear(attn, p + ".attn.proj");
        scaled_res_add_inplace(x, attn, (*this)[p + ".ls1.gamma"]);

        // Pre-LN -> Exact GELU MLP -> LayerScale residual
        h = layer_norm(x, p + ".norm2", 1e-6);
        h = linear(h, p + ".mlp.fc1");
        h = at::gelu(h, "none");  // Exact erf-based GELU (matches DINOv2 training)
        h = linear(h, p + ".mlp.fc2");
        scaled_res_add_inplace(x, h, (*this)[p + ".ls2.gamma"]);
        return x;
    }

public:
    struct BackboneOut {
        Tensor dino_feat;  // (1, 1374, 4096) BF16
        Tensor rgba_in;    // (1, 4, 518, 518) BF16
    };

    explicit DinoEncoder(const string &file, const Check &check) : Weights(file, check) {}

    // Runs the shared frozen DINOv2 ViT-L/14+reg backbone once per preprocessed image.
    BackboneOut encode_backbone(const Preprocessed518 &prep, const Check &check) const {
        constexpr int R = 518;
        auto rgb = at::from_blob(const_cast<float *>(prep.premultiplied_rgb.data()), {R, R, 3}, at::kFloat)
                       .to(gpu(at::kFloat))
                       .permute({2, 0, 1})
                       .unsqueeze(0);  // (1, 3, 518, 518)
        auto alpha = at::from_blob(const_cast<float *>(prep.alpha.data()), {R, R}, at::kFloat)
                         .to(gpu(at::kFloat))
                         .unsqueeze(0)
                         .unsqueeze(0);  // (1, 1, 518, 518)

        auto mean = at::tensor({0.485f, 0.456f, 0.406f}, gpu(at::kFloat)).view({1, 3, 1, 1});
        auto stdv = at::tensor({0.229f, 0.224f, 0.225f}, gpu(at::kFloat)).view({1, 3, 1, 1});
        auto rgb_norm = ((rgb - mean) / stdv).to(at::kBFloat16);

        // 1. DINOv2 patch embedding + CLS/reg + prebaked 37x37 pos_embed
        auto patches = at::conv2d(rgb_norm, (*this)["dino.patch_embed.proj.weight"],
                                  (*this)["dino.patch_embed.proj.bias"], {14, 14})
                           .flatten(2)
                           .transpose(1, 2);  // (1, 1369, 1024)
        const auto &pos = (*this)["dino.pos_embed"];  // (1, 1370, 1024)
        auto cls = (*this)["dino.cls_token"] + pos.narrow(1, 0, 1);
        patches = patches + pos.narrow(1, 1, 1369);
        auto x = at::cat({cls, (*this)["dino.register_tokens"], patches}, 1).contiguous();  // (1, 1374, 1024)

        // Capture layers [4, 11, 17, 23]
        std::vector<Tensor> captured;
        captured.reserve(4);
        for (int i = 0; i < NUM_BLOCKS; ++i) {
            if (check) check();
            x = dino_block(std::move(x), i);
            if (i == 4 || i == 11 || i == 17 || i == 23) {
                captured.push_back(x.clone());
            }
        }
        auto dino_feat = at::cat(captured, -1);  // (1, 1374, 4096)
        // dino_normalize_concat_tokens=True -> non-affine LayerNorm with PyTorch default eps=1e-5
        dino_feat = at::layer_norm(dino_feat, {4096}, c10::nullopt, c10::nullopt, 1e-5);
        auto rgba_in = at::cat({rgb_norm, alpha.to(at::kBFloat16)}, 1).contiguous();  // (1, 4, 518, 518)
        return BackboneOut{std::move(dino_feat), std::move(rgba_in)};
    }

    // Completes conditioning tokens [1, 1374, 5120] using the specified checkpoint's patch_encoder weights.
    static Tensor finish_encode(const BackboneOut &bb,
                                const Tensor &conv_w, const Tensor &conv_b, const Tensor &paddings) {
        auto conv_feat = at::conv2d(bb.rgba_in, conv_w, conv_b, {14, 14})
                             .flatten(2)
                             .transpose(1, 2);  // (1, 1369, 1024)
        auto extra = at::cat({paddings.unsqueeze(0), conv_feat}, 1);  // (1, 1374, 1024)
        return at::cat({bb.dino_feat, extra}, -1).contiguous();  // (1, 1374, 5120)
    }

    // Default 1-step patch_encoder weights.
    Tensor finish_encode(const BackboneOut &bb) const {
        return finish_encode(bb,
                             (*this)["patch_encoder.learnable_model.weight"],
                             (*this)["patch_encoder.learnable_model.bias"],
                             (*this)["patch_encoder.learnable_paddings"]);
    }

    // Convenience: full 1-step conditioning [1, 1374, 5120] BF16 on GPU.
    Tensor encode(const Preprocessed518 &prep, const Check &check) const {
        return finish_encode(encode_backbone(prep, check));
    }
};

}  // namespace flito
