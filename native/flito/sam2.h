#pragma once
// Native C++20/HIP SAM 2.1 Hiera Base+ interactive subject segmenter (RX 9070 XT BF16).
// Runs Hiera vision encoder once per image (cached in VRAM, ~35 ms) and TwoWay mask decoder per prompt (~5 ms).
#include "weights.h"
#include <cmath>
#include <vector>

namespace flito {

struct Sam2ImageEmbeds {
    Tensor feat_s0;  // [1, 32, 256, 256] BF16
    Tensor feat_s1;  // [1, 64, 128, 128] BF16
    Tensor feat_s2;  // [1, 256, 64, 64] BF16 (includes no_memory_embedding)
};

struct Sam2Segmenter {
    struct HieraBlock {
        int dim = 0, dim_out = 0, heads = 0, window_size = 0;
        bool query_pool = false;
        Tensor ln1_w, ln1_b, ln2_w, ln2_b;
        Tensor qkv_w, qkv_b, proj_w, proj_b;
        Tensor skip_w, skip_b;
        Tensor mlp_in_w, mlp_in_b, mlp_out_w, mlp_out_b;
    };

    struct TwoWayAttn {
        int heads = 8, head_dim = 16;
        Tensor qw, qb, kw, kb, vw, vb, ow, ob;
        Tensor operator()(const Tensor &q, const Tensor &k, const Tensor &v) const {
            // q, k, v: [1, S, 256]
            auto Q = at::linear(q, qw, qb).view({1, -1, heads, head_dim}).transpose(1, 2);
            auto K = at::linear(k, kw, kb).view({1, -1, heads, head_dim}).transpose(1, 2);
            auto V = at::linear(v, vw, vb).view({1, -1, heads, head_dim}).transpose(1, 2);
            auto out = at::scaled_dot_product_attention(Q, K, V).transpose(1, 2).contiguous().view({1, -1, heads * head_dim});
            return at::linear(out, ow, ob);
        }
    };

    struct TwoWayLayer {
        bool skip_first_pe = false;
        TwoWayAttn self_attn, t2i, i2t;
        Tensor ln1_w, ln1_b, ln2_w, ln2_b, ln3_w, ln3_b, ln4_w, ln4_b;
        Tensor mlp_in_w, mlp_in_b, mlp_out_w, mlp_out_b;
    };

    struct MLP3 {
        Tensor w0, b0, w1, b1, w2, b2;
        Tensor operator()(const Tensor &x) const {
            auto h = at::relu(at::linear(x, w0, b0));
            h = at::relu(at::linear(h, w1, b1));
            return at::linear(h, w2, b2);
        }
    };

    // Vision encoder
    Tensor patch_w, patch_b;
    Tensor pos_embed_256;       // [1, 256, 256, 112]
    Tensor no_memory_embedding; // [1, 256, 1, 1]
    std::vector<HieraBlock> blocks;
    Tensor fpn_w[4], fpn_b[4];
    Tensor conv_s0_w, conv_s0_b, conv_s1_w, conv_s1_b;

    // Prompt encoder
    Tensor pe_matrix;           // [2, 128] FP32
    Tensor image_pe_64;         // [1, 256, 64, 64] BF16
    Tensor point_embed;         // [4, 256] BF16 (0=neg, 1=pos, 2=box_tl, 3=box_br)
    Tensor not_a_point_embed;   // [1, 256] BF16
    Tensor no_mask_embed;       // [1, 256] BF16

    // Mask decoder
    Tensor obj_score_token, iou_token, mask_tokens;  // [1,256], [1,256], [4,256]
    TwoWayLayer layers[2];
    TwoWayAttn final_t2i;
    Tensor final_ln_w, final_ln_b;
    Tensor up1_w, up1_b, up_ln_w, up_ln_b, up2_w, up2_b;
    MLP3 hyper[4];
    MLP3 iou_head;

    string cached_key;
    Sam2ImageEmbeds cached_embeds;

    explicit Sam2Segmenter(const fs::path &path, const Check &check) {
        Weights L(path.string(), check);
        auto get = [&](const string &k) { return L[k]; };
        auto load_attn = [&](TwoWayAttn &a, const string &p, int internal_dim) {
            a.heads = 8;
            a.head_dim = internal_dim / 8;
            a.qw = get(p + ".q_proj.weight"); a.qb = get(p + ".q_proj.bias");
            a.kw = get(p + ".k_proj.weight"); a.kb = get(p + ".k_proj.bias");
            a.vw = get(p + ".v_proj.weight"); a.vb = get(p + ".v_proj.bias");
            a.ow = get(p + ".o_proj.weight"); a.ob = get(p + ".o_proj.bias");
        };
        auto load_mlp3 = [&](MLP3 &m, const string &p) {
            m.w0 = get(p + ".proj_in.weight"); m.b0 = get(p + ".proj_in.bias");
            m.w1 = get(p + ".layers.0.weight"); m.b1 = get(p + ".layers.0.bias");
            m.w2 = get(p + ".proj_out.weight"); m.b2 = get(p + ".proj_out.bias");
        };

        patch_w = get("vision_encoder.backbone.patch_embed.projection.weight");
        patch_b = get("vision_encoder.backbone.patch_embed.projection.bias");
        pos_embed_256 = get("vision.pos_embed_256");
        no_memory_embedding = get("vision.no_memory_embedding");

        static constexpr int blocks_per_stage[4] = {2, 3, 16, 3};
        static constexpr int dims[4] = {112, 224, 448, 896};
        static constexpr int heads[4] = {2, 4, 8, 16};
        static constexpr int wins[4] = {8, 4, 14, 7};
        blocks.resize(24);
        int idx = 0;
        for (int s = 0; s < 4; ++s) {
            for (int b = 0; b < blocks_per_stage[s]; ++b, ++idx) {
                check();
                auto &blk = blocks[idx];
                blk.dim = (s > 0 && b == 0) ? dims[s - 1] : dims[s];
                blk.dim_out = dims[s];
                blk.heads = heads[s];
                int ws = (s > 0 && b == 0) ? wins[s - 1] : wins[s];
                blk.window_size = (idx == 12 || idx == 16 || idx == 20) ? 0 : ws;
                blk.query_pool = (s > 0 && b == 0);
                string p = "vision_encoder.backbone.blocks." + std::to_string(idx);
                blk.ln1_w = get(p + ".layer_norm1.weight"); blk.ln1_b = get(p + ".layer_norm1.bias");
                blk.ln2_w = get(p + ".layer_norm2.weight"); blk.ln2_b = get(p + ".layer_norm2.bias");
                blk.qkv_w = get(p + ".attn.qkv.weight"); blk.qkv_b = get(p + ".attn.qkv.bias");
                blk.proj_w = get(p + ".attn.proj.weight"); blk.proj_b = get(p + ".attn.proj.bias");
                if (blk.dim != blk.dim_out) {
                    blk.skip_w = get(p + ".proj.weight"); blk.skip_b = get(p + ".proj.bias");
                }
                blk.mlp_in_w = get(p + ".mlp.proj_in.weight"); blk.mlp_in_b = get(p + ".mlp.proj_in.bias");
                blk.mlp_out_w = get(p + ".mlp.proj_out.weight"); blk.mlp_out_b = get(p + ".mlp.proj_out.bias");
            }
        }
        for (int i = 0; i < 4; ++i) {
            string p = "vision_encoder.neck.convs." + std::to_string(i);
            fpn_w[i] = get(p + ".weight");
            fpn_b[i] = get(p + ".bias");
        }
        conv_s0_w = get("mask_decoder.conv_s0.weight"); conv_s0_b = get("mask_decoder.conv_s0.bias");
        conv_s1_w = get("mask_decoder.conv_s1.weight"); conv_s1_b = get("mask_decoder.conv_s1.bias");

        pe_matrix = L["prompt.pe_matrix"].to(at::kFloat);
        image_pe_64 = get("prompt.image_pe_64");
        point_embed = get("prompt_encoder.point_embed.weight");
        not_a_point_embed = get("prompt_encoder.not_a_point_embed.weight");
        no_mask_embed = get("prompt_encoder.no_mask_embed.weight");

        obj_score_token = get("mask_decoder.obj_score_token.weight");
        iou_token = get("mask_decoder.iou_token.weight");
        mask_tokens = get("mask_decoder.mask_tokens.weight");

        for (int i = 0; i < 2; ++i) {
            auto &ly = layers[i];
            ly.skip_first_pe = (i == 0);
            string p = "mask_decoder.transformer.layers." + std::to_string(i);
            load_attn(ly.self_attn, p + ".self_attn", 256);
            load_attn(ly.t2i, p + ".cross_attn_token_to_image", 128);
            load_attn(ly.i2t, p + ".cross_attn_image_to_token", 128);
            ly.ln1_w = get(p + ".layer_norm1.weight"); ly.ln1_b = get(p + ".layer_norm1.bias");
            ly.ln2_w = get(p + ".layer_norm2.weight"); ly.ln2_b = get(p + ".layer_norm2.bias");
            ly.ln3_w = get(p + ".layer_norm3.weight"); ly.ln3_b = get(p + ".layer_norm3.bias");
            ly.ln4_w = get(p + ".layer_norm4.weight"); ly.ln4_b = get(p + ".layer_norm4.bias");
            ly.mlp_in_w = get(p + ".mlp.proj_in.weight"); ly.mlp_in_b = get(p + ".mlp.proj_in.bias");
            ly.mlp_out_w = get(p + ".mlp.proj_out.weight"); ly.mlp_out_b = get(p + ".mlp.proj_out.bias");
        }
        load_attn(final_t2i, "mask_decoder.transformer.final_attn_token_to_image", 128);
        final_ln_w = get("mask_decoder.transformer.layer_norm_final_attn.weight");
        final_ln_b = get("mask_decoder.transformer.layer_norm_final_attn.bias");
        up1_w = get("mask_decoder.upscale_conv1.weight"); up1_b = get("mask_decoder.upscale_conv1.bias");
        up_ln_w = get("mask_decoder.upscale_layer_norm.weight"); up_ln_b = get("mask_decoder.upscale_layer_norm.bias");
        up2_w = get("mask_decoder.upscale_conv2.weight"); up2_b = get("mask_decoder.upscale_conv2.bias");
        for (int i = 0; i < 4; ++i) {
            load_mlp3(hyper[i], "mask_decoder.output_hypernetworks_mlps." + std::to_string(i));
        }
        load_mlp3(iou_head, "mask_decoder.iou_prediction_head");
    }

    static Tensor do_pool_2x2(const Tensor &x) {
        return at::max_pool2d(x.permute({0, 3, 1, 2}), {2, 2}, {2, 2}).permute({0, 2, 3, 1}).contiguous();
    }

    const Sam2ImageEmbeds &encode_image(const ImageRGBA &img, const string &key, const Check &check) {
        if (!key.empty() && key == cached_key && cached_embeds.feat_s2.defined()) {
            return cached_embeds;
        }
        check();
        auto host = at::from_blob(const_cast<uint8_t *>(img.rgba.data()), {img.height, img.width, 4}, at::kByte);
        auto rgb = host.slice(2, 0, 3).to(at::kCUDA, at::kFloat).permute({2, 0, 1}).unsqueeze(0).div_(255.f);
        auto x = at::upsample_bilinear2d(rgb, {1024, 1024}, /*align_corners=*/false);
        static const float mean_v[3] = {0.485f, 0.456f, 0.406f};
        static const float std_v[3] = {0.229f, 0.224f, 0.225f};
        auto mean = at::from_blob(const_cast<float *>(mean_v), {1, 3, 1, 1}, at::kFloat).to(at::kCUDA);
        auto stdt = at::from_blob(const_cast<float *>(std_v), {1, 3, 1, 1}, at::kFloat).to(at::kCUDA);
        x = ((x - mean) / stdt).to(at::kBFloat16);

        x = at::conv2d(x, patch_w, patch_b, {4, 4}, {3, 3}).permute({0, 2, 3, 1}).contiguous();
        x = x + pos_embed_256;

        Tensor stages[4];
        int stage_out_idx = 0;
        for (int idx = 0; idx < 24; ++idx) {
            if ((idx & 3) == 0) check();
            const auto &blk = blocks[idx];
            Tensor residual = x;
            auto h = at::layer_norm(x, {blk.dim}, blk.ln1_w, blk.ln1_b, 1e-6);
            if (blk.dim != blk.dim_out) {
                residual = do_pool_2x2(at::linear(h, blk.skip_w, blk.skip_b));
            }

            int64_t H = h.size(1), W = h.size(2);
            int64_t pad_h = 0, pad_w = 0, ws = blk.window_size;
            if (ws > 0) {
                pad_h = (ws - (H % ws)) % ws;
                pad_w = (ws - (W % ws)) % ws;
                if (pad_h > 0 || pad_w > 0) h = at::constant_pad_nd(h, {0, 0, 0, pad_w, 0, pad_h}, 0.0);
                int64_t nh = (H + pad_h) / ws, nw = (W + pad_w) / ws;
                h = h.view({1, nh, ws, nw, ws, blk.dim}).permute({0, 1, 3, 2, 4, 5}).contiguous().view({nh * nw, ws, ws, blk.dim});
            }

            int64_t B = h.size(0), hh = h.size(1), ww = h.size(2);
            int64_t head_dim = blk.dim_out / blk.heads;
            auto qkv = at::linear(h, blk.qkv_w, blk.qkv_b).view({B, hh * ww, 3, blk.heads, head_dim});
            auto q = qkv.select(2, 0);
            auto k = qkv.select(2, 1).transpose(1, 2);
            auto v = qkv.select(2, 2).transpose(1, 2);
            if (blk.query_pool) {
                auto qp = do_pool_2x2(q.reshape({B, hh, ww, blk.dim_out}));
                hh = qp.size(1);
                ww = qp.size(2);
                q = qp.reshape({B, hh * ww, blk.heads, head_dim});
            }
            q = q.transpose(1, 2);
            auto attn = at::scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view({B, hh, ww, blk.dim_out});
            attn = at::linear(attn, blk.proj_w, blk.proj_b);

            if (ws > 0) {
                int64_t ws_out = blk.query_pool ? ws / 2 : ws;
                int64_t H_out = blk.query_pool ? residual.size(1) : H;
                int64_t W_out = blk.query_pool ? residual.size(2) : W;
                int64_t ph_out = (ws_out - (H_out % ws_out)) % ws_out;
                int64_t pw_out = (ws_out - (W_out % ws_out)) % ws_out;
                int64_t nh = (H_out + ph_out) / ws_out, nw = (W_out + pw_out) / ws_out;
                attn = attn.view({1, nh, nw, ws_out, ws_out, blk.dim_out})
                           .permute({0, 1, 3, 2, 4, 5})
                           .contiguous()
                           .view({1, H_out + ph_out, W_out + pw_out, blk.dim_out});
                if (ph_out > 0 || pw_out > 0) {
                    attn = attn.slice(1, 0, H_out).slice(2, 0, W_out).contiguous();
                }
            }

            x = residual + attn;
            auto n2 = at::layer_norm(x, {blk.dim_out}, blk.ln2_w, blk.ln2_b, 1e-6);
            auto mlp = at::linear(at::gelu(at::linear(n2, blk.mlp_in_w, blk.mlp_in_b)), blk.mlp_out_w, blk.mlp_out_b);
            x = x + mlp;

            if (idx == 1 || idx == 4 || idx == 20 || idx == 23) {
                stages[stage_out_idx++] = x;
            }
        }

        // FPN Neck (top-down from stage 3 -> 0; top_down_levels = {2, 3})
        Tensor fpn[4];
        Tensor prev;
        for (int i = 3; i >= 0; --i) {
            auto lat = at::conv2d(stages[i].permute({0, 3, 1, 2}).contiguous(), fpn_w[3 - i], fpn_b[3 - i]);
            if (i == 2) {
                auto up = at::upsample_nearest2d(prev.to(at::kFloat), {lat.size(2), lat.size(3)}).to(at::kBFloat16);
                prev = lat + up;
            } else {
                prev = lat;
            }
            fpn[i] = prev;
        }

        // fpn[0]=256x256, fpn[1]=128x128, fpn[2]=64x64
        cached_embeds.feat_s0 = at::conv2d(fpn[0], conv_s0_w, conv_s0_b);
        cached_embeds.feat_s1 = at::conv2d(fpn[1], conv_s1_w, conv_s1_b);
        cached_embeds.feat_s2 = fpn[2] + no_memory_embedding;
        cached_key = key;
        return cached_embeds;
    }

    Tensor encode_coords(const std::vector<float> &xy_1024) const {
        // xy_1024: [N * 2] in [0, 1024] pixel coords (already +0.5 shifted)
        int64_t n = int64_t(xy_1024.size()) / 2;
        auto c = at::from_blob(const_cast<float *>(xy_1024.data()), {n, 2}, at::kFloat).to(at::kCUDA);
        c = (2.f * (c / 1024.f) - 1.f);
        auto ang = at::matmul(c, pe_matrix) * float(2.0 * M_PI);
        return at::cat({at::sin(ang), at::cos(ang)}, -1).to(at::kBFloat16);  // [N, 256]
    }

    void segment(ImageRGBA &img, const string &key, const SubjectSelection &sel, const Check &check) {
        const auto &emb = encode_image(img, key, check);
        check();

        // Build sparse prompt embeddings matching Sam2PromptEncoder
        std::vector<Tensor> sparse_parts;
        if (!sel.points.empty()) {
            std::vector<float> xy;
            std::vector<int> labels;
            xy.reserve((sel.points.size() + 1) * 2);
            labels.reserve(sel.points.size() + 1);
            for (const auto &p : sel.points) {
                xy.push_back(p.x * 1024.f + 0.5f);
                xy.push_back(p.y * 1024.f + 0.5f);
                labels.push_back(p.label);
            }
            if (!sel.has_box) {
                xy.push_back(0.5f);
                xy.push_back(0.5f);
                labels.push_back(-1);
            }
            auto pe = encode_coords(xy);  // [P, 256]
            for (size_t i = 0; i < labels.size(); ++i) {
                if (labels[i] == -1) {
                    pe[i].copy_(not_a_point_embed[0]);
                } else {
                    pe[i].add_(point_embed[labels[i]]);
                }
            }
            sparse_parts.push_back(pe);
        }
        if (sel.has_box) {
            std::vector<float> xy = {
                sel.box[0] * 1024.f + 0.5f, sel.box[1] * 1024.f + 0.5f,
                sel.box[2] * 1024.f + 0.5f, sel.box[3] * 1024.f + 0.5f,
                0.5f, 0.5f,
            };
            auto be = encode_coords(xy);  // [3, 256]
            be[0].add_(point_embed[2]);
            be[1].add_(point_embed[3]);
            be[2].copy_(not_a_point_embed[0]);
            sparse_parts.push_back(be);
        }

        // Output tokens: [obj_score(1), iou(1), mask_tokens(4), sparse...]
        std::vector<Tensor> tok_parts = {obj_score_token, iou_token, mask_tokens};
        for (auto &sp : sparse_parts) tok_parts.push_back(sp);
        auto point_pe = at::cat(tok_parts, 0).unsqueeze(0);  // [1, T, 256]

        auto img_emb = (emb.feat_s2 + no_mask_embed.view({1, 256, 1, 1})).flatten(2).transpose(1, 2).contiguous();  // [1, 4096, 256]
        auto img_pe = image_pe_64.flatten(2).transpose(1, 2).contiguous();  // [1, 4096, 256]

        Tensor queries = point_pe;
        Tensor keys = img_emb;
        for (int i = 0; i < 2; ++i) {
            const auto &ly = layers[i];
            if (ly.skip_first_pe) {
                queries = ly.self_attn(queries, queries, queries);
            } else {
                auto q = queries + point_pe;
                queries = queries + ly.self_attn(q, q, queries);
            }
            queries = at::layer_norm(queries, {256}, ly.ln1_w, ly.ln1_b, 1e-5);

            queries = queries + ly.t2i(queries + point_pe, keys + img_pe, keys);
            queries = at::layer_norm(queries, {256}, ly.ln2_w, ly.ln2_b, 1e-5);

            auto mlp = at::linear(at::relu(at::linear(queries, ly.mlp_in_w, ly.mlp_in_b)), ly.mlp_out_w, ly.mlp_out_b);
            queries = at::layer_norm(queries + mlp, {256}, ly.ln3_w, ly.ln3_b, 1e-5);

            keys = keys + ly.i2t(keys + img_pe, queries + point_pe, queries);
            keys = at::layer_norm(keys, {256}, ly.ln4_w, ly.ln4_b, 1e-5);
        }
        queries = queries + final_t2i(queries + point_pe, keys + img_pe, keys);
        queries = at::layer_norm(queries, {256}, final_ln_w, final_ln_b, 1e-5);

        auto iou_tok = queries.select(1, 1);        // [1, 256]
        auto mask_toks = queries.slice(1, 2, 6);    // [1, 4, 256]

        auto src = keys.transpose(1, 2).contiguous().view({1, 256, 64, 64});
        auto up = at::conv_transpose2d(src, up1_w, up1_b, {2, 2}) + emb.feat_s1;
        up = at::layer_norm(up.permute({0, 2, 3, 1}), {64}, up_ln_w, up_ln_b, 1e-6).permute({0, 3, 1, 2}).contiguous();
        up = at::gelu(up);
        up = at::gelu(at::conv_transpose2d(up, up2_w, up2_b, {2, 2}) + emb.feat_s0);  // [1, 32, 256, 256]

        std::vector<Tensor> h_list;
        h_list.reserve(4);
        for (int i = 0; i < 4; ++i) h_list.push_back(hyper[i](mask_toks.select(1, i)));
        auto hyper_in = at::stack(h_list, 1);  // [1, 4, 32]
        auto masks = at::matmul(hyper_in, up.view({1, 32, 256 * 256})).view({4, 256, 256}).to(at::kFloat);

        auto iou = at::sigmoid(iou_head(iou_tok).to(at::kFloat)).squeeze(0).to(at::kCPU);  // [4]
        const float *iou_p = iou.data_ptr<float>();
        // Multimask tokens are indices 1..3 (matches Sam2Model multimask_output=True)
        int best = 1;
        for (int i = 2; i < 4; ++i) {
            if (iou_p[i] > iou_p[best]) best = i;
        }

        auto best_logits = masks[best].unsqueeze(0).unsqueeze(0);  // [1, 1, 256, 256]
        auto full_logits = at::upsample_bilinear2d(best_logits, {img.height, img.width}, /*align_corners=*/false).squeeze(0).squeeze(0);
        // Smooth anti-aliased ramp around 0 logit (~1-2px edge AA) while staying crisp opaque inside
        auto alpha_u8 = full_logits.mul(0.8f).add(0.5f).clamp(0.f, 1.f).mul(255.f).round().to(at::kByte).to(at::kCPU).contiguous();
        const uint8_t *ap = alpha_u8.data_ptr<uint8_t>();
        const int64_t total = int64_t(img.width) * img.height;
        for (int64_t i = 0; i < total; ++i) img.rgba[i * 4 + 3] = ap[i];
        img.has_transparency = true;
    }
};
}  // namespace flito
