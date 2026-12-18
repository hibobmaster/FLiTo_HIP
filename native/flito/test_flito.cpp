#include "decoder.h"
#include <ATen/DeviceAccelerator.h>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace flito;

static void expect_close(const Tensor &a, const Tensor &b, float tol, const char *label) {
    float diff = (a.to(at::kFloat) - b.to(at::kFloat)).abs().max().item<float>();
    std::cout << "  [check] " << label << ": max_abs_diff = " << diff << " (tol " << tol << ")\n";
    if (!(diff <= tol)) throw std::runtime_error(std::string("Mismatch in ") + label);
}

static void test_cpu_preprocess_and_export() {
    std::cout << "[1/2] CPU preprocess + PLY/SPZ export tests...\n";
    ImageRGBA img;
    img.width = 640;
    img.height = 480;
    img.has_transparency = true;
    img.rgba.assign(size_t(img.width) * img.height * 4, 0);
    for (int y = 140; y < 340; ++y) {
        for (int x = 220; x < 420; ++x) {
            size_t o = (size_t(y) * img.width + x) * 4;
            img.rgba[o + 0] = 200;
            img.rgba[o + 1] = 100;
            img.rgba[o + 2] = 50;
            img.rgba[o + 3] = 255;
        }
    }
    auto prep = preprocess_to_518(img, true, 0.8f);
    if (prep.premultiplied_rgb.size() != 518 * 518 * 3 || prep.alpha.size() != 518 * 518)
        throw std::runtime_error("Unexpected 518 preprocessed dimensions");
    float center_a = prep.alpha[259 * 518 + 259];
    float corner_a = prep.alpha[0];
    if (center_a < 0.99f || corner_a > 0.01f)
        throw std::runtime_error("Crop-and-pad center/corner alpha mismatch");

    // Verify PLY & SPZ v3 serialization
    std::vector<float> verts(128 * 62, 0.f);
    for (int i = 0; i < 128; ++i) {
        verts[i * 62 + 0] = -0.5f + i * 0.008f;
        verts[i * 62 + 54] = 2.0f;
        verts[i * 62 + 55] = -5.0f;
        verts[i * 62 + 56] = -5.0f;
        verts[i * 62 + 57] = -5.0f;
        verts[i * 62 + 58] = 1.0f;
    }
    auto tmp = fs::temp_directory_path() / "flito_unit_test";
    fs::create_directories(tmp);
    save_ply_gaussians(verts.data(), 128, tmp / "t.ply");
    save_spz_v3_gaussians(verts.data(), 128, true, tmp / "t.spz");
    if (fs::file_size(tmp / "t.ply") <= 128 * 62 * 4 || fs::file_size(tmp / "t.spz") < 32)
        throw std::runtime_error("PLY/SPZ file size invalid");
    fs::remove_all(tmp);

    // Verify subject selection: two disconnected blobs -> positive click keeps only clicked blob
    {
        ImageRGBA two;
        two.width = 200;
        two.height = 100;
        two.has_transparency = true;
        two.rgba.assign(size_t(two.width) * two.height * 4, 0);
        // Blob A (left: lightbulb) x=10..50, y=10..50
        for (int y = 10; y < 50; ++y)
            for (int x = 10; x < 50; ++x)
                two.rgba[(y * two.width + x) * 4 + 3] = 255;
        // Blob B (right: character) x=110..180, y=20..90
        for (int y = 20; y < 90; ++y)
            for (int x = 110; x < 180; ++x)
                two.rgba[(y * two.width + x) * 4 + 3] = 255;

        SubjectSelection sel;
        sel.active = true;
        sel.mode = "smart";
        sel.points.push_back({0.75f, 0.55f, 1});  // clicks inside Blob B
        auto stats = apply_subject_selection_mask(two, sel, false);
        if (two.rgba[(30 * two.width + 30) * 4 + 3] != 0)
            throw std::runtime_error("Subject selection failed to discard unclicked distractor blob");
        if (two.rgba[(55 * two.width + 145) * 4 + 3] < 250)
            throw std::runtime_error("Subject selection lost clicked subject blob");
        if (stats.bbox_x0 < 105 || stats.bbox_x1 > 185)
            throw std::runtime_error("Subject selection bbox unexpected");
    }
    std::cout << "  CPU tests passed.\n";
}

static void test_gpu_kernels() {
    std::cout << "[2/2] RX 9070 XT (gfx1201) HIP kernel tests...\n";
    c10::InferenceMode guard;
    at::manual_seed(1234);

    // 1. RMSNorm
    {
        auto x = at::randn({128, 1536}, gpu(at::kBFloat16));
        auto s = at::randn({1536}, gpu(at::kBFloat16));
        auto out = at::empty_like(x);
        if (flito_rmsnorm_bf16(x.data_ptr(), s.data_ptr(), out.data_ptr(), 128, 1536, 1e-6f))
            throw std::runtime_error("rmsnorm failed");
        auto xf = x.to(at::kFloat);
        auto ref = (xf * at::rsqrt(xf.pow(2).mean(-1, true) + 1e-6f) * s.to(at::kFloat)).to(at::kBFloat16);
        expect_close(out, ref, 2e-2f, "rmsnorm_bf16(1536)");
    }

    // 2. Fused QK-RMSNorm + split + transpose
    {
        int N = 97, H = 24, Dh = 64, D = H * Dh;
        auto qkv = at::randn({N, 3 * D}, gpu(at::kBFloat16));
        auto qs = at::randn({D}, gpu(at::kBFloat16));
        auto ks = at::randn({D}, gpu(at::kBFloat16));
        auto q = at::empty({H, N, Dh}, gpu());
        auto k = at::empty({H, N, Dh}, gpu());
        auto v = at::empty({H, N, Dh}, gpu());
        if (flito_qkv_rmsnorm_split_bf16(qkv.data_ptr(), qs.data_ptr(), ks.data_ptr(),
                                         q.data_ptr(), k.data_ptr(), v.data_ptr(), N, H, Dh, 1e-8f))
            throw std::runtime_error("qkv split failed");
        auto parts = qkv.chunk(3, -1);
        auto norm_f = [&](Tensor t, Tensor sc) {
            auto tf = t.to(at::kFloat);
            return (tf * at::rsqrt(tf.pow(2).mean(-1, true) + 1e-8f) * sc.to(at::kFloat))
                .to(at::kBFloat16)
                .view({N, H, Dh})
                .transpose(0, 1);
        };
        expect_close(q, norm_f(parts[0], qs), 2e-2f, "qkv_split Q");
        expect_close(k, norm_f(parts[1], ks), 2e-2f, "qkv_split K");
        expect_close(v, parts[2].view({N, H, Dh}).transpose(0, 1), 1e-3f, "qkv_split V");
    }

    // 2b. Batched QK-RMSNorm + split + transpose (Teacher FM CFG B=2, 16 heads x 72)
    {
        int B = 2, N = 83, H = 16, Dh = 72, D = H * Dh;
        auto qkv = at::randn({B, N, 3 * D}, gpu(at::kBFloat16));
        auto qs = at::randn({D}, gpu(at::kBFloat16));
        auto ks = at::randn({D}, gpu(at::kBFloat16));
        auto q = at::empty({B, H, N, Dh}, gpu());
        auto k = at::empty({B, H, N, Dh}, gpu());
        auto v = at::empty({B, H, N, Dh}, gpu());
        if (flito_batched_qkv_rmsnorm_split_bf16(qkv.data_ptr(), qs.data_ptr(), ks.data_ptr(),
                                                 q.data_ptr(), k.data_ptr(), v.data_ptr(), B, N, H, Dh, 1e-8f))
            throw std::runtime_error("batched qkv split failed");
        auto parts = qkv.chunk(3, -1);
        auto norm_f = [&](Tensor t, Tensor sc) {
            auto tf = t.to(at::kFloat);
            return (tf * at::rsqrt(tf.pow(2).mean(-1, true) + 1e-8f) * sc.to(at::kFloat))
                .to(at::kBFloat16)
                .view({B, N, H, Dh})
                .transpose(1, 2);
        };
        expect_close(q, norm_f(parts[0], qs), 2e-2f, "batched_qkv_split Q");
        expect_close(k, norm_f(parts[1], ks), 2e-2f, "batched_qkv_split K");
        expect_close(v, parts[2].view({B, N, H, Dh}).transpose(1, 2), 1e-3f, "batched_qkv_split V");
    }

    // 2c. Single-read AdaLN LayerNorm + PixArt modulate (both out-of-place and in-place x_norm_out)
    {
        int rows = 128, D = 1152;
        auto x = at::randn({rows, D}, gpu(at::kBFloat16));
        auto shift = at::randn({D}, gpu(at::kBFloat16));
        auto scale = at::randn({D}, gpu(at::kBFloat16));
        auto out = at::empty_like(x);
        auto x_copy = x.clone();
        if (flito_adaln_modulate_bf16(x_copy.data_ptr(), shift.data_ptr(), scale.data_ptr(),
                                      out.data_ptr(), x_copy.data_ptr(), rows, D, 1e-6f))
            throw std::runtime_error("adaln_modulate failed");
        auto xf = x.to(at::kFloat);
        auto ref_norm = at::layer_norm(xf, {D}, c10::nullopt, c10::nullopt, 1e-6);
        auto ref_mod = (ref_norm * (1.f + scale.to(at::kFloat)) + shift.to(at::kFloat)).to(at::kBFloat16);
        expect_close(x_copy, ref_norm.to(at::kBFloat16), 2e-2f, "adaln_modulate in-place norm2");
        expect_close(out, ref_mod, 3e-2f, "adaln_modulate modulated out");
    }

    // 3. Fused SwiGLU
    {
        auto inp = at::randn({64, 6144}, gpu(at::kBFloat16));
        auto out = swiglu_bf16(inp);
        auto parts = inp.to(at::kFloat).chunk(2, -1);
        auto ref = (at::silu(parts[0]) * parts[1]).to(at::kBFloat16);
        expect_close(out, ref, 3e-2f, "swiglu_bf16(3072)");
    }

    // 4. Scaled residual add
    {
        auto x = at::randn({64, 1536}, gpu(at::kBFloat16));
        auto y = at::randn({64, 1536}, gpu(at::kBFloat16));
        auto s = at::randn({1536}, gpu(at::kBFloat16));
        auto ref = (x.to(at::kFloat) + y.to(at::kFloat) * s.to(at::kFloat)).to(at::kBFloat16);
        scaled_res_add_inplace(x, y, s);
        expect_close(x, ref, 3e-2f, "scaled_res_add_bf16");
    }

    // 5. Bucketed voxel pack / unpad roundtrip
    {
        int N = 300, H = 8, Dh = 64;
        auto coords = (at::rand({N, 3}, at::kFloat) * 2.f - 1.f).contiguous();
        VoxelPlan plan = VoxelPlan::build(coords.data_ptr<float>(), N, 0.25f, 0.125f);
        auto q = at::randn({H, N, Dh}, gpu());
        auto k = at::randn({H, N, Dh}, gpu());
        auto v = at::randn({H, N, Dh}, gpu());
        auto out = at::zeros({N, H * Dh}, gpu());
        for (const auto &vb : plan.buckets) {
            auto pq = at::zeros({vb.num_cells, H, vb.max_len, Dh}, gpu());
            auto pk = at::zeros({vb.num_cells, H, vb.max_len, Dh}, gpu());
            auto pv = at::zeros({vb.num_cells, H, vb.max_len, Dh}, gpu());
            if (flito_voxel_pack_qkv_bf16(q.data_ptr(), k.data_ptr(), v.data_ptr(),
                                          vb.src_idx.data_ptr<int32_t>(), vb.dst_cell.data_ptr<int32_t>(),
                                          vb.dst_pos.data_ptr<int32_t>(),
                                          pq.data_ptr(), pk.data_ptr(), pv.data_ptr(),
                                          vb.count, N, H, vb.max_len, Dh))
                throw std::runtime_error("voxel pack failed");
            if (flito_voxel_unpad_bf16(pq.data_ptr(), vb.src_idx.data_ptr<int32_t>(),
                                       vb.dst_cell.data_ptr<int32_t>(), vb.dst_pos.data_ptr<int32_t>(),
                                       out.data_ptr(), vb.count, H, vb.max_len, Dh))
                throw std::runtime_error("voxel unpad failed");
        }
        auto ref = q.transpose(0, 1).reshape({N, H * Dh});
        expect_close(out, ref, 1e-4f, "voxel_pack_unpad_roundtrip");
    }

    // 6. decode_gs_ply
    {
        int M = 4, K = 64;
        auto sh = at::zeros({M, K * 10}, gpu(at::kBFloat16));
        auto co = at::zeros({M, K * 49}, gpu(at::kBFloat16));
        auto vc = at::tensor(std::vector<float>{0.1f, -0.2f, 0.3f, 0.f, 0.f, 0.f, -0.5f, 0.5f, 0.f, 0.2f, 0.2f, 0.2f},
                             gpu(at::kFloat)).view({4, 3}).contiguous();
        auto ply = at::empty({M * K, 62}, gpu(at::kFloat));
        auto pxyz = at::empty({M * K, 3}, gpu(at::kFloat));
        auto prgb = at::empty({M * K, 3}, gpu(at::kFloat));
        auto pa = at::empty({M * K}, gpu(at::kFloat));
        auto pr = at::empty({M * K}, gpu(at::kFloat));
        if (flito_decode_gs_ply(sh.data_ptr(), co.data_ptr(), vc.data_ptr<float>(),
                                ply.data_ptr<float>(), pxyz.data_ptr<float>(), prgb.data_ptr<float>(),
                                pa.data_ptr<float>(), pr.data_ptr<float>(),
                                M, K, 0.05f, 0.01f, 0.001f, 0.1f))
            throw std::runtime_error("decode_gs_ply failed");
        auto ply_cpu = ply.cpu();
        if (std::abs(ply_cpu[0][0].item<float>() - 0.1f) > 1e-4f)
            throw std::runtime_error("decode_gs_ply xyz center mismatch");
        if (std::abs(ply_cpu[0][54].item<float>() - 0.1f) > 1e-4f)
            throw std::runtime_error("decode_gs_ply opacity_bias mismatch");
        float expected_log_s = std::log(std::sqrt(0.005f * 0.005f + 0.001f * 0.001f));
        if (std::abs(ply_cpu[0][55].item<float>() - expected_log_s) > 1e-3f)
            throw std::runtime_error("decode_gs_ply log_scale mismatch");
        std::cout << "  [check] decode_gs_ply: exact match\n";
    }

    at::accelerator::synchronizeDevice(0);
    std::cout << "  All RX 9070 XT HIP kernel tests passed!\n";
}

int main(int argc, char **argv) {
    bool run_gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--gpu") run_gpu = true;
    }
    test_cpu_preprocess_and_export();
    if (run_gpu) test_gpu_kernels();
    return 0;
}
