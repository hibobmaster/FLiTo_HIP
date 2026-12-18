#pragma once

#include "weights.h"
#include <algorithm>
#include <vector>

namespace flito {

// Native C++ HIP implementation of BRIA RMBG-1.4 (IS-Net) with load-time Conv+BN fusion.
class BgRemover : public Weights {
    Tensor rebn(const Tensor &x, const string &name, int64_t dilation = 1) const {
        auto y = at::conv2d(x, (*this)[name + ".weight"], (*this)[name + ".bias"],
                            {1, 1}, {dilation, dilation}, {dilation, dilation});
        return at::relu_(y);
    }

    static Tensor pool2(const Tensor &x) {
        return at::max_pool2d(x, {2, 2}, {2, 2}, {0, 0}, {1, 1}, /*ceil_mode=*/true);
    }

    static Tensor up_like(const Tensor &src, const Tensor &tar) {
        return at::upsample_bilinear2d(src, {tar.size(2), tar.size(3)}, /*align_corners=*/false);
    }

    Tensor rsu(const Tensor &x, const string &name, int depth) const {
        auto hxin = rebn(x, name + ".rebnconvin");
        std::vector<Tensor> enc(depth);
        enc[0] = rebn(hxin, name + ".rebnconv1");
        for (int i = 1; i < depth - 1; ++i) {
            enc[i] = rebn(pool2(enc[i - 1]), name + ".rebnconv" + std::to_string(i + 1));
        }
        auto bot = rebn(enc[depth - 2], name + ".rebnconv" + std::to_string(depth), 2);
        auto hd = rebn(at::cat({bot, enc[depth - 2]}, 1), name + ".rebnconv" + std::to_string(depth - 1) + "d");
        for (int i = depth - 2; i >= 1; --i) {
            auto up = up_like(hd, enc[i - 1]);
            hd = rebn(at::cat({up, enc[i - 1]}, 1), name + ".rebnconv" + std::to_string(i) + "d");
        }
        return hd + hxin;
    }

    Tensor rsu4f(const Tensor &x, const string &name) const {
        auto hxin = rebn(x, name + ".rebnconvin");
        auto hx1 = rebn(hxin, name + ".rebnconv1", 1);
        auto hx2 = rebn(hx1, name + ".rebnconv2", 2);
        auto hx3 = rebn(hx2, name + ".rebnconv3", 4);
        auto hx4 = rebn(hx3, name + ".rebnconv4", 8);
        auto hx3d = rebn(at::cat({hx4, hx3}, 1), name + ".rebnconv3d", 4);
        auto hx2d = rebn(at::cat({hx3d, hx2}, 1), name + ".rebnconv2d", 2);
        auto hx1d = rebn(at::cat({hx2d, hx1}, 1), name + ".rebnconv1d", 1);
        return hx1d + hxin;
    }

public:
    explicit BgRemover(const string &file, const Check &check) : Weights(file, check, /*channels_last_4d=*/true) {}

    // Computes foreground alpha mask and writes it in-place into img.rgba[..., 3].
    void remove_background(ImageRGBA &img, const Check &check) const {
        const int w = img.width, h = img.height;
        auto raw = at::from_blob(img.rgba.data(), {h, w, 4}, at::kByte)
                       .narrow(2, 0, 3)
                       .to(at::TensorOptions().device(at::kCUDA).dtype(at::kFloat))
                       .permute({2, 0, 1})
                       .unsqueeze(0);  // (1, 3, h, w) in [0, 255]
        auto inp = at::upsample_bilinear2d(raw, {1024, 1024}, false);
        inp = (inp * (1.f / 255.f) - 0.5f).to(at::kHalf).contiguous(at::MemoryFormat::ChannelsLast);

        if (check) check();
        auto hxin = at::conv2d(inp, (*this)["conv_in.weight"], (*this)["conv_in.bias"], {2, 2}, {1, 1});
        auto hx1 = rsu(hxin, "stage1", 7);
        auto hx2 = rsu(pool2(hx1), "stage2", 6);
        auto hx3 = rsu(pool2(hx2), "stage3", 5);
        auto hx4 = rsu(pool2(hx3), "stage4", 4);
        auto hx5 = rsu4f(pool2(hx4), "stage5");
        auto hx6 = rsu4f(pool2(hx5), "stage6");

        if (check) check();
        auto hx5d = rsu4f(at::cat({up_like(hx6, hx5), hx5}, 1), "stage5d");
        auto hx4d = rsu(at::cat({up_like(hx5d, hx4), hx4}, 1), "stage4d", 4);
        auto hx3d = rsu(at::cat({up_like(hx4d, hx3), hx3}, 1), "stage3d", 5);
        auto hx2d = rsu(at::cat({up_like(hx3d, hx2), hx2}, 1), "stage2d", 6);
        auto hx1d = rsu(at::cat({up_like(hx2d, hx1), hx1}, 1), "stage1d", 7);

        auto d1 = at::conv2d(hx1d, (*this)["side1.weight"], (*this)["side1.bias"], {1, 1}, {1, 1});
        auto mask = at::sigmoid(up_like(d1.to(at::kFloat), inp));
        mask = at::upsample_bilinear2d(mask, {h, w}, false).squeeze(0).squeeze(0);  // (h, w) float32
        auto mn = mask.min().item<float>();
        auto mx = mask.max().item<float>();
        if (mx - mn > 1e-6f) mask = (mask - mn) / (mx - mn);
        auto u8 = (mask.clamp(0.f, 1.f) * 255.f).round().to(at::kByte).cpu().contiguous();
        const uint8_t *src = u8.data_ptr<uint8_t>();
        for (int64_t i = 0; i < int64_t(w) * h; ++i) {
            img.rgba[i * 4 + 3] = src[i];
        }
        img.has_transparency = true;
    }
};

}  // namespace flito
