#pragma once

#include "engine.h"
#include <ATen/ATen.h>
#include <array>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace flito {
using at::Tensor;
using std::string;

inline auto gpu(at::ScalarType type = at::kBFloat16) {
    return at::TensorOptions().device(at::kCUDA).dtype(type);
}

// Streaming safetensors reader directly onto RX 9070 XT VRAM with pinned host staging buffer.
class Weights {
    std::map<string, Tensor> tensors;
    std::map<string, string> metadata;

public:
    Weights() = default;

    explicit Weights(const string &file, const Check &check, bool channels_last_4d = false) {
        std::ifstream stream(file, std::ios::binary);
        uint64_t length = 0;
        stream.read(reinterpret_cast<char *>(&length), 8);
        if (!stream || !length || length > 16 * 1024 * 1024)
            throw std::runtime_error("Invalid safetensors header: " + file);
        string header(length, 0);
        stream.read(header.data(), length);
        auto info = Json::parse(header);

        if (info.contains("__metadata__") && info["__metadata__"].is_object()) {
            for (auto &[k, v] : info["__metadata__"].items()) {
                if (v.is_string()) metadata[k] = v.get<string>();
            }
        }

        Tensor staging;
        int64_t staging_bytes = 0;
        for (auto &[name, t] : info.items()) {
            if (name == "__metadata__") continue;
            if (check) check();
            auto offsets = t.at("data_offsets").get<std::array<int64_t, 2>>();
            auto shape = t.at("shape").get<std::vector<int64_t>>();
            auto dtype = t.at("dtype").get<string>();
            at::ScalarType type;
            if (dtype == "BF16") type = at::kBFloat16;
            else if (dtype == "F16") type = at::kHalf;
            else if (dtype == "F32") type = at::kFloat;
            else if (dtype == "I64") type = at::kLong;
            else if (dtype == "I32") type = at::kInt;
            else throw std::runtime_error("Unsupported safetensors dtype " + dtype + " for " + name);

            int64_t nbytes = offsets[1] - offsets[0];
            if (offsets[0] < 0 || nbytes < 0)
                throw std::runtime_error("Invalid tensor offsets: " + name);

            if (nbytes > staging_bytes) {
                staging_bytes = std::max<int64_t>(nbytes, 32 * 1024 * 1024);
                staging = at::empty({staging_bytes}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
            }
            stream.seekg(8 + length + offsets[0]);
            if (nbytes > 0) {
                stream.read(static_cast<char *>(staging.data_ptr()), nbytes);
                if (!stream) throw std::runtime_error("Incomplete tensor read: " + name);
            }
            auto host_view = staging.narrow(0, 0, nbytes).view(type).view(shape);
            if (host_view.nbytes() != size_t(nbytes))
                throw std::runtime_error("Tensor size mismatch: " + name);
            auto value = host_view.to(at::TensorOptions().device(at::kCUDA).dtype(type));
            if (channels_last_4d && value.dim() == 4) {
                value = value.contiguous(at::MemoryFormat::ChannelsLast);
            }
            tensors.emplace(name, std::move(value));
        }
    }

    bool has(const string &key) const { return tensors.count(key) > 0; }
    const Tensor &operator[](const string &key) const { return tensors.at(key); }
    string meta(const string &key, const string &fallback = "") const {
        auto it = metadata.find(key);
        return it == metadata.end() ? fallback : it->second;
    }

    Tensor linear(const Tensor &x, const string &name) const {
        auto it_b = tensors.find(name + ".bias");
        if (it_b != tensors.end()) {
            return at::linear(x, tensors.at(name + ".weight"), it_b->second);
        }
        return at::linear(x, tensors.at(name + ".weight"));
    }

    Tensor layer_norm(const Tensor &x, const string &name, double eps = 1e-6) const {
        return at::layer_norm(x, {x.size(-1)}, tensors.at(name + ".weight"), tensors.at(name + ".bias"), eps);
    }

    Tensor rms_norm(const Tensor &x, const string &name, double eps = 1e-6) const {
        const auto &scale = tensors.at(name + ".scale");
        auto xc = x.contiguous();
        auto out = at::empty_like(xc);
        int64_t dim = xc.size(-1);
        int64_t rows = xc.numel() / dim;
        if (flito_rmsnorm_bf16(xc.data_ptr(), scale.data_ptr(), out.data_ptr(), int(rows), int(dim), float(eps)))
            throw std::runtime_error("gfx1201 RMSNorm kernel failed: " + name);
        return out;
    }
};

inline Tensor swiglu_bf16(const Tensor &x) {
    auto xc = x.contiguous();
    int64_t hidden = xc.size(-1) / 2;
    auto shape = xc.sizes().vec();
    shape.back() = hidden;
    auto out = at::empty(shape, xc.options());
    int64_t rows = xc.numel() / (2 * hidden);
    if (flito_swiglu_bf16(xc.data_ptr(), out.data_ptr(), int(rows), int(hidden)))
        throw std::runtime_error("gfx1201 SwiGLU kernel failed");
    return out;
}

inline void scaled_res_add_inplace(Tensor &x, const Tensor &y, const Tensor &scale) {
    auto yc = y.contiguous();
    int64_t dim = x.size(-1);
    int64_t rows = x.numel() / dim;
    if (flito_scaled_res_add_bf16(x.data_ptr(), yc.data_ptr(), scale.data_ptr(), int(rows), int(dim)))
        throw std::runtime_error("gfx1201 scaled_res_add kernel failed");
}

}  // namespace flito
