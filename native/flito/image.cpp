#include "engine.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <webp/decode.h>
#include <zlib.h>
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace flito {

ImageRGBA read_image_rgba(const fs::path &path) {
    int w = 0, h = 0, channels = 0;
    bool webp = path.extension() == ".webp";
    uint8_t *pixels = nullptr;
    if (webp) {
        std::ifstream f(path, std::ios::binary);
        std::vector<uint8_t> data(std::istreambuf_iterator<char>(f), {});
        pixels = WebPDecodeRGBA(data.data(), data.size(), &w, &h);
    } else {
        pixels = stbi_load(path.c_str(), &w, &h, &channels, 4);
    }
    std::unique_ptr<void, void (*)(void *)> holder(pixels, webp ? WebPFree : stbi_image_free);
    if (!pixels || w < 1 || h < 1 || int64_t(w) * h > 20 * 1024 * 1024)
        throw std::runtime_error("参考图片无效或尺寸超限。");
    ImageRGBA out;
    out.width = w;
    out.height = h;
    out.rgba.assign(pixels, pixels + int64_t(w) * h * 4);
    int64_t transparent_count = 0;
    const int64_t total_px = int64_t(w) * h;
    for (int64_t i = 0; i < total_px; ++i) {
        if (out.rgba[i * 4 + 3] < 250) ++transparent_count;
    }
    out.has_transparency = transparent_count * 200 > total_px;  // > 0.5% transparent pixels
    return out;
}

namespace {
// Alpha-weighted area downsampling (matches OpenCV INTER_AREA used in fastapi_flito_demo.py:_resize_square).
void area_resize(const float *src, int sw, int sh, int channels, float *dst, int dw, int dh) {
    const double scale_x = double(sw) / double(dw);
    const double scale_y = double(sh) / double(dh);
    for (int y = 0; y < dh; ++y) {
        double y0 = y * scale_y;
        double y1 = (y + 1) * scale_y;
        int iy0 = std::max(0, int(std::floor(y0)));
        int iy1 = std::min(sh, int(std::ceil(y1)));
        for (int x = 0; x < dw; ++x) {
            double x0 = x * scale_x;
            double x1 = (x + 1) * scale_x;
            int ix0 = std::max(0, int(std::floor(x0)));
            int ix1 = std::min(sw, int(std::ceil(x1)));
            double wsum = 0.0;
            double acc[4] = {0.0, 0.0, 0.0, 0.0};
            for (int sy = iy0; sy < iy1; ++sy) {
                double wy = std::min(y1, double(sy + 1)) - std::max(y0, double(sy));
                if (wy <= 0.0) continue;
                for (int sx = ix0; sx < ix1; ++sx) {
                    double wx = std::min(x1, double(sx + 1)) - std::max(x0, double(sx));
                    if (wx <= 0.0) continue;
                    double w = wx * wy;
                    wsum += w;
                    const float *p = src + (int64_t(sy) * sw + sx) * channels;
                    for (int c = 0; c < channels; ++c) acc[c] += w * p[c];
                }
            }
            float *d = dst + (int64_t(y) * dw + x) * channels;
            double inv = wsum > 0.0 ? 1.0 / wsum : 0.0;
            for (int c = 0; c < channels; ++c) d[c] = float(acc[c] * inv);
        }
    }
}
}  // namespace

Preprocessed518 preprocess_to_518(const ImageRGBA &img, bool crop, float fill_ratio, bool center_on_subject) {
    const int w = img.width, h = img.height;
    int crop_x1 = 0, crop_y1 = 0, crop_x2 = w, crop_y2 = h;
    int pad_left = 0, pad_right = 0, pad_top = 0, pad_bottom = 0;

    if (crop) {
        // Matches st_paper_utils.determine_crop_and_pad(keep_optical_axis=True, th_alpha=0.8),
        // or centers tightly on selected subject bbox when center_on_subject is true.
        int x_min = w, x_max = -1, y_min = h, y_max = -1;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                if (img.rgba[(int64_t(y) * w + x) * 4 + 3] > 204) {  // 0.8 * 255 = 204
                    if (x < x_min) x_min = x;
                    if (x > x_max) x_max = x;
                    if (y < y_min) y_min = y;
                    if (y > y_max) y_max = y;
                }
            }
        }
        if (x_max >= x_min && y_max >= y_min) {
            double cx = center_on_subject ? (x_min + x_max) * 0.5 : w * 0.5;
            double cy = center_on_subject ? (y_min + y_max) * 0.5 : h * 0.5;
            double half = std::max({std::abs(x_max - cx), std::abs(x_min - cx),
                                    std::abs(y_max - cy), std::abs(y_min - cy)});
            double bbox_size = std::max(2.0, half * 2.0);
            int crop_size = std::max(1, int(bbox_size / std::clamp(double(fill_ratio), 0.5, 0.95)));
            double pad_size = crop_size - bbox_size;
            int raw_x1 = int(cx - bbox_size * 0.5 - pad_size * 0.5);
            int raw_y1 = int(cy - bbox_size * 0.5 - pad_size * 0.5);
            int raw_x2 = raw_x1 + crop_size;
            int raw_y2 = raw_y1 + crop_size;
            pad_left = std::max(0, -raw_x1);
            pad_top = std::max(0, -raw_y1);
            pad_right = std::max(0, raw_x2 - w);
            pad_bottom = std::max(0, raw_y2 - h);
            crop_x1 = std::max(0, raw_x1);
            crop_y1 = std::max(0, raw_y1);
            crop_x2 = std::min(w, raw_x2);
            crop_y2 = std::min(h, raw_y2);
        } else {
            // Fallback: pad to square
            int side = std::max(w, h);
            pad_top = (side - h) / 2;
            pad_bottom = side - h - pad_top;
            pad_left = (side - w) / 2;
            pad_right = side - w - pad_left;
        }
    } else {
        int side = std::max(w, h);
        pad_top = (side - h) / 2;
        pad_bottom = side - h - pad_top;
        pad_left = (side - w) / 2;
        pad_right = side - w - pad_left;
    }

    int cw = (crop_x2 - crop_x1) + pad_left + pad_right;
    int ch = (crop_y2 - crop_y1) + pad_top + pad_bottom;
    std::vector<float> sq_pm(int64_t(cw) * ch * 3, 0.f);
    std::vector<float> sq_a(int64_t(cw) * ch, 0.f);
    for (int y = crop_y1; y < crop_y2; ++y) {
        int dy = (y - crop_y1) + pad_top;
        for (int x = crop_x1; x < crop_x2; ++x) {
            int dx = (x - crop_x1) + pad_left;
            const uint8_t *p = img.rgba.data() + (int64_t(y) * w + x) * 4;
            float a = p[3] * (1.f / 255.f);
            int64_t dst_i = int64_t(dy) * cw + dx;
            sq_a[dst_i] = a;
            sq_pm[dst_i * 3 + 0] = (p[0] * (1.f / 255.f)) * a;
            sq_pm[dst_i * 3 + 1] = (p[1] * (1.f / 255.f)) * a;
            sq_pm[dst_i * 3 + 2] = (p[2] * (1.f / 255.f)) * a;
        }
    }

    constexpr int R = 518;
    Preprocessed518 out;
    out.crop_x1 = crop_x1;
    out.crop_y1 = crop_y1;
    out.crop_x2 = crop_x2;
    out.crop_y2 = crop_y2;
    out.premultiplied_rgb.resize(R * R * 3);
    out.alpha.resize(R * R);
    area_resize(sq_pm.data(), cw, ch, 3, out.premultiplied_rgb.data(), R, R);
    area_resize(sq_a.data(), cw, ch, 1, out.alpha.data(), R, R);

    // Match _resize_square unpremultiply-clamp-repremultiply step
    for (int i = 0; i < R * R; ++i) {
        float a = std::clamp(out.alpha[i], 0.f, 1.f);
        out.alpha[i] = a;
        if (a < 1.f / 255.f) {
            out.premultiplied_rgb[i * 3 + 0] = 0.f;
            out.premultiplied_rgb[i * 3 + 1] = 0.f;
            out.premultiplied_rgb[i * 3 + 2] = 0.f;
        } else {
            for (int c = 0; c < 3; ++c) {
                float straight = std::clamp(out.premultiplied_rgb[i * 3 + c] / a, 0.f, 1.f);
                out.premultiplied_rgb[i * 3 + c] = straight * a;
            }
        }
    }
    return out;
}

void save_png_rgba(const uint8_t *rgba, int width, int height, const fs::path &path) {
    stbi_write_png_compression_level = 4;
    auto tmp = path.string() + ".pending";
    if (!stbi_write_png(tmp.c_str(), width, height, 4, rgba, width * 4))
        throw std::runtime_error("写入 PNG 图像失败。");
    fs::rename(tmp, path);
}

namespace {
void box_blur_1d_h(const float *src, float *dst, int w, int h, int r) {
    if (r <= 0) {
        std::memcpy(dst, src, size_t(w) * h * sizeof(float));
        return;
    }
    const float inv = 1.f / float(2 * r + 1);
    for (int y = 0; y < h; ++y) {
        const float *row = src + int64_t(y) * w;
        float *out = dst + int64_t(y) * w;
        float acc = row[0] * float(r + 1);
        for (int x = 1; x <= r; ++x) acc += row[std::min(x, w - 1)];
        for (int x = 0; x < w; ++x) {
            out[x] = acc * inv;
            int add_x = std::min(x + r + 1, w - 1);
            int sub_x = std::max(x - r, 0);
            acc += row[add_x] - row[sub_x];
        }
    }
}

void box_blur_1d_v(const float *src, float *dst, int w, int h, int r) {
    if (r <= 0) {
        std::memcpy(dst, src, size_t(w) * h * sizeof(float));
        return;
    }
    const float inv = 1.f / float(2 * r + 1);
    std::vector<float> col_sum(w, 0.f);
    for (int x = 0; x < w; ++x) col_sum[x] = src[x] * float(r + 1);
    for (int y = 1; y <= r; ++y) {
        const float *row = src + int64_t(std::min(y, h - 1)) * w;
        for (int x = 0; x < w; ++x) col_sum[x] += row[x];
    }
    for (int y = 0; y < h; ++y) {
        float *out = dst + int64_t(y) * w;
        for (int x = 0; x < w; ++x) out[x] = col_sum[x] * inv;
        const float *add_row = src + int64_t(std::min(y + r + 1, h - 1)) * w;
        const float *sub_row = src + int64_t(std::max(y - r, 0)) * w;
        for (int x = 0; x < w; ++x) col_sum[x] += add_row[x] - sub_row[x];
    }
}

void blur_mask_inplace(std::vector<float> &mask, int w, int h, int radius) {
    if (radius <= 0) return;
    std::vector<float> tmp(mask.size());
    box_blur_1d_h(mask.data(), tmp.data(), w, h, radius);
    box_blur_1d_v(tmp.data(), mask.data(), w, h, radius);
}

void dilate_binary_inplace(std::vector<uint8_t> &bin, int w, int h, int r) {
    if (r <= 0) return;
    std::vector<uint8_t> tmp(bin.size(), 0);
    for (int y = 0; y < h; ++y) {
        const uint8_t *row = bin.data() + int64_t(y) * w;
        uint8_t *out = tmp.data() + int64_t(y) * w;
        int count = 0;
        for (int x = 0; x <= std::min(r, w - 1); ++x) count += row[x] ? 1 : 0;
        for (int x = 0; x < w; ++x) {
            out[x] = count > 0 ? 1 : 0;
            if (x + r + 1 < w) count += row[x + r + 1] ? 1 : 0;
            if (x - r >= 0) count -= row[x - r] ? 1 : 0;
        }
    }
    std::vector<int> col_cnt(w, 0);
    for (int y = 0; y <= std::min(r, h - 1); ++y) {
        const uint8_t *row = tmp.data() + int64_t(y) * w;
        for (int x = 0; x < w; ++x) col_cnt[x] += row[x] ? 1 : 0;
    }
    for (int y = 0; y < h; ++y) {
        uint8_t *out = bin.data() + int64_t(y) * w;
        for (int x = 0; x < w; ++x) out[x] = col_cnt[x] > 0 ? 1 : 0;
        if (y + r + 1 < h) {
            const uint8_t *add_row = tmp.data() + int64_t(y + r + 1) * w;
            for (int x = 0; x < w; ++x) col_cnt[x] += add_row[x] ? 1 : 0;
        }
        if (y - r >= 0) {
            const uint8_t *sub_row = tmp.data() + int64_t(y - r) * w;
            for (int x = 0; x < w; ++x) col_cnt[x] -= sub_row[x] ? 1 : 0;
        }
    }
}

void paint_capsule(std::vector<uint8_t> &canvas, int w, int h, float x0, float y0, float x1, float y1,
                   float radius, uint8_t val) {
    float r2 = radius * radius;
    int ix0 = std::max(0, int(std::floor(std::min(x0, x1) - radius)));
    int ix1 = std::min(w - 1, int(std::ceil(std::max(x0, x1) + radius)));
    int iy0 = std::max(0, int(std::floor(std::min(y0, y1) - radius)));
    int iy1 = std::min(h - 1, int(std::ceil(std::max(y0, y1) + radius)));
    float dx = x1 - x0, dy = y1 - y0;
    float len2 = dx * dx + dy * dy;
    for (int y = iy0; y <= iy1; ++y) {
        uint8_t *row = canvas.data() + int64_t(y) * w;
        for (int x = ix0; x <= ix1; ++x) {
            float px = float(x) - x0;
            float py = float(y) - y0;
            float t = len2 > 1e-6f ? std::clamp((px * dx + py * dy) / len2, 0.f, 1.f) : 0.f;
            float qx = px - t * dx;
            float qy = py - t * dy;
            if (qx * qx + qy * qy <= r2) row[x] = val;
        }
    }
}
}  // namespace

SubjectSelection parse_subject_selection(const Json &j) {
    SubjectSelection sel;
    if (!j.is_object() || j.empty()) return sel;
    sel.active = true;
    sel.mode = j.value("mode", std::string("smart"));
    sel.feather = std::clamp(j.value("feather", 2), 0, 16);
    if (j.contains("box") && j["box"].is_array() && j["box"].size() == 4) {
        sel.has_box = true;
        for (int i = 0; i < 4; ++i) sel.box[i] = std::clamp(j["box"][i].get<float>(), 0.f, 1.f);
    }
    if (j.contains("points") && j["points"].is_array()) {
        for (const auto &pt : j["points"]) {
            if (pt.is_array() && (pt.size() == 2 || pt.size() == 3)) {
                SubjectPoint sp;
                sp.x = std::clamp(pt[0].get<float>(), 0.f, 1.f);
                sp.y = std::clamp(pt[1].get<float>(), 0.f, 1.f);
                sp.label = (pt.size() == 3) ? (pt[2].get<int>() ? 1 : 0) : 1;
                sel.points.push_back(sp);
            }
        }
    }
    if (j.contains("strokes") && j["strokes"].is_array()) {
        for (const auto &st : j["strokes"]) {
            if (!st.is_object()) continue;
            SubjectStroke s;
            s.size = std::clamp(st.value("size", 0.05f), 0.004f, 0.5f);
            s.erase = st.value("erase", false);
            if (st.contains("points") && st["points"].is_array()) {
                for (const auto &pt : st["points"]) {
                    if (pt.is_array() && pt.size() == 2) {
                        s.points.emplace_back(
                            std::clamp(pt[0].get<float>(), 0.f, 1.f),
                            std::clamp(pt[1].get<float>(), 0.f, 1.f));
                    }
                }
            }
            if (!s.points.empty()) sel.strokes.push_back(std::move(s));
        }
    }
    return sel;
}

ImageRGBA crop_image_roi(const ImageRGBA &img, int x0, int y0, int x1, int y1) {
    x0 = std::clamp(x0, 0, img.width - 1);
    y0 = std::clamp(y0, 0, img.height - 1);
    x1 = std::clamp(x1, x0 + 1, img.width);
    y1 = std::clamp(y1, y0 + 1, img.height);
    ImageRGBA out;
    out.width = x1 - x0;
    out.height = y1 - y0;
    out.has_transparency = img.has_transparency;
    out.rgba.resize(size_t(out.width) * out.height * 4);
    for (int y = 0; y < out.height; ++y) {
        std::memcpy(
            out.rgba.data() + size_t(y) * out.width * 4,
            img.rgba.data() + (size_t(y0 + y) * img.width + x0) * 4,
            size_t(out.width) * 4);
    }
    return out;
}

SelectionStats compute_alpha_stats(const ImageRGBA &img) {
    const int w = img.width, h = img.height;
    SelectionStats stats;
    stats.total_pixels = int64_t(w) * h;
    stats.bbox_x0 = w;
    stats.bbox_y0 = h;
    stats.bbox_x1 = -1;
    stats.bbox_y1 = -1;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (img.rgba[(int64_t(y) * w + x) * 4 + 3] > 25) {
                ++stats.foreground_pixels;
                if (x < stats.bbox_x0) stats.bbox_x0 = x;
                if (x > stats.bbox_x1) stats.bbox_x1 = x;
                if (y < stats.bbox_y0) stats.bbox_y0 = y;
                if (y > stats.bbox_y1) stats.bbox_y1 = y;
            }
        }
    }
    if (stats.foreground_pixels == 0) {
        stats.bbox_x0 = stats.bbox_y0 = stats.bbox_x1 = stats.bbox_y1 = 0;
    }
    return stats;
}

SelectionStats apply_subject_selection_mask(ImageRGBA &img, const SubjectSelection &sel, bool used_sam2) {
    const int w = img.width, h = img.height;
    const int64_t total = int64_t(w) * h;

    // 1. Rasterize keep/exclude strokes in drawing order into tri-state map (0=neutral, 1=keep, 2=exclude)
    std::vector<uint8_t> stroke_state(total, 0);
    const float min_dim = float(std::min(w, h));
    for (const auto &s : sel.strokes) {
        const float r = std::max(1.f, 0.5f * s.size * min_dim);
        const uint8_t val = s.erase ? 2 : 1;
        if (s.points.size() == 1) {
            float x0 = s.points[0].first * float(w - 1);
            float y0 = s.points[0].second * float(h - 1);
            paint_capsule(stroke_state, w, h, x0, y0, x0, y0, r, val);
        } else {
            for (size_t i = 1; i < s.points.size(); ++i) {
                float x0 = s.points[i - 1].first * float(w - 1);
                float y0 = s.points[i - 1].second * float(h - 1);
                float x1 = s.points[i].first * float(w - 1);
                float y1 = s.points[i].second * float(h - 1);
                paint_capsule(stroke_state, w, h, x0, y0, x1, y1, r, val);
            }
        }
    }

    int bx0 = 0, by0 = 0, bx1 = w, by1 = h;
    if (sel.has_box) {
        bx0 = std::clamp(int(std::floor(sel.box[0] * w)), 0, w - 1);
        by0 = std::clamp(int(std::floor(sel.box[1] * h)), 0, h - 1);
        bx1 = std::clamp(int(std::ceil(sel.box[2] * w)), bx0 + 1, w);
        by1 = std::clamp(int(std::ceil(sel.box[3] * h)), by0 + 1, h);
    }

    std::vector<float> alpha(total, 0.f);
    if (sel.mode == "manual") {
        for (int64_t i = 0; i < total; ++i) alpha[i] = (stroke_state[i] == 1) ? 1.f : 0.f;
        // If SAM 2.1 was used, let SAM 2.1 keep natural edges even slightly outside a loose box,
        // unless the user only painted without SAM 2.1; keep strokes/exclude strokes always take precedence.
        if (!used_sam2 && sel.has_box) {
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    if (x < bx0 || x >= bx1 || y < by0 || y >= by1) alpha[int64_t(y) * w + x] = 0.f;
                }
            }
        }
        if (sel.feather > 0) blur_mask_inplace(alpha, w, h, sel.feather);
    } else {
        // Smart mode: start from RMBG-1.4 / existing alpha in img.rgba
        for (int64_t i = 0; i < total; ++i) alpha[i] = img.rgba[i * 4 + 3] * (1.f / 255.f);

        // If SAM 2.1 was used, let SAM 2.1 keep natural edges even slightly outside a loose box,
        // unless the user only painted without SAM 2.1; keep strokes/exclude strokes always take precedence.
        if (!used_sam2 && sel.has_box) {
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    if (x < bx0 || x >= bx1 || y < by0 || y >= by1) alpha[int64_t(y) * w + x] = 0.f;
                }
            }
        }
        // Zero out excluded strokes BEFORE connected-component filtering so a brush swipe severs bridges
        for (int64_t i = 0; i < total; ++i) {
            if (stroke_state[i] == 2) alpha[i] = 0.f;
        }

        // Connected-component filtering (fallback when RMBG was used instead of SAM 2.1)
        if (!used_sam2 && !sel.points.empty()) {
            std::vector<uint8_t> fg(total, 0);
            for (int64_t i = 0; i < total; ++i) {
                if (stroke_state[i] != 2 && (alpha[i] >= 0.22f || stroke_state[i] == 1)) fg[i] = 1;
            }
            std::vector<uint8_t> kept(total, 0);
            std::deque<int64_t> q;
            const int snap_r = std::clamp(std::min(w, h) / 36, 12, 48);

            auto enqueue_seed = [&](int sx, int sy) {
                int best_x = -1, best_y = -1;
                if (fg[int64_t(sy) * w + sx]) {
                    best_x = sx;
                    best_y = sy;
                } else {
                    int best_d2 = snap_r * snap_r + 1;
                    int y0 = std::max(0, sy - snap_r), y1 = std::min(h - 1, sy + snap_r);
                    int x0 = std::max(0, sx - snap_r), x1 = std::min(w - 1, sx + snap_r);
                    for (int y = y0; y <= y1; ++y) {
                        for (int x = x0; x <= x1; ++x) {
                            if (!fg[int64_t(y) * w + x]) continue;
                            int d2 = (x - sx) * (x - sx) + (y - sy) * (y - sy);
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_x = x;
                                best_y = y;
                            }
                        }
                    }
                }
                if (best_x >= 0) {
                    int64_t idx = int64_t(best_y) * w + best_x;
                    if (!kept[idx]) {
                        kept[idx] = 1;
                        q.push_back(idx);
                    }
                }
            };

            for (const auto &pt : sel.points) {
                if (pt.label != 1) continue;
                int sx = std::clamp(int(std::lround(pt.x * float(w - 1))), 0, w - 1);
                int sy = std::clamp(int(std::lround(pt.y * float(h - 1))), 0, h - 1);
                enqueue_seed(sx, sy);
            }
            // Also seed BFS from any keep brush strokes so painted additions merge seamlessly
            for (int64_t i = 0; i < total; ++i) {
                if (stroke_state[i] == 1 && !kept[i]) {
                    kept[i] = 1;
                    q.push_back(i);
                }
            }

            static constexpr int DX[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
            static constexpr int DY[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
            int64_t kept_count = 0;
            while (!q.empty()) {
                int64_t cur = q.front();
                q.pop_front();
                ++kept_count;
                int cx = int(cur % w), cy = int(cur / w);
                for (int d = 0; d < 8; ++d) {
                    int nx = cx + DX[d], ny = cy + DY[d];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    int64_t nidx = int64_t(ny) * w + nx;
                    if (fg[nidx] && !kept[nidx]) {
                        kept[nidx] = 1;
                        q.push_back(nidx);
                    }
                }
            }

            if (kept_count > 0) {
                // Preserve soft RMBG anti-aliased fringe around the kept component(s)
                const int fringe_r = std::clamp(std::min(w, h) / 140, 3, 10);
                dilate_binary_inplace(kept, w, h, fringe_r);
                for (int64_t i = 0; i < total; ++i) {
                    if (!kept[i]) alpha[i] = 0.f;
                }
            }
        }

        // Apply feathered keep/exclude brush overrides
        bool has_keep = false, has_excl = false;
        for (uint8_t s : stroke_state) {
            if (s == 1) has_keep = true;
            else if (s == 2) has_excl = true;
        }
        if (has_excl) {
            std::vector<float> excl_f(total, 0.f);
            for (int64_t i = 0; i < total; ++i) excl_f[i] = (stroke_state[i] == 2) ? 1.f : 0.f;
            if (sel.feather > 0) blur_mask_inplace(excl_f, w, h, sel.feather);
            for (int64_t i = 0; i < total; ++i) alpha[i] *= (1.f - excl_f[i]);
        }
        if (has_keep) {
            std::vector<float> keep_f(total, 0.f);
            for (int64_t i = 0; i < total; ++i) keep_f[i] = (stroke_state[i] == 1) ? 1.f : 0.f;
            if (sel.feather > 0) blur_mask_inplace(keep_f, w, h, sel.feather);
            for (int64_t i = 0; i < total; ++i) alpha[i] = std::max(alpha[i], keep_f[i]);
        }
        // If SAM 2.1 was used, let SAM 2.1 keep natural edges even slightly outside a loose box,
        // unless the user only painted without SAM 2.1; keep strokes/exclude strokes always take precedence.
        if (!used_sam2 && sel.has_box) {
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    if (x < bx0 || x >= bx1 || y < by0 || y >= by1) alpha[int64_t(y) * w + x] = 0.f;
                }
            }
        }
    }

    SelectionStats stats;
    stats.total_pixels = total;
    stats.bbox_x0 = w;
    stats.bbox_y0 = h;
    stats.bbox_x1 = -1;
    stats.bbox_y1 = -1;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int64_t i = int64_t(y) * w + x;
            uint8_t a = uint8_t(std::clamp(int(std::lround(alpha[i] * 255.f)), 0, 255));
            img.rgba[i * 4 + 3] = a;
            if (a > 25) {
                ++stats.foreground_pixels;
                if (x < stats.bbox_x0) stats.bbox_x0 = x;
                if (x > stats.bbox_x1) stats.bbox_x1 = x;
                if (y < stats.bbox_y0) stats.bbox_y0 = y;
                if (y > stats.bbox_y1) stats.bbox_y1 = y;
            }
        }
    }
    if (stats.foreground_pixels == 0) {
        stats.bbox_x0 = stats.bbox_y0 = stats.bbox_x1 = stats.bbox_y1 = 0;
    }
    img.has_transparency = true;
    return stats;
}

void save_ply_gaussians(const float *vertices, int64_t num_gaussians, const fs::path &path) {
    std::string header = "ply\nformat binary_little_endian 1.0\n";
    header += "element vertex " + std::to_string(num_gaussians) + "\n";
    const char *base_props[] = {"x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"};
    for (const char *p : base_props) header += std::string("property float ") + p + "\n";
    for (int i = 0; i < 45; ++i) header += "property float f_rest_" + std::to_string(i) + "\n";
    const char *tail_props[] = {"opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"};
    for (const char *p : tail_props) header += std::string("property float ") + p + "\n";
    header += "end_header\n";

    auto tmp = path.string() + ".pending";
    std::ofstream out(tmp, std::ios::binary);
    if (!out) throw std::runtime_error("无法创建 PLY 文件。");
    out.write(header.data(), header.size());
    out.write(reinterpret_cast<const char *>(vertices), num_gaussians * 62 * sizeof(float));
    out.flush();
    if (!out) throw std::runtime_error("写入 PLY 文件失败。");
    out.close();
    fs::rename(tmp, path);
}

namespace {
inline uint8_t to_u8(float x) {
    int v = int(std::lround(x));
    return uint8_t(std::clamp(v, 0, 255));
}

inline uint8_t quantize_sh(float x, int bucket_size) {
    int q = int(std::lround(x * 128.f + 128.f));
    q = (q + bucket_size / 2) / bucket_size * bucket_size;
    return uint8_t(std::clamp(q, 0, 255));
}
}  // namespace

// Standard Niantic SPZ v3 binary encoder (gzip-compressed quantized 3DGS, ~10x smaller than PLY).
void save_spz_v3_gaussians(const float *vertices, int64_t n, bool antialiased, const fs::path &path) {
    constexpr uint32_t SPZ_MAGIC = 0x5053474e;  // "NGSP"
    constexpr uint32_t SPZ_VERSION = 3;
    constexpr uint8_t SH_DEGREE = 3;
    constexpr uint8_t FRAC_BITS = 12;
    const float pos_scale = float(1 << FRAC_BITS);

    // Header (16 bytes) + positions(9n) + alphas(n) + colors(3n) + scales(3n) + rotations(4n) + sh(45n)
    std::vector<uint8_t> raw;
    raw.reserve(16 + size_t(n) * (9 + 1 + 3 + 3 + 4 + 45));
    auto push_u32 = [&](uint32_t v) {
        uint8_t b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
        raw.insert(raw.end(), b, b + 4);
    };
    push_u32(SPZ_MAGIC);
    push_u32(SPZ_VERSION);
    push_u32(uint32_t(n));
    raw.push_back(SH_DEGREE);
    raw.push_back(FRAC_BITS);
    raw.push_back(antialiased ? 1 : 0);
    raw.push_back(0);  // reserved

    // 1. Positions: 24-bit signed fixed point per axis
    for (int64_t i = 0; i < n; ++i) {
        const float *v = vertices + i * 62;
        for (int a = 0; a < 3; ++a) {
            int32_t f = std::clamp(int32_t(std::lround(v[a] * pos_scale)), -(1 << 23), (1 << 23) - 1);
            raw.push_back(uint8_t(f & 0xFF));
            raw.push_back(uint8_t((f >> 8) & 0xFF));
            raw.push_back(uint8_t((f >> 16) & 0xFF));
        }
    }
    // 2. Alphas: sigmoid(opacity_logit) * 255
    for (int64_t i = 0; i < n; ++i) {
        float op = 1.f / (1.f + std::exp(-vertices[i * 62 + 54]));
        raw.push_back(to_u8(op * 255.f));
    }
    // 3. Colors (DC SH): colorScale = 0.15 -> (sh_dc * 0.15 + 0.5) * 255
    for (int64_t i = 0; i < n; ++i) {
        const float *v = vertices + i * 62;
        for (int c = 0; c < 3; ++c) {
            raw.push_back(to_u8((v[6 + c] * 0.15f + 0.5f) * 255.f));
        }
    }
    // 4. Scales: (log_scale + 10.0) * 16.0
    for (int64_t i = 0; i < n; ++i) {
        const float *v = vertices + i * 62;
        for (int a = 0; a < 3; ++a) {
            raw.push_back(to_u8((v[55 + a] + 10.f) * 16.f));
        }
    }
    // 5. Rotations (SPZ v3 smallest-three encoding: 32-bit packed uint32 per splat, xyzw order)
    constexpr float SQRT1_2 = 0.7071067811865475f;
    for (int64_t i = 0; i < n; ++i) {
        const float *v = vertices + i * 62;
        // PLY stores (w, x, y, z) at indices 58..61 -> convert to (x, y, z, w)
        float q[4] = {v[59], v[60], v[61], v[58]};
        int largest = 0;
        for (int k = 1; k < 4; ++k) if (std::abs(q[k]) > std::abs(q[largest])) largest = k;
        if (q[largest] < 0.f) for (float &c : q) c = -c;
        uint32_t packed = uint32_t(largest) << 30;
        int shift = 0;
        for (int k = 0; k < 4; ++k) {
            if (k == largest) continue;
            uint32_t sign = q[k] < 0.f ? 1u : 0u;
            uint32_t mag = uint32_t(std::clamp(std::lround((std::abs(q[k]) / SQRT1_2) * 511.f), 0L, 511L));
            packed |= ((sign << 9) | mag) << shift;
            shift += 10;
        }
        push_u32(packed);
    }
    // 6. SH rest (45 bytes per splat, interleaved [k][rgb], 5-bit for deg1, 4-bit for deg2/3)
    for (int64_t i = 0; i < n; ++i) {
        const float *v = vertices + i * 62;
        for (int k = 0; k < 15; ++k) {
            int bucket = (k < 3) ? 8 : 16;
            raw.push_back(quantize_sh(v[9 + k], bucket));
            raw.push_back(quantize_sh(v[9 + 15 + k], bucket));
            raw.push_back(quantize_sh(v[9 + 30 + k], bucket));
        }
    }

    auto tmp = path.string() + ".pending";
    gzFile gz = gzopen(tmp.c_str(), "wb1");
    if (!gz) throw std::runtime_error("无法创建 SPZ 压缩文件。");
    size_t written = 0;
    while (written < raw.size()) {
        unsigned int chunk = static_cast<unsigned int>(std::min<size_t>(raw.size() - written, 1u << 28));
        int res = gzwrite(gz, raw.data() + written, chunk);
        if (res <= 0) {
            gzclose(gz);
            fs::remove(tmp);
            throw std::runtime_error("写入 SPZ 压缩流失败。");
        }
        written += size_t(res);
    }
    if (gzclose(gz) != Z_OK) {
        fs::remove(tmp);
        throw std::runtime_error("关闭 SPZ 文件失败。");
    }
    fs::rename(tmp, path);
}

}  // namespace flito
