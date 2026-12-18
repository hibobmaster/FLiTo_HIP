#pragma once

#include "json.hpp"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace flito {
using Json = nlohmann::ordered_json;
namespace fs = std::filesystem;
using Check = std::function<void()>;

struct ImageRGBA {
    int width = 0;
    int height = 0;
    bool has_transparency = false;
    std::vector<uint8_t> rgba;  // [height * width * 4], straight RGB + A
};

struct Preprocessed518 {
    // Both [518 * 518 * 3] and [518 * 518] float32 in [0, 1], HWC / HW layout
    std::vector<float> premultiplied_rgb;
    std::vector<float> alpha;
    int crop_x1 = 0, crop_y1 = 0, crop_x2 = 0, crop_y2 = 0;
};

struct SubjectPoint {
    float x = 0.f;
    float y = 0.f;
    int label = 1;  // 1 = foreground (keep), 0 = background (exclude)
};

struct SubjectStroke {
    float size = 0.05f;
    bool erase = false;
    std::vector<std::pair<float, float>> points;
};

struct SubjectSelection {
    bool active = false;
    std::string mode = "smart";  // "smart" (SAM 2.1 / RMBG) or "manual"
    bool has_box = false;
    float box[4] = {0.f, 0.f, 1.f, 1.f};
    std::vector<SubjectPoint> points;
    std::vector<SubjectStroke> strokes;
    int feather = 2;
};

struct SelectionStats {
    int64_t foreground_pixels = 0;
    int64_t total_pixels = 0;
    int bbox_x0 = 0, bbox_y0 = 0, bbox_x1 = 0, bbox_y1 = 0;
};

ImageRGBA read_image_rgba(const fs::path &path);
SubjectSelection parse_subject_selection(const Json &j);
ImageRGBA crop_image_roi(const ImageRGBA &img, int x0, int y0, int x1, int y1);
SelectionStats compute_alpha_stats(const ImageRGBA &img);
SelectionStats apply_subject_selection_mask(ImageRGBA &img, const SubjectSelection &sel, bool used_sam2 = false);
Preprocessed518 preprocess_to_518(const ImageRGBA &img, bool crop, float fill_ratio, bool center_on_subject = false);
void save_png_rgba(const uint8_t *rgba, int width, int height, const fs::path &path);
void save_ply_gaussians(const float *vertices, int64_t num_gaussians, const fs::path &path);
void save_spz_v3_gaussians(const float *vertices, int64_t num_gaussians, bool antialiased, const fs::path &path);

// Dedicated AMD RX 9070 XT (gfx1201, wave32) HIP kernels in kernels.hip
extern "C" {
int flito_rmsnorm_bf16(const void *x, const void *scale, void *out, int rows, int dim, float eps);
int flito_qkv_rmsnorm_split_bf16(const void *qkv, const void *q_scale, const void *k_scale,
                                 void *q_out, void *k_out, void *v_out,
                                 int rows, int num_heads, int head_dim, float eps);
int flito_batched_qkv_rmsnorm_split_bf16(const void *qkv, const void *q_scale, const void *k_scale,
                                         void *q_out, void *k_out, void *v_out,
                                         int batch, int seq, int num_heads, int head_dim, float eps);
int flito_adaln_modulate_bf16(const void *x, const void *shift, const void *scale,
                              void *out, void *x_norm_out, int rows, int dim, float eps);
int flito_swiglu_bf16(const void *in, void *out, int rows, int hidden);
int flito_scaled_res_add_bf16(void *x, const void *y, const void *scale, int rows, int dim);
int flito_voxel_pack_qkv_bf16(const void *q_in, const void *k_in, const void *v_in,
                              const int32_t *src_idx, const int32_t *dst_cell, const int32_t *dst_pos,
                              void *q_out, void *k_out, void *v_out,
                              int count, int total_tokens, int num_heads, int max_len, int head_dim);
int flito_voxel_unpad_bf16(const void *attn_in, const int32_t *src_idx, const int32_t *dst_cell,
                           const int32_t *dst_pos, void *out,
                           int count, int num_heads, int max_len, int head_dim);
int flito_decode_gs_ply(const void *shape_raw_bf16, const void *color_raw_bf16, const float *voxel_xyz,
                        float *ply_out, float *preview_xyz, float *preview_rgb, float *preview_alpha,
                        float *preview_rad, int num_voxels, int expansion,
                        float region_scaling, float scaling_scalar, float min_scaling, float opacity_bias);
int flito_project_splats(const float *xyz, const float *rad, float *depth_out, float *proj_xy_r,
                         int num_gaussians, int width, int height,
                         float cam_x, float cam_y, float cam_z, float fov_deg);
int flito_rasterize_preview(const int32_t *sorted_idx, const float *proj_xy_r, const float *rgb,
                            const float *alpha, uint8_t *out_rgba,
                            int num_gaussians, int width, int height);
}
}  // namespace flito
