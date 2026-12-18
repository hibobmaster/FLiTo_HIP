#include "decoder.h"
#include "dino.h"
#include "dit.h"
#include "rmbg.h"
#include "sam2.h"
#include "teacher_dit.h"
#include <ATen/DeviceAccelerator.h>
#include <ATen/Parallel.h>
#include <chrono>
#include <csignal>
#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <iostream>
#include <sys/file.h>
#include <sys/prctl.h>
#include <unistd.h>

namespace flito {
using Clock = std::chrono::steady_clock;
struct AudioRequested {};

void send(Json event) {
    std::cout << event.dump(-1, ' ', false, Json::error_handler_t::replace) << std::endl;
}

struct Engine {
    int request_fd = -1;
    std::unique_ptr<BgRemover> rmbg;
    std::unique_ptr<Sam2Segmenter> sam2;
    std::unique_ptr<DinoEncoder> dino;
    std::unique_ptr<FlitoDiT> dit;
    std::unique_ptr<FlitoTeacherDiT> teacher_dit;
    std::unique_ptr<FlitoDecoder> decoder;

    string cached_bb_key;
    DinoEncoder::BackboneOut cached_bb;

    string cached_rmbg_key;
    int cached_rmbg_w = 0, cached_rmbg_h = 0;
    std::vector<uint8_t> cached_rmbg_alpha;
    string device_name;
    string device_arch;

    Engine() {
        auto dir = std::getenv("BOBLAB_GPU_DIR");
        if (dir && dir[0]) {
            request_fd = open((fs::path(dir) / "music.request").c_str(), O_RDWR | O_CLOEXEC);
            if (request_fd < 0) throw std::runtime_error("Failed to open shared GPU lock.");
        }
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) != hipSuccess) {
            throw std::runtime_error("FLiTo_HIP requires a ROCm-capable AMD GPU.");
        }
        if (prop.totalGlobalMem < (8UL << 30)) {
            throw std::runtime_error("FLiTo_HIP requires at least 8 GB VRAM.");
        }
        device_name = prop.name;
        device_arch = prop.gcnArchName;
    }

    ~Engine() {
        if (request_fd >= 0) close(request_fd);
    }

    void check_audio() const {
        if (request_fd < 0) return;
        if (flock(request_fd, LOCK_EX | LOCK_NB)) {
            if (errno == EWOULDBLOCK) throw AudioRequested{};
            throw std::runtime_error("无法检查音频锁。");
        }
        if (flock(request_fd, LOCK_UN)) throw std::runtime_error("无法释放音频锁。");
    }

    // Prepare RGBA image using SAM 2.1 (when box/points specified in smart mode) or RMBG-1.4, plus brush overrides.
    SelectionStats prepare_subject(ImageRGBA &img, const string &input_path, const Json &paths,
                                   bool remove_bg, const SubjectSelection &sel, bool &bg_removed,
                                   const std::function<void(string)> &phase, Check &check) {
        const bool use_sam2 = sel.active && sel.mode == "smart" && (sel.has_box || !sel.points.empty()) &&
                              paths.contains("sam2") && fs::is_regular_file(paths.at("sam2").get<string>());
        if (use_sam2) {
            if (!sam2) {
                phase("flito_load_rmbg");
                sam2 = std::make_unique<Sam2Segmenter>(paths.at("sam2").get<string>(), check);
            }
            phase("flito_remove_bg");
            sam2->segment(img, input_path, sel, check);
            bg_removed = true;
            auto stats = apply_subject_selection_mask(img, sel, /*used_sam2=*/true);
            if (stats.foreground_pixels == 0) {
                throw std::runtime_error("主体选区为空，请框选或点击画面中的主体对象。");
            }
            return stats;
        }

        const bool run_rmbg = (sel.active ? (sel.mode == "smart" && (remove_bg || sel.has_box || !sel.points.empty() || !sel.strokes.empty()))
                                          : (remove_bg && !img.has_transparency));
        if (run_rmbg) {
            string rkey = input_path + "|full";
            if (rkey == cached_rmbg_key && cached_rmbg_w == img.width && cached_rmbg_h == img.height &&
                int64_t(cached_rmbg_alpha.size()) == int64_t(img.width) * img.height) {
                const int64_t total = int64_t(img.width) * img.height;
                for (int64_t i = 0; i < total; ++i) img.rgba[i * 4 + 3] = cached_rmbg_alpha[i];
                img.has_transparency = true;
                bg_removed = true;
            } else {
                if (!rmbg) {
                    phase("flito_load_rmbg");
                    rmbg = std::make_unique<BgRemover>(paths.at("rmbg").get<string>(), check);
                }
                phase("flito_remove_bg");
                rmbg->remove_background(img, check);
                const int64_t total = int64_t(img.width) * img.height;
                cached_rmbg_alpha.resize(total);
                for (int64_t i = 0; i < total; ++i) cached_rmbg_alpha[i] = img.rgba[i * 4 + 3];
                cached_rmbg_w = img.width;
                cached_rmbg_h = img.height;
                cached_rmbg_key = rkey;
                bg_removed = true;
            }
        }

        if (sel.active) {
            auto stats = apply_subject_selection_mask(img, sel, /*used_sam2=*/false);
            if (stats.foreground_pixels == 0) {
                throw std::runtime_error("主体选区为空，请点击或框选画面中的主体对象。");
            }
            return stats;
        }
        return compute_alpha_stats(img);
    }

    void run(const Json &request) {
        const auto &paths = request.at("paths");
        const auto &params = request.at("params");
        const string action = request.value("action", "generate");
        const string input_path = request.at("input");
        const fs::path out_dir = request.at("output").get<string>();
        const string cond_key = request.value("cache_key", "");

        const string quality = params.value("quality", "fast");
        const bool use_teacher = (quality == "quality");
        const bool remove_bg = params.value("remove_bg", true);
        const bool crop = params.value("crop", true);
        const float fill_ratio = params.value("fill_ratio", 0.8f);
        const int steps = params.value("steps", use_teacher ? 25 : 1);
        const float cfg_scale = params.value("cfg_scale", use_teacher ? 3.0f : 1.0f);
        const uint32_t seed = params.value("seed", 42u);
        SubjectSelection sel;
        if (params.contains("subject_selection") && !params["subject_selection"].is_null()) {
            sel = parse_subject_selection(params["subject_selection"]);
        }

        Json stages = Json::object();
        auto start = Clock::now(), last = start;
        string active;
        size_t peak = 0;

        auto measure = [&] {
            size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) peak = std::max(peak, total_b - free_b);
        };
        Check check = [&] { check_audio(); };
        auto phase = [&](string name) {
            check();
            measure();
            auto now = Clock::now();
            if (!active.empty()) stages[active] = std::chrono::duration<double>(now - last).count();
            last = now;
            active = name;
            if (!name.empty()) send({{"event", "phase"}, {"phase", name}});
        };

        send({{"event", "ready"}});

        if (action == "segment") {
            phase("flito_preprocess");
            auto img = read_image_rgba(input_path);
            bool bg_removed = false;
            auto stats = prepare_subject(img, input_path, paths, remove_bg, sel, bg_removed, phase, check);
            const fs::path cutout_path = out_dir / "cutout.png";
            save_png_rgba(img.rgba.data(), img.width, img.height, cutout_path);
            phase("");
            Json memory = {{"sampled_device_used_bytes", peak}};
            Json metrics = {
                {"stages", stages},
                {"bg_removed", bg_removed},
                {"width", img.width},
                {"height", img.height},
                {"foreground_pixels", stats.foreground_pixels},
                {"total_pixels", stats.total_pixels},
                {"bbox", {stats.bbox_x0, stats.bbox_y0, stats.bbox_x1, stats.bbox_y1}},
                {"elapsed_s", std::chrono::duration<double>(last - start).count()},
            };
            send({{"event", "result"}, {"memory", memory}, {"metrics", metrics}});
            return;
        }

        const bool hit = !cond_key.empty() && cond_key == cached_bb_key && cached_bb.dino_feat.defined();
        send({{"event", "cache"}, {"mode", hit ? "image" : "none"}});

        bool bg_removed = false;
        if (!hit) {
            phase("flito_preprocess");
            auto img = read_image_rgba(input_path);
            prepare_subject(img, input_path, paths, remove_bg, sel, bg_removed, phase, check);
            auto prep = preprocess_to_518(img, crop, fill_ratio, /*center_on_subject=*/sel.active);

            if (!dino) {
                phase("flito_load_dino");
                dino = std::make_unique<DinoEncoder>(paths.at("dino").get<string>(), check);
            }
            phase("flito_encode_image");
            cached_bb = dino->encode_backbone(prep, check);
            cached_bb_key = cond_key;
        }

        Tensor latent;
        if (use_teacher) {
            if (!teacher_dit) {
                phase("flito_load_dit");
                teacher_dit = std::make_unique<FlitoTeacherDiT>(paths.at("teacher_dit").get<string>(), check);
            }
            auto cond_tokens = DinoEncoder::finish_encode(
                cached_bb,
                (*teacher_dit)["patch_encoder.learnable_model.weight"],
                (*teacher_dit)["patch_encoder.learnable_model.bias"],
                (*teacher_dit)["patch_encoder.learnable_paddings"]);
            phase("flito_sample_latent");
            latent = teacher_dit->sample(cond_tokens, steps, cfg_scale, seed, check, [&](int step) {
                measure();
                send({{"event", "progress"}, {"phase", "flito_sample_latent"}, {"step", step}, {"steps", steps}});
            });
        } else {
            if (!dit) {
                phase("flito_load_dit");
                dit = std::make_unique<FlitoDiT>(paths.at("dit").get<string>(), check);
            }
            auto cond_tokens = dino->finish_encode(cached_bb);
            phase("flito_sample_latent");
            latent = dit->sample(cond_tokens, steps, seed, check, [&](int step) {
                measure();
                send({{"event", "progress"}, {"phase", "flito_sample_latent"}, {"step", step}, {"steps", steps}});
            });
        }

        if (!decoder) {
            phase("flito_load_decoder");
            decoder = std::make_unique<FlitoDecoder>(paths.at("decoder").get<string>(), check);
        }
        phase("flito_decode_voxels");
        auto voxel_xyz = decoder->decode_voxels(latent, check);

        phase("flito_decode_gaussians");
        auto gs = decoder->decode_gaussians(latent, voxel_xyz, check);
        at::accelerator::synchronizeDevice(0);

        phase("flito_export_3d");
        const fs::path ply_path = out_dir / "model.ply";
        const fs::path spz_path = out_dir / "model.spz";
        const fs::path thumb_path = out_dir / "preview.png";
        save_ply_gaussians(gs.ply_vertices_cpu.data_ptr<float>(), gs.num_gaussians, ply_path);
        save_spz_v3_gaussians(gs.ply_vertices_cpu.data_ptr<float>(), gs.num_gaussians, /*antialiased=*/true, spz_path);
        save_png_rgba(gs.preview_rgba_cpu.data_ptr<uint8_t>(), 600, 600, thumb_path);

        phase("");
        const uint64_t ply_bytes = fs::file_size(ply_path);
        const uint64_t spz_bytes = fs::file_size(spz_path);
        Json memory = {{"sampled_device_used_bytes", peak}};
        Json metrics = {
            {"stages", stages},
            {"memory", memory},
            {"conditioning_cached", hit},
            {"bg_removed", bg_removed},
            {"num_voxels", gs.num_voxels},
            {"num_gaussians", gs.num_gaussians},
            {"ply_bytes", ply_bytes},
            {"spz_bytes", spz_bytes},
            {"quality", quality},
            {"steps", steps},
            {"cfg_scale", cfg_scale},
            {"seed", seed},
            {"elapsed_s", std::chrono::duration<double>(last - start).count()},
            {"device", device_name},
            {"arch", device_arch},
            {"runtime", "C++20 HIP (" + device_arch + " wave32 fused kernels)"},
        };
        send({{"event", "result"}, {"memory", memory}, {"metrics", metrics}});
    }
};
}  // namespace flito

int main() {
    using namespace flito;
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    if (getppid() == 1) return 1;
    try {
        c10::InferenceMode guard;
        at::set_num_threads(4);
        Engine engine;
        for (string line; std::getline(std::cin, line);) {
            if (line.empty()) continue;
            engine.run(Json::parse(line));
        }
        return 0;
    } catch (const AudioRequested &) {
        send({{"event", "yield"}});
    } catch (const c10::Error &e) {
        send({{"event", "error"}, {"message", e.what_without_backtrace()}});
    } catch (const std::exception &e) {
        send({{"event", "error"}, {"message", e.what()}});
    }
    return 1;
}
