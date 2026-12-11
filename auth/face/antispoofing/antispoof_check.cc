#include "antispoof_check.h"

#include <spdlog/spdlog.h>

#include <chrono>
#include <future>
#include <memory>
#include <thread>
#include <vector>

#include "camera_capture.h"
#include "debug_image_io.h"
#include "face_as.h"
#include "ir_camera_as.h"
#include "liveness_check.h"
#include "onnx_session.h"

namespace biopass {

namespace {

struct AntiSpoofTask {
  std::string name;
  std::future<bool> future;
};

AntiSpoofTask make_task(const std::string& name, std::future<bool> future) {
  AntiSpoofTask task;
  task.name = name;
  task.future = std::move(future);
  return task;
}

std::unique_ptr<FaceAntiSpoofing> loadSingleAntiSpoofModel(const std::string& modelId,
                                                           float threshold,
                                                           const std::string& username,
                                                           const UserData& data) {
  const auto model = data.resolveModel(modelId);
  if (!model) {
    spdlog::error("FaceAuth: Anti-spoofing model '{}' is not known", modelId);
    return nullptr;
  }

  const auto architecture = parseAntiSpoofArchitecture(model->architecture);
  if (!architecture) {
    spdlog::error("FaceAuth: Anti-spoofing model '{}' has unknown architecture '{}'", modelId,
                  model->architecture);
    return nullptr;
  }

  return makeEngineFromStore<FaceAntiSpoofing>(username, data.root, model->sha256, *architecture,
                                               128, threshold);
}

// Loads primary + all configured extra anti-spoofing models into one ensemble.
// Fails closed (returns nullptr) if any configured model cannot be loaded.
std::unique_ptr<AntiSpoofEnsemble> loadAntiSpoofEnsemble(const FaceMethodConfig& faceCfg,
                                                         const std::string& username,
                                                         const UserData& data) {
  std::vector<std::unique_ptr<FaceAntiSpoofing>> models;
  auto primary = loadSingleAntiSpoofModel(faceCfg.anti_spoofing.model.model_id,
                                          faceCfg.anti_spoofing.model.threshold, username, data);
  if (!primary) {
    return nullptr;
  }
  models.push_back(std::move(primary));

  for (const auto& extra_id : faceCfg.anti_spoofing.model.extra_model_ids) {
    auto extra =
        loadSingleAntiSpoofModel(extra_id, faceCfg.anti_spoofing.model.threshold, username, data);
    if (!extra) {
      return nullptr;
    }
    models.push_back(std::move(extra));
  }

  return std::make_unique<AntiSpoofEnsemble>(std::move(models),
                                             faceCfg.anti_spoofing.model.threshold);
}

bool sleepInterruptible(int ms, const std::atomic<bool>* cancel) {
  constexpr int kSliceMs = 20;
  int remaining = ms;
  while (remaining > 0) {
    if (cancel && cancel->load()) {
      return false;
    }
    const int step = std::min(remaining, kSliceMs);
    std::this_thread::sleep_for(std::chrono::milliseconds(step));
    remaining -= step;
  }
  return !(cancel && cancel->load());
}

bool checkAntiSpoofByAIModel(const FaceMethodConfig& faceCfg, const std::string& username,
                             const ImageRGB& frame, const Box& face_box, const AuthConfig& authCfg,
                             const UserData& data, SessionEngine<AntiSpoofEnsemble>& ai_model,
                             FaceDetection* shared_detector,
                             ICameraCaptureSession* main_camera_session,
                             const std::atomic<bool>* cancel, bool run_passive_burst) {
  try {
    AntiSpoofEnsemble* ensemble =
        ai_model.get([&] { return loadAntiSpoofEnsemble(faceCfg, username, data); });
    if (!ensemble) {
      return false;
    }

    const float threshold = faceCfg.anti_spoofing.model.threshold;
    const SpoofResult first = ensemble->inference(frame, face_box);
    if (!first.valid) {
      return false;
    }

    std::vector<float> scores = {first.score};
    std::vector<bool> flags = {first.spoof};
    std::vector<double> diffs;

    if (run_passive_burst && main_camera_session && main_camera_session->isOpen() &&
        shared_detector) {
      ImageRGB prev_frame = frame;
      Box prev_box = face_box;
      for (int i = 1; i < kPassiveBurstFrames; ++i) {
        if (!sleepInterruptible(kPassiveBurstIntervalMs, cancel)) {
          return false;
        }
        ImageRGB next_frame = main_camera_session->capture();
        if (cancel && cancel->load()) {
          return false;
        }
        if (next_frame.empty()) {
          spdlog::warn("FaceAuth: Passive liveness burst frame {} capture failed", i);
          return false;
        }
        std::vector<Detection> dets = shared_detector->inference(next_frame);
        if (dets.empty() || !faceLargeEnough(dets[0].box.x1, dets[0].box.y1, dets[0].box.x2,
                                             dets[0].box.y2, next_frame.width, next_frame.height)) {
          spdlog::warn("FaceAuth: Passive liveness burst frame {} lost usable face", i);
          return false;
        }
        const double diff = meanFaceAbsDiff(prev_frame, prev_box.x1, prev_box.y1, prev_box.x2,
                                            prev_box.y2, next_frame, dets[0].box.x1, dets[0].box.y1,
                                            dets[0].box.x2, dets[0].box.y2);
        diffs.push_back(diff);
        const SpoofResult next_res = ensemble->inference(next_frame, dets[0].box);
        if (!next_res.valid) {
          return false;
        }
        scores.push_back(next_res.score);
        flags.push_back(next_res.spoof);
        prev_frame = std::move(next_frame);
        prev_box = dets[0].box;
      }
    }

    const PassiveBurstResult burst = evaluatePassiveBurst(scores, flags, diffs, threshold);
    if (!burst.passed) {
      spdlog::warn(
          "FaceAuth: AI anti-spoofing failed | model='{}' ensemble={} frames={} mean={:.4f} "
          "max={:.4f} diff={:.2f} static={} threshold={:.3f}",
          faceCfg.anti_spoofing.model.model_id, ensemble->size(), burst.frames_evaluated,
          burst.mean_spoof, burst.max_spoof, burst.max_frame_diff, burst.static_replay, threshold);
      if (authCfg.debug) {
        saveFailedFace(username, frame.crop(face_box.x1, face_box.y1, face_box.x2, face_box.y2),
                       "spoof");
      }
      return false;
    }

    spdlog::debug(
        "FaceAuth: AI anti-spoofing passed | model='{}' ensemble={} frames={} mean={:.4f} "
        "max={:.4f} diff={:.2f} threshold={:.3f}",
        faceCfg.anti_spoofing.model.model_id, ensemble->size(), burst.frames_evaluated,
        burst.mean_spoof, burst.max_spoof, burst.max_frame_diff, threshold);
    return true;
  } catch (const std::exception& e) {
    spdlog::error("FaceAuth: AI anti-spoofing check failed: {}", e.what());
    return false;
  }
}

}  // namespace

bool checkAntiSpoof(const FaceMethodConfig& face_config, const std::string& username,
                    const ImageRGB& frame, const Box& face_box, const AuthConfig& config,
                    const UserData& data, SessionEngine<AntiSpoofEnsemble>& ai_model,
                    FaceDetection* shared_detector, ICameraCaptureSession* ir_camera_session,
                    const std::atomic<bool>* cancel, bool ir_is_main_camera,
                    ICameraCaptureSession* main_camera_session) {
  const bool ai_enabled = face_config.anti_spoofing.enable;
  const bool ir_enabled = face_config.anti_spoofing.ir_camera.has_value() &&
                          !face_config.anti_spoofing.ir_camera->empty();

  if (!ai_enabled && !ir_enabled) {
    spdlog::debug("FaceAuth: Anti-spoofing methods are disabled, skipping checks");
    return true;
  }

  spdlog::debug("FaceAuth: Anti-spoofing started (ai_enabled={}, ir_enabled={}, ir_camera='{}')",
                ai_enabled, ir_enabled, face_config.anti_spoofing.ir_camera.value_or(""));

  // In 2D-only mode (AI without IR), run passive multi-frame liveness directly
  // using the main camera and shared detector (no concurrent detector access).
  if (ai_enabled && !ir_enabled) {
    return checkAntiSpoofByAIModel(face_config, username, frame, face_box, config, data, ai_model,
                                   shared_detector, main_camera_session, cancel,
                                   /*run_passive_burst=*/true);
  }

  std::vector<AntiSpoofTask> tasks;

  if (ai_enabled) {
    const auto face_config_copy = face_config;
    const auto username_copy = username;
    const auto config_copy = config;
    const auto* data_ptr = &data;
    // Only this task touches the engine, and every task is joined below
    // before returning, so the next attempt's task sees what this one loaded.
    auto* ai_model_ptr = &ai_model;
    auto shared_frame = std::make_shared<const ImageRGB>(frame);
    const Box face_box_copy = face_box;
    tasks.push_back(make_task(
        "AI",
        std::async(std::launch::async, [face_config_copy, username_copy, shared_frame,
                                        face_box_copy, config_copy, data_ptr, ai_model_ptr]() {
          return checkAntiSpoofByAIModel(face_config_copy, username_copy, *shared_frame,
                                         face_box_copy, config_copy, *data_ptr, *ai_model_ptr,
                                         nullptr, nullptr, nullptr, /*run_passive_burst=*/false);
        })));
  }

  if (ir_enabled) {
    const auto ir_camera_path = *face_config.anti_spoofing.ir_camera;
    const auto username_copy = username;
    const auto debug_enabled = config.debug;
    const auto warmup_delay_ms = face_config.anti_spoofing.ir_warmup_delay_ms;
    const auto presence_timeout_ms = face_config.anti_spoofing.ir_presence_timeout_ms;
    auto* ir_camera_session_ptr = ir_camera_session;
    tasks.push_back(make_task(
        "IR", std::async(std::launch::async, [ir_camera_path, shared_detector, username_copy,
                                              debug_enabled, warmup_delay_ms, presence_timeout_ms,
                                              ir_camera_session_ptr, cancel, ir_is_main_camera]() {
          return checkAntispoofByIRCamera(ir_camera_path, shared_detector, username_copy,
                                          debug_enabled, ir_camera_session_ptr, warmup_delay_ms,
                                          presence_timeout_ms, cancel, ir_is_main_camera);
        })));
  }

  bool all_passed = true;
  for (auto& task : tasks) {
    bool ok = false;
    try {
      ok = task.future.get();
    } catch (const std::exception& e) {
      spdlog::error("FaceAuth: {} anti-spoofing task failed: {}", task.name, e.what());
      ok = false;
    }
    if (ok) {
      spdlog::debug("FaceAuth: {} anti-spoofing method passed", task.name);
    } else {
      spdlog::debug("FaceAuth: {} anti-spoofing method failed", task.name);
      all_passed = false;
    }
  }

  if (!all_passed) {
    spdlog::error("FaceAuth: Anti-spoofing failed (one or more enabled methods failed)");
  }
  return all_passed;
}

}  // namespace biopass
