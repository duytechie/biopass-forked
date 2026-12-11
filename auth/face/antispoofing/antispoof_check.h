#pragma once

#include <atomic>
#include <string>

#include "auth_config.h"
#include "auth_method.h"
#include "image.h"
#include "session_engine.h"
#include "user_data.h"

namespace biopass {

class ICameraCaptureSession;
class FaceDetection;
class AntiSpoofEnsemble;
struct Box;

// shared_detector / data: the caller's, reused instead of loading the model
// or opening the user's store again.
// ai_model: the caller's anti-spoofing ensemble slot. The first check that
// needs it loads all configured models (primary + extra_model_ids) and later
// attempts reuse them; a failed load keeps nothing and fails the check.
// frame/face_box: the full frame and the detected face; the model builds its
// own crop (MiniFASv2 / SilentFAS need context around the face).
// main_camera_session: when AI anti-spoofing runs without an IR camera,
// captures a short passive burst to check multi-frame score consistency and
// reject static/frozen replays.
// cancel: the run's cancel signal (may be null); stops waits early.
// ir_is_main_camera: ir_camera_session is the main session; the IR check then
// also requires monochrome frames.
bool checkAntiSpoof(const FaceMethodConfig& face_config, const std::string& username,
                    const ImageRGB& frame, const Box& face_box, const AuthConfig& config,
                    const UserData& data, SessionEngine<AntiSpoofEnsemble>& ai_model,
                    FaceDetection* shared_detector,
                    ICameraCaptureSession* ir_camera_session = nullptr,
                    const std::atomic<bool>* cancel = nullptr, bool ir_is_main_camera = false,
                    ICameraCaptureSession* main_camera_session = nullptr);

}  // namespace biopass
