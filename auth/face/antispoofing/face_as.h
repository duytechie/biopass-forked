#ifndef FACE_AS_H
#define FACE_AS_H

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "antispoof_output.h"
#include "face_detection.h"
#include "image.h"
#include "onnx_session.h"

namespace biopass {

struct SpoofResult {
  // Spoof probability in [0, 1], for every architecture.
  float score;
  bool spoof;
  bool valid;
  SpoofResult(float score, bool spoof, bool valid = true)
      : score(score), spoof(spoof), valid(valid) {}
};

// Selects preprocessing and output decoding; stored per model in models.yaml.
enum class AntiSpoofArchitecture { MobileNetV3, MiniFASv2, SilentFas27, SilentFas40 };

// Parses the architecture string ("mobilenetv3", "minifasv2", "silentfas_2_7",
// "silentfas_4_0").
std::optional<AntiSpoofArchitecture> parseAntiSpoofArchitecture(const std::string& name);

class FaceAntiSpoofing {
 public:
  // imgsz is only used when the model's input height/width are dynamic.
  FaceAntiSpoofing(const ModelBytes& model, AntiSpoofArchitecture architecture, int imgsz = 128,
                   const float threshold = 0.8);

  // frame: the full camera frame; face_box: the detected face in it.
  SpoofResult inference(const ImageRGB& frame, const Box& face_box);

 private:
  std::vector<float> preprocess(const ImageRGB& frame, const Box& face_box);
  std::vector<float> preprocessMobileNetV3(const ImageRGB& face);
  std::vector<float> preprocessMiniFASv2(const ImageRGB& frame, const Box& face_box);
  std::vector<float> preprocessSilentFas(const ImageRGB& frame, const Box& face_box, float scale);

  float threshold;
  int imgsz;
  AntiSpoofArchitecture architecture;
  OnnxSession session;
};

// Runs one or more anti-spoofing models (e.g. Silent-Face 2.7x + 4.0x) and
// fuses their decisions via fuseAntiSpoofDecisions().
class AntiSpoofEnsemble {
 public:
  AntiSpoofEnsemble(std::vector<std::unique_ptr<FaceAntiSpoofing>> models, float threshold);

  SpoofResult inference(const ImageRGB& frame, const Box& face_box);
  size_t size() const { return models_.size(); }

 private:
  std::vector<std::unique_ptr<FaceAntiSpoofing>> models_;
  float threshold_;
};

}  // namespace biopass

#endif  // FACE_AS_H
