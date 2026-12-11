#include "face_as.h"

#include <spdlog/spdlog.h>

#include <stdexcept>

#include "antispoof_output.h"
#include "resize.h"
#include "tensor.h"

namespace biopass {

namespace {

// MiniFASv2 (suriAI/face-antispoof-onnx) is trained on square crops of
// 1.5 x the longer side of the face box, so it sees hair, ears and the
// face/background boundary rather than a tight face crop.
constexpr float kMiniFASv2CropScale = 1.5f;
// Minivision Silent-Face-Anti-Spoofing multi-scale crop ratios.
constexpr float kSilentFas27CropScale = 2.7f;
constexpr float kSilentFas40CropScale = 4.0f;

}  // namespace

std::optional<AntiSpoofArchitecture> parseAntiSpoofArchitecture(const std::string& name) {
  if (name == "mobilenetv3") {
    return AntiSpoofArchitecture::MobileNetV3;
  }
  if (name == "minifasv2") {
    return AntiSpoofArchitecture::MiniFASv2;
  }
  if (name == "silentfas_2_7") {
    return AntiSpoofArchitecture::SilentFas27;
  }
  if (name == "silentfas_4_0") {
    return AntiSpoofArchitecture::SilentFas40;
  }
  return std::nullopt;
}

FaceAntiSpoofing::FaceAntiSpoofing(const ModelBytes& model, AntiSpoofArchitecture architecture,
                                   int imgsz, const float threshold)
    : threshold(threshold),
      imgsz(imgsz),
      architecture(architecture),
      session(model, "FaceAntiSpoofing") {
  // Use the model's own input size (NCHW) when it is fixed and square.
  const std::vector<int64_t> shape = this->session.inputShape();
  if (shape.size() == 4 && shape[2] > 0 && shape[2] == shape[3]) {
    this->imgsz = static_cast<int>(shape[2]);
  }
}

std::vector<float> FaceAntiSpoofing::preprocessMobileNetV3(const ImageRGB& face) {
  const float mean[3] = {0.5931f, 0.4690f, 0.4229f};
  const float std[3] = {0.2471f, 0.2214f, 0.2157f};
  ImageRGB resize_img = resizeImage(face, this->imgsz, this->imgsz);

  return imageToChwNormalized(resize_img, mean, std);
}

// Matches crop() + preprocess() in suriAI/face-antispoof-onnx: square context
// crop (reflect-101 outside the frame), resize to imgsz, RGB, [0, 1].
std::vector<float> FaceAntiSpoofing::preprocessMiniFASv2(const ImageRGB& frame,
                                                         const Box& face_box) {
  ImageRGB context = imageSquareCropReflect101(frame, face_box.x1, face_box.y1, face_box.x2,
                                               face_box.y2, kMiniFASv2CropScale);
  ImageRGB letterboxed = imageLetterboxReflect101(context, this->imgsz);
  return imageToChw(letterboxed);
}

// Matches Minivision Silent-Face-Anti-Spoofing: boundary-shifted expanded crop,
// resized to 80x80, BGR channel order, float32 in [0, 255].
std::vector<float> FaceAntiSpoofing::preprocessSilentFas(const ImageRGB& frame, const Box& face_box,
                                                         float scale) {
  const SilentFasCrop rect = silentFasCropBox(frame.width, frame.height, face_box.x1, face_box.y1,
                                              face_box.x2, face_box.y2, scale);
  ImageRGB crop = frame.crop(rect.x1, rect.y1, rect.x2, rect.y2);
  if (crop.empty()) {
    return {};
  }
  ImageRGB resized = resizeImage(crop, this->imgsz, this->imgsz);
  return imageToBgrChw255(resized);
}

std::vector<float> FaceAntiSpoofing::preprocess(const ImageRGB& frame, const Box& face_box) {
  switch (this->architecture) {
    case AntiSpoofArchitecture::MobileNetV3:
      return this->preprocessMobileNetV3(
          frame.crop(face_box.x1, face_box.y1, face_box.x2, face_box.y2));
    case AntiSpoofArchitecture::MiniFASv2:
      return this->preprocessMiniFASv2(frame, face_box);
    case AntiSpoofArchitecture::SilentFas27:
      return this->preprocessSilentFas(frame, face_box, kSilentFas27CropScale);
    case AntiSpoofArchitecture::SilentFas40:
      return this->preprocessSilentFas(frame, face_box, kSilentFas40CropScale);
  }
  return {};
}

SpoofResult FaceAntiSpoofing::inference(const ImageRGB& frame, const Box& face_box) {
  std::vector<float> input_data = this->preprocess(frame, face_box);
  if (input_data.empty()) {
    throw std::runtime_error("FaceAntiSpoofing: empty face crop");
  }

  std::vector<int64_t> input_shape = {1, 3, (int64_t)this->imgsz, (int64_t)this->imgsz};
  auto output_tensors = this->session.run(input_data, input_shape);

  const float* logits = output_tensors[0].GetTensorData<float>();
  const size_t count = output_tensors[0].GetTensorTypeAndShapeInfo().GetElementCount();

  if (this->architecture == AntiSpoofArchitecture::MobileNetV3) {
    // The bundled mobilenetv3_antispoof.onnx ends in a Softmax; its output
    // tensor is named "logits" but already holds probabilities. User-imported
    // models are labelled mobilenetv3 too, so check rather than assume.
    const AntiSpoofDecision decision = decodeMobileNetV3Output(logits, count, this->threshold);
    if (!decision.valid) {
      spdlog::error(
          "FaceAntiSpoofing: MobileNetV3 output is not 2 probabilities ({} values); the model "
          "must end in Softmax. Treating face as spoof.",
          count);
    }
    return SpoofResult(decision.score, decision.spoof, decision.valid);
  }

  if (this->architecture == AntiSpoofArchitecture::SilentFas27 ||
      this->architecture == AntiSpoofArchitecture::SilentFas40) {
    const AntiSpoofDecision decision = decodeSilentFasOutput(logits, count, this->threshold);
    if (!decision.valid) {
      spdlog::error(
          "FaceAntiSpoofing: SilentFAS output is not 3 finite logits ({} values). Treating face as "
          "spoof.",
          count);
    }
    return SpoofResult(decision.score, decision.spoof, decision.valid);
  }

  const AntiSpoofDecision decision = decodeMiniFasV2Output(logits, count, this->threshold);
  if (!decision.valid) {
    spdlog::error(
        "FaceAntiSpoofing: MiniFASv2 output is not 2 finite logits ({} values). Treating face as "
        "spoof.",
        count);
  }
  return SpoofResult(decision.score, decision.spoof, decision.valid);
}

AntiSpoofEnsemble::AntiSpoofEnsemble(std::vector<std::unique_ptr<FaceAntiSpoofing>> models,
                                     float threshold)
    : models_(std::move(models)), threshold_(threshold) {}

SpoofResult AntiSpoofEnsemble::inference(const ImageRGB& frame, const Box& face_box) {
  std::vector<AntiSpoofDecision> decisions;
  decisions.reserve(models_.size());
  for (auto& model : models_) {
    if (!model) {
      return SpoofResult(1.0f, true, false);
    }
    const SpoofResult r = model->inference(frame, face_box);
    decisions.push_back(AntiSpoofDecision{r.valid, r.spoof, r.score});
  }
  const AntiSpoofDecision fused = fuseAntiSpoofDecisions(decisions, threshold_);
  return SpoofResult(fused.score, fused.spoof, fused.valid);
}

}  // namespace biopass
