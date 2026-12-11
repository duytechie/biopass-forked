#include "antispoof_output.h"

#include <algorithm>
#include <cmath>

namespace biopass {

namespace {

// Slack for float rounding in a Softmax output.
constexpr float kRangeEpsilon = 1e-4f;
constexpr float kSumTolerance = 1e-3f;

bool isProbability(float p) {
  return std::isfinite(p) && p >= -kRangeEpsilon && p <= 1.0f + kRangeEpsilon;
}

}  // namespace

AntiSpoofDecision decodeMobileNetV3Output(const float* data, size_t size, float threshold) {
  if (data == nullptr || size != 2 || !isProbability(data[0]) || !isProbability(data[1]) ||
      std::fabs(data[0] + data[1] - 1.0f) > kSumTolerance) {
    return AntiSpoofDecision{false, true, 1.0f};
  }
  const float spoof_prob = data[0];
  const float real_prob = data[1];
  // The spoof class must win (ties go to spoof) and reach the threshold.
  const bool spoof = spoof_prob >= real_prob && spoof_prob >= threshold;
  return AntiSpoofDecision{true, spoof, spoof_prob};
}

AntiSpoofDecision decodeMiniFasV2Output(const float* data, size_t size, float threshold) {
  if (data == nullptr || size != 2 || !std::isfinite(data[0]) || !std::isfinite(data[1])) {
    return AntiSpoofDecision{false, true, 1.0f};
  }
  // Numerically stable 2-class softmax.
  const float max_logit = std::max(data[0], data[1]);
  const float exp_real = std::exp(data[0] - max_logit);
  const float exp_spoof = std::exp(data[1] - max_logit);
  const float spoof_prob = exp_spoof / (exp_real + exp_spoof);
  return AntiSpoofDecision{true, spoof_prob >= threshold, spoof_prob};
}

AntiSpoofDecision decodeSilentFasOutput(const float* data, size_t size, float threshold) {
  if (data == nullptr || size != 3 || !std::isfinite(data[0]) || !std::isfinite(data[1]) ||
      !std::isfinite(data[2]) || !std::isfinite(threshold)) {
    return AntiSpoofDecision{false, true, 1.0f};
  }
  const float max_logit = std::max({data[0], data[1], data[2]});
  const float exp0 = std::exp(data[0] - max_logit);
  const float exp1 = std::exp(data[1] - max_logit);
  const float exp2 = std::exp(data[2] - max_logit);
  const float sum = exp0 + exp1 + exp2;
  const float paper_prob = exp0 / sum;
  const float real_prob = exp1 / sum;
  const float screen_prob = exp2 / sum;
  const float spoof_prob = std::clamp(1.0f - real_prob, 0.0f, 1.0f);
  const bool real_wins = real_prob > paper_prob && real_prob > screen_prob;
  const bool spoof = !real_wins || spoof_prob >= threshold;
  return AntiSpoofDecision{true, spoof, spoof_prob};
}

SilentFasCrop silentFasCropBox(int src_w, int src_h, int bx1, int by1, int bx2, int by2,
                               float scale) {
  const int box_w = bx2 - bx1;
  const int box_h = by2 - by1;
  if (src_w <= 1 || src_h <= 1 || box_w <= 0 || box_h <= 0 || !std::isfinite(scale) ||
      scale <= 0.0f) {
    return {};
  }
  const float max_scale_h = static_cast<float>(src_h - 1) / static_cast<float>(box_h);
  const float max_scale_w = static_cast<float>(src_w - 1) / static_cast<float>(box_w);
  const float eff_scale = std::min({max_scale_h, max_scale_w, scale});

  const float new_w = static_cast<float>(box_w) * eff_scale;
  const float new_h = static_cast<float>(box_h) * eff_scale;
  const float cx = static_cast<float>(bx1) + static_cast<float>(box_w) * 0.5f;
  const float cy = static_cast<float>(by1) + static_cast<float>(box_h) * 0.5f;

  float left = cx - new_w * 0.5f;
  float top = cy - new_h * 0.5f;
  float right = cx + new_w * 0.5f;
  float bottom = cy + new_h * 0.5f;

  if (left < 0.0f) {
    right -= left;
    left = 0.0f;
  }
  if (top < 0.0f) {
    bottom -= top;
    top = 0.0f;
  }
  if (right > static_cast<float>(src_w - 1)) {
    left -= right - static_cast<float>(src_w - 1);
    right = static_cast<float>(src_w - 1);
  }
  if (bottom > static_cast<float>(src_h - 1)) {
    top -= bottom - static_cast<float>(src_h - 1);
    bottom = static_cast<float>(src_h - 1);
  }

  const int x1 = std::clamp(static_cast<int>(left), 0, src_w - 1);
  const int y1 = std::clamp(static_cast<int>(top), 0, src_h - 1);
  // Half-open [x1, x2) x [y1, y2) matching Python's [top:bottom+1, left:right+1].
  const int x2 = std::clamp(static_cast<int>(right) + 1, x1 + 1, src_w);
  const int y2 = std::clamp(static_cast<int>(bottom) + 1, y1 + 1, src_h);
  return SilentFasCrop{x1, y1, x2, y2};
}

AntiSpoofDecision fuseAntiSpoofDecisions(const std::vector<AntiSpoofDecision>& decisions,
                                         float threshold) {
  if (decisions.empty() || !std::isfinite(threshold)) {
    return AntiSpoofDecision{false, true, 1.0f};
  }
  for (const auto& d : decisions) {
    if (!d.valid || !std::isfinite(d.score)) {
      return AntiSpoofDecision{false, true, 1.0f};
    }
  }
  if (decisions.size() == 1) {
    return decisions[0];
  }
  float sum = 0.0f;
  float max_score = 0.0f;
  size_t spoof_votes = 0;
  for (const auto& d : decisions) {
    sum += d.score;
    max_score = std::max(max_score, d.score);
    if (d.spoof) {
      ++spoof_votes;
    }
  }
  const float mean_score = sum / static_cast<float>(decisions.size());
  const float single_spike_limit = std::min(0.95f, threshold + 0.15f);
  const bool majority_spoof = spoof_votes * 2 >= decisions.size();
  const bool spoof = majority_spoof || mean_score >= threshold || max_score >= single_spike_limit;
  return AntiSpoofDecision{true, spoof, mean_score};
}

}  // namespace biopass
