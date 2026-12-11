#include "liveness_check.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "resize.h"

namespace biopass {

namespace {

constexpr int kDiffGridSize = 64;

}  // namespace

bool faceLargeEnough(int bx1, int by1, int bx2, int by2, int frame_width, int frame_height) {
  if (frame_width <= 0 || frame_height <= 0) {
    return false;
  }
  const int box_w = bx2 - bx1;
  const int box_h = by2 - by1;
  if (box_w <= 0 || box_h <= 0) {
    return false;
  }
  if (static_cast<float>(box_h) < static_cast<float>(frame_height) * kMinFaceHeightRatio) {
    return false;
  }
  if (frame_height >= kMinRealFrameHeight &&
      (box_w < kMinFaceWidthPx || box_h < kMinFaceHeightPx)) {
    return false;
  }
  return true;
}

double meanFaceAbsDiff(const ImageRGB& a, int ax1, int ay1, int ax2, int ay2, const ImageRGB& b,
                       int bx1, int by1, int bx2, int by2) {
  if (a.empty() || b.empty()) {
    return -1.0;
  }
  const ImageRGB crop_a = a.crop(ax1, ay1, ax2, ay2);
  const ImageRGB crop_b = b.crop(bx1, by1, bx2, by2);
  if (crop_a.empty() || crop_b.empty()) {
    return -1.0;
  }
  const ImageRGB norm_a = resizeImage(crop_a, kDiffGridSize, kDiffGridSize);
  const ImageRGB norm_b = resizeImage(crop_b, kDiffGridSize, kDiffGridSize);
  if (norm_a.empty() || norm_b.empty()) {
    return -1.0;
  }

  const size_t pixels = static_cast<size_t>(kDiffGridSize) * static_cast<size_t>(kDiffGridSize);
  const uint8_t* pa = norm_a.ptr();
  const uint8_t* pb = norm_b.ptr();
  double sum = 0.0;
  for (size_t i = 0; i < pixels; ++i) {
    const double la = (static_cast<double>(pa[i * 3 + 0]) + static_cast<double>(pa[i * 3 + 1]) +
                       static_cast<double>(pa[i * 3 + 2])) /
                      3.0;
    const double lb = (static_cast<double>(pb[i * 3 + 0]) + static_cast<double>(pb[i * 3 + 1]) +
                       static_cast<double>(pb[i * 3 + 2])) /
                      3.0;
    sum += std::fabs(la - lb);
  }
  return sum / static_cast<double>(pixels);
}

PassiveBurstResult evaluatePassiveBurst(const std::vector<float>& spoof_scores,
                                        const std::vector<bool>& frame_spoof_flags,
                                        const std::vector<double>& frame_diffs, float threshold) {
  PassiveBurstResult result;
  if (spoof_scores.empty() || spoof_scores.size() != frame_spoof_flags.size() ||
      !std::isfinite(threshold)) {
    return result;
  }

  float sum = 0.0f;
  float max_score = 0.0f;
  size_t spoof_frames = 0;
  for (size_t i = 0; i < spoof_scores.size(); ++i) {
    const float score = spoof_scores[i];
    if (!std::isfinite(score)) {
      return result;
    }
    sum += score;
    max_score = std::max(max_score, score);
    if (frame_spoof_flags[i]) {
      ++spoof_frames;
    }
  }

  result.frames_evaluated = static_cast<int>(spoof_scores.size());
  result.mean_spoof = sum / static_cast<float>(spoof_scores.size());
  result.max_spoof = max_score;

  if (spoof_scores.size() == 1) {
    result.passed = !frame_spoof_flags[0] && result.mean_spoof < threshold;
    return result;
  }

  if (frame_diffs.size() != spoof_scores.size() - 1) {
    return result;
  }
  double max_diff = -1.0;
  for (const double diff : frame_diffs) {
    if (!std::isfinite(diff) || diff < 0.0) {
      return result;
    }
    max_diff = std::max(max_diff, diff);
  }
  result.max_frame_diff = max_diff;
  if (max_diff < kMinLiveFrameDiff) {
    result.static_replay = true;
    result.passed = false;
    return result;
  }

  const float spike_limit = std::min(0.95f, threshold + 0.15f);
  const bool majority_spoof = spoof_frames * 2 >= spoof_scores.size();
  result.passed =
      !majority_spoof && result.mean_spoof < threshold && result.max_spoof < spike_limit;
  return result;
}

}  // namespace biopass
