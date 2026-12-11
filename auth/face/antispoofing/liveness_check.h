#pragma once

#include <vector>

#include "image.h"

namespace biopass {

// Minimum relative face height (16% of frame height: >=115px at 720p, >=77px
// at 480p). Rejects tiny background faces and distant phone-screen photos
// whose texture cues are destroyed by downscaling.
inline constexpr float kMinFaceHeightRatio = 0.16f;
// Absolute pixel floors enforced on real camera frames (height >= 240).
inline constexpr int kMinRealFrameHeight = 240;
inline constexpr int kMinFaceWidthPx = 64;
inline constexpr int kMinFaceHeightPx = 80;

// Passive multi-frame burst settings for 2D-only AI anti-spoofing.
inline constexpr int kPassiveBurstFrames = 3;
inline constexpr int kPassiveBurstIntervalMs = 80;
// Minimum mean absolute luma difference (0..255) across consecutive aligned
// face crops in a live burst; rejects frozen / static-image virtual-cam feeds.
inline constexpr double kMinLiveFrameDiff = 0.35;

bool faceLargeEnough(int bx1, int by1, int bx2, int by2, int frame_width, int frame_height);

// Mean absolute luma difference (0..255) between two detected face crops
// normalized to a common 64x64 grid. Returns -1.0 on empty/invalid crops.
double meanFaceAbsDiff(const ImageRGB& a, int ax1, int ay1, int ax2, int ay2, const ImageRGB& b,
                       int bx1, int by1, int bx2, int by2);

struct PassiveBurstResult {
  bool passed = false;
  bool static_replay = false;
  float mean_spoof = 1.0f;
  float max_spoof = 1.0f;
  double max_frame_diff = 0.0;
  int frames_evaluated = 0;
};

// Pure decision logic for a 1..N frame passive anti-spoofing burst.
// Fails closed if empty, mismatched, or any score is non-finite.
PassiveBurstResult evaluatePassiveBurst(const std::vector<float>& spoof_scores,
                                        const std::vector<bool>& frame_spoof_flags,
                                        const std::vector<double>& frame_diffs, float threshold);

}  // namespace biopass
