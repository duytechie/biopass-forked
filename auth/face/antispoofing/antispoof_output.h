#pragma once

#include <cstddef>
#include <vector>

namespace biopass {

struct AntiSpoofDecision {
  // False when the output tensor has the wrong size or invalid values.
  bool valid;
  bool spoof;
  // Spoof probability in [0, 1]; 1 when the output is invalid.
  float score;
};

// Interprets the MobileNetV3 anti-spoofing output: two probabilities from a
// final Softmax, index 0 = spoof, index 1 = real. Spoof iff the spoof class
// wins (ties count as spoof) and its probability >= threshold.
//
// Fails closed: wrong size, NaN/inf, values outside [0, 1] or not summing to
// 1 (e.g. raw logits from a model without Softmax) give valid = false and
// spoof = true.
AntiSpoofDecision decodeMobileNetV3Output(const float* data, size_t size, float threshold);

// Interprets the MiniFASv2 anti-spoofing output: two raw logits, index 0 =
// real, index 1 = spoof. Spoof iff softmax spoof probability >= threshold.
//
// Fails closed: wrong size or NaN/inf logits give valid = false and
// spoof = true.
AntiSpoofDecision decodeMiniFasV2Output(const float* data, size_t size, float threshold);

// Interprets Silent-Face-Anti-Spoofing (Minivision MiniFASNetV2 / V1SE)
// 3-class raw logits: index 0 = paper spoof, index 1 = real, index 2 = screen
// spoof. Spoof probability is 1 - softmax[1]. Real must strictly beat both
// spoof classes and keep spoof probability < threshold.
//
// Fails closed: wrong size or NaN/inf logits give valid = false and
// spoof = true.
AntiSpoofDecision decodeSilentFasOutput(const float* data, size_t size, float threshold);

// Half-open crop rectangle [x1, x2) x [y1, y2) matching Minivision's
// boundary-shifted get_new_box crop for Silent-Face-Anti-Spoofing.
struct SilentFasCrop {
  int x1 = 0;
  int y1 = 0;
  int x2 = 0;
  int y2 = 0;
};

SilentFasCrop silentFasCropBox(int src_w, int src_h, int bx1, int by1, int bx2, int by2,
                               float scale);

// Fuses decisions from one or more anti-spoofing models (e.g. 2.7x + 4.0x
// multi-scale ensemble). Fails closed if empty, threshold is non-finite, or any
// model output is invalid. For multiple models, marks spoof if at least half
// vote spoof, the mean score >= threshold, or any single scale spikes to
// >= min(0.95, threshold + 0.15).
AntiSpoofDecision fuseAntiSpoofDecisions(const std::vector<AntiSpoofDecision>& decisions,
                                         float threshold);

}  // namespace biopass
