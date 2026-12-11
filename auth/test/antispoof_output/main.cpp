// Checks how the MobileNetV3 and MiniFASv2 anti-spoofing outputs are turned
// into a spoof decision (face/antispoofing/antispoof_output.h). Exits non-zero
// on failure.

#include <cmath>
#include <cstdio>
#include <vector>

#include "antispoof_output.h"
#include "liveness_check.h"

namespace {

using biopass::AntiSpoofDecision;
using biopass::decodeMiniFasV2Output;
using biopass::decodeMobileNetV3Output;
using biopass::decodeSilentFasOutput;
using biopass::evaluatePassiveBurst;
using biopass::faceLargeEnough;
using biopass::fuseAntiSpoofDecisions;
using biopass::meanFaceAbsDiff;
using biopass::PassiveBurstResult;
using biopass::SilentFasCrop;
using biopass::silentFasCropBox;

int g_failures = 0;

void expect(bool cond, const char* what) {
  std::printf("[%s] %s\n", cond ? "PASS" : "FAIL", what);
  if (!cond) {
    g_failures++;
  }
}

constexpr float kThreshold = 0.8f;

AntiSpoofDecision decode(const std::vector<float>& out, float threshold = kThreshold) {
  return decodeMobileNetV3Output(out.data(), out.size(), threshold);
}

void testValidOutputs() {
  expect(!decode({0.1f, 0.9f}).spoof, "real face: {0.1, 0.9} is not spoof");
  expect(decode({0.9f, 0.1f}).spoof, "spoof above threshold: {0.9, 0.1} is spoof");
  expect(decode({0.8f, 0.2f}).spoof, "spoof at threshold: {0.8, 0.2} is spoof");
  expect(!decode({0.7f, 0.3f}).spoof, "spoof below threshold: {0.7, 0.3} is not spoof");
  expect(!decode({0.5f, 0.5f}).spoof, "tie below threshold is not spoof");
  expect(decode({0.5f, 0.5f}, 0.5f).spoof, "tie goes to the spoof class");
  expect(decode({0.1f, 0.9f}).valid && decode({0.9f, 0.1f}).valid, "probabilities are valid");
  expect(decode({0.4f, 0.6001f}).valid, "sum within tolerance is valid");
}

void testScoreIsSpoofProbability() {
  expect(decode({0.1f, 0.9f}).score == 0.1f, "real face: score is the spoof probability");
  expect(decode({0.9f, 0.1f}).score == 0.9f, "spoof face: score is the spoof probability");
}

// A model without a final Softmax: must not pass as real.
void expectFailClosed(const std::vector<float>& out, size_t size, const char* what) {
  const AntiSpoofDecision d = decodeMobileNetV3Output(out.data(), size, kThreshold);
  expect(!d.valid && d.spoof, what);
}

void testInvalidOutputsFailClosed() {
  expectFailClosed({2.3f, -1.1f}, 2, "raw logits {2.3, -1.1} fail closed");
  // softmax({0.6, -3.0}) = {0.97, 0.03}: read raw, 0.6 < threshold would pass.
  expectFailClosed({0.6f, -3.0f}, 2, "raw logits {0.6, -3.0} fail closed");
  expectFailClosed({0.3f, 0.3f}, 2, "values not summing to 1 fail closed");
  expectFailClosed({NAN, 0.5f}, 2, "NaN spoof value fails closed");
  expectFailClosed({0.5f, NAN}, 2, "NaN real value fails closed");
  expectFailClosed({INFINITY, 0.0f}, 2, "inf fails closed");
  expectFailClosed({0.9f, 0.1f}, 1, "one value fails closed");
  expectFailClosed({0.0f, 1.0f, 0.0f}, 3, "three values fail closed");
  expectFailClosed({}, 0, "empty output fails closed");
}

AntiSpoofDecision decodeMiniFas(const std::vector<float>& out, float threshold = kThreshold) {
  return decodeMiniFasV2Output(out.data(), out.size(), threshold);
}

void testMiniFasV2ValidOutputs() {
  // Logits: index 0 = real, index 1 = spoof. softmax({0, 2})[1] = 0.8808.
  const AntiSpoofDecision spoof = decodeMiniFas({0.0f, 2.0f});
  expect(spoof.valid && spoof.spoof, "minifasv2: {0, 2} is spoof");
  expect(std::fabs(spoof.score - 0.880797f) < 1e-5f, "minifasv2: score is softmax spoof prob");
  const AntiSpoofDecision real = decodeMiniFas({2.0f, 0.0f});
  expect(real.valid && !real.spoof, "minifasv2: {2, 0} is real");
  expect(std::fabs(real.score - 0.119203f) < 1e-5f, "minifasv2: real score is spoof prob");
  expect(!decodeMiniFas({0.0f, 0.0f}).spoof, "minifasv2: 0.5 below threshold is real");
  expect(decodeMiniFas({0.0f, 0.0f}, 0.5f).spoof, "minifasv2: prob == threshold is spoof");
  expect(decodeMiniFas({0.0f, 100.0f}).spoof, "minifasv2: large spoof logit is stable");
  expect(!decodeMiniFas({100.0f, 0.0f}).spoof, "minifasv2: large real logit is stable");
  expect(decodeMiniFas({-3.0f, 5.0f}).valid, "minifasv2: finite logits are valid");
}

void expectMiniFasFailClosed(const std::vector<float>& out, size_t size, const char* what) {
  const AntiSpoofDecision d = decodeMiniFasV2Output(out.data(), size, kThreshold);
  expect(!d.valid && d.spoof && d.score == 1.0f, what);
}

void testMiniFasV2InvalidOutputsFailClosed() {
  expectMiniFasFailClosed({NAN, 0.0f}, 2, "minifasv2: NaN real logit fails closed");
  expectMiniFasFailClosed({0.0f, NAN}, 2, "minifasv2: NaN spoof logit fails closed");
  expectMiniFasFailClosed({INFINITY, 0.0f}, 2, "minifasv2: +inf real logit fails closed");
  expectMiniFasFailClosed({-INFINITY, 0.0f}, 2, "minifasv2: -inf real logit fails closed");
  expectMiniFasFailClosed({0.0f, INFINITY}, 2, "minifasv2: +inf spoof logit fails closed");
  expectMiniFasFailClosed({5.0f, -5.0f}, 1, "minifasv2: one value fails closed");
  expectMiniFasFailClosed({5.0f, -5.0f, 0.0f}, 3, "minifasv2: three values fail closed");
  expectMiniFasFailClosed({}, 0, "minifasv2: empty output fails closed");
}

AntiSpoofDecision decodeSilentFas(const std::vector<float>& out, float threshold) {
  return decodeSilentFasOutput(out.data(), out.size(), threshold);
}

void testSilentFasOutputAndCrop() {
  // 3-class logits: [paper, real, screen]; index 1 is real.
  const AntiSpoofDecision real = decodeSilentFas({-2.0f, 3.0f, -2.0f}, 0.5f);
  expect(real.valid && !real.spoof && real.score < 0.05f, "silentfas: strong real passes");

  const AntiSpoofDecision screen = decodeSilentFas({-1.0f, -1.0f, 3.0f}, 0.5f);
  expect(screen.valid && screen.spoof && screen.score > 0.9f, "silentfas: screen spoof fails");

  const AntiSpoofDecision paper = decodeSilentFas({2.0f, 1.0f, -2.0f}, 0.8f);
  expect(paper.valid && paper.spoof, "silentfas: paper beating real fails even below threshold");

  const AntiSpoofDecision bad_size = decodeSilentFas({0.0f, 1.0f}, 0.5f);
  expect(!bad_size.valid && bad_size.spoof && bad_size.score == 1.0f,
         "silentfas: 2 values fail closed");
  const AntiSpoofDecision bad_nan = decodeSilentFas({0.0f, NAN, 0.0f}, 0.5f);
  expect(!bad_nan.valid && bad_nan.spoof && bad_nan.score == 1.0f, "silentfas: NaN fails closed");
  const AntiSpoofDecision bad_thresh = decodeSilentFas({-2.0f, 3.0f, -2.0f}, NAN);
  expect(!bad_thresh.valid && bad_thresh.spoof && bad_thresh.score == 1.0f,
         "silentfas: NaN threshold fails closed");

  // Centered 100x100 face in 1280x720 scaled by 2.7 -> 270x270 centered around (640, 360).
  const SilentFasCrop centered = silentFasCropBox(1280, 720, 590, 310, 690, 410, 2.7f);
  expect(centered.x1 == 505 && centered.y1 == 225 && centered.x2 == 776 && centered.y2 == 496,
         "silentfas crop: centered 2.7x box");

  // Near top-left edge: shifts right/down to preserve context size inside frame.
  const SilentFasCrop corner = silentFasCropBox(640, 480, 10, 10, 110, 110, 2.7f);
  expect(corner.x1 == 0 && corner.y1 == 0 && corner.x2 > 260 && corner.y2 > 260,
         "silentfas crop: corner shifts inside frame");

  // Fusion: both low passes, high single-scale spike rejects, invalid fails closed.
  const AntiSpoofDecision ok =
      fuseAntiSpoofDecisions({{true, false, 0.05f}, {true, false, 0.10f}}, 0.5f);
  expect(ok.valid && !ok.spoof && std::fabs(ok.score - 0.075f) < 1e-5f,
         "ensemble fusion: two real scores pass with mean");
  const AntiSpoofDecision spike =
      fuseAntiSpoofDecisions({{true, false, 0.05f}, {true, true, 0.90f}}, 0.5f);
  expect(spike.valid && spike.spoof, "ensemble fusion: confident spoof on one scale rejects");
  const AntiSpoofDecision votes_spoof =
      fuseAntiSpoofDecisions({{true, true, 0.65f}, {true, true, 0.65f}}, 0.8f);
  expect(votes_spoof.valid && votes_spoof.spoof,
         "ensemble fusion: per-model spoof votes reject even below default 0.8 threshold");
  const AntiSpoofDecision high_thresh_spike =
      fuseAntiSpoofDecisions({{true, false, 0.55f}, {true, false, 0.96f}}, 0.85f);
  expect(high_thresh_spike.valid && high_thresh_spike.spoof,
         "ensemble fusion: spike guard stays below 1.0 at high thresholds");
  const AntiSpoofDecision bad =
      fuseAntiSpoofDecisions({{true, false, 0.05f}, {false, true, 1.0f}}, 0.5f);
  expect(!bad.valid && bad.spoof, "ensemble fusion: invalid member fails closed");
  const AntiSpoofDecision bad_nan_t =
      fuseAntiSpoofDecisions({{true, false, 0.05f}, {true, false, 0.05f}}, NAN);
  expect(!bad_nan_t.valid && bad_nan_t.spoof, "ensemble fusion: NaN threshold fails closed");
}

void testFaceSizeAndPassiveBurst() {
  // Real face at 480p (135x177) and 720p (240x320) pass; phone 33x44 fails.
  expect(faceLargeEnough(265, 151, 400, 328, 640, 480), "face size: 135x177 at 480p passes");
  expect(faceLargeEnough(500, 180, 740, 500, 1280, 720), "face size: 240x320 at 720p passes");
  expect(!faceLargeEnough(240, 328, 273, 372, 640, 480), "face size: 33x44 phone spoof fails");
  expect(!faceLargeEnough(500, 300, 580, 400, 1280, 720), "face size: 80x100 (<16% of 720p) fails");
  expect(faceLargeEnough(0, 0, 8, 8, 8, 8), "face size: synthetic 8x8 fixture passes");

  // Inter-frame difference: identical frames = 0, shifted intensity > 0.
  ImageRGB a(100, 100);
  ImageRGB b(100, 100);
  std::fill(a.data.begin(), a.data.end(), 100);
  std::fill(b.data.begin(), b.data.end(), 100);
  expect(meanFaceAbsDiff(a, 10, 10, 90, 90, b, 10, 10, 90, 90) == 0.0,
         "frame diff: identical crops give 0");
  std::fill(b.data.begin(), b.data.end(), 105);
  expect(std::fabs(meanFaceAbsDiff(a, 10, 10, 90, 90, b, 10, 10, 90, 90) - 5.0) < 0.01,
         "frame diff: uniform delta +5 gives 5.0");

  // Passive burst: live scores + non-zero motion pass; frozen stream fails; spoof fails.
  const PassiveBurstResult live =
      evaluatePassiveBurst({0.02f, 0.04f, 0.03f}, {false, false, false}, {1.8, 2.1}, 0.5f);
  expect(live.passed && !live.static_replay && live.frames_evaluated == 3,
         "passive burst: live real burst passes");
  const PassiveBurstResult frozen =
      evaluatePassiveBurst({0.02f, 0.02f, 0.02f}, {false, false, false}, {0.0, 0.0}, 0.5f);
  expect(!frozen.passed && frozen.static_replay, "passive burst: frozen identical stream rejected");
  const PassiveBurstResult spoof =
      evaluatePassiveBurst({0.05f, 0.85f, 0.10f}, {false, true, false}, {2.0, 2.5}, 0.5f);
  expect(!spoof.passed && !spoof.static_replay,
         "passive burst: strong spoof spike on one frame rejected");
  const PassiveBurstResult majority_spoof =
      evaluatePassiveBurst({0.65f, 0.68f, 0.70f}, {true, true, true}, {2.0, 2.5}, 0.8f);
  expect(!majority_spoof.passed && !majority_spoof.static_replay,
         "passive burst: majority per-frame spoof flags reject even below 0.8 threshold");
  const PassiveBurstResult missing_diffs =
      evaluatePassiveBurst({0.02f, 0.03f, 0.02f}, {false, false, false}, {}, 0.5f);
  expect(!missing_diffs.passed, "passive burst: missing frame_diffs fails closed");
  const PassiveBurstResult high_thresh_spike =
      evaluatePassiveBurst({0.10f, 0.96f, 0.10f}, {false, true, false}, {2.0, 2.5}, 0.85f);
  expect(!high_thresh_spike.passed,
         "passive burst: spike guard stays below 1.0 at high thresholds");
}

}  // namespace

int main() {
  testValidOutputs();
  testScoreIsSpoofProbability();
  testInvalidOutputsFailClosed();
  testMiniFasV2ValidOutputs();
  testMiniFasV2InvalidOutputsFailClosed();
  testSilentFasOutputAndCrop();
  testFaceSizeAndPassiveBurst();
  if (g_failures > 0) {
    std::printf("%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("all passed\n");
  return 0;
}
