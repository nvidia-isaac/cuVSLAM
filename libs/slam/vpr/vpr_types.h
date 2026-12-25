/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
 *
 * NVIDIA software released under the NVIDIA Community License is intended to be used to enable
 * the further development of AI and robotics technologies. Such software has been designed, tested,
 * and optimized for use with NVIDIA hardware, and this License grants permission to use the software
 * solely with such hardware.
 * Subject to the terms of this License, NVIDIA confirms that you are free to commercially use,
 * modify, and distribute the software with NVIDIA hardware. NVIDIA does not claim ownership of any
 * outputs generated using the software or derivative works thereof. Any code contributions that you
 * share with NVIDIA are licensed to NVIDIA as feedback under this License and may be incorporated
 * in future releases without notice or attribution.
 * By using, reproducing, modifying, distributing, performing, or displaying any portion or element
 * of the software or derivative works thereof, you agree to be bound by this License.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "params/field.h"
#include "slam/common/slam_common.h"

namespace cuvslam::slam::vpr {

/// 8 bit grayscale image; always owns a copy of its pixels.
struct VprImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> row;  ///< row major pixels, size() == width * height

  bool Empty() const { return width <= 0 || height <= 0 || row.size() != static_cast<size_t>(width) * height; }
};

struct VprOptions {
  /// Run place recognition (AnyLoc: VLAD over DINOv2 patch features).
  bool enabled = false;

  /// Min similarity in [0, 1] to report a match; tuned on KITTI 07 to favor precision over recall.
  float score_threshold = 0.68f;

  /// Ratio test vs. the best match elsewhere on the trajectory; 0 disables.
  float ratio_threshold = 0.f;

  /// Backend model file: the AnyLoc TensorRT engine.
  std::string model_path;

  /// Number of VLAD cluster centers AnyLoc fits.
  int vocabulary_size = 32;

  /// Vocabulary file VocabularyBuilder wrote; empty fits one per session.
  std::string vocabulary_path;

  /// Frames mapped before a session fits its vocabulary; queries miss until then.
  size_t min_training_keyframes = 10;

  /// Most frames a session's vocabulary is fitted to; it fits early once it holds more.
  size_t max_training_keyframes = 100;

  /// Max frames kept in the map; 0 means unlimited.
  uint32_t max_entries = 0;
};

inline constexpr params::FieldInfo kVprOptionsFields[] = {
    params::Field<&VprOptions::enabled>("enabled")
        .Tier(params::Tier::kPublic)
        .Doc("Enables visual place recognition; needs a TensorRT build, slam.use_gpu and slam.vpr_options.model_path."),
    params::Field<&VprOptions::score_threshold>("score_threshold")
        .Range(0, 1)
        .Tier(params::Tier::kPublic)
        .Doc("Lowest similarity at which place recognition reports a match."),
    params::Field<&VprOptions::ratio_threshold>("ratio_threshold")
        .Range(0, 1)
        .Tier(params::Tier::kDeveloper)
        .Doc("Ratio test against the best match elsewhere on the trajectory; 0 disables it."),
    params::Field<&VprOptions::model_path>("model_path").Tier(params::Tier::kPublic).Doc("The AnyLoc TensorRT engine."),
    params::Field<&VprOptions::vocabulary_size>("vocabulary_size")
        .Range(1, 1e6)
        .Tier(params::Tier::kDeveloper)
        .Doc("VLAD cluster centers that AnyLoc fits."),
    params::Field<&VprOptions::vocabulary_path>("vocabulary_path")
        .Tier(params::Tier::kPublic)
        .Doc("A vocabulary file VprVocabularyBuilder wrote; empty fits one per session."),
    params::Field<&VprOptions::min_training_keyframes>("min_training_keyframes")
        .Range(1, 1e9)
        .Tier(params::Tier::kPublic)
        .Doc("Keyframes a session maps before it fits its own vocabulary."),
    params::Field<&VprOptions::max_training_keyframes>("max_training_keyframes")
        .Range(1, 1e9)
        .Tier(params::Tier::kPublic)
        .Doc("Most keyframes a session fits its own vocabulary to."),
    params::Field<&VprOptions::max_entries>("max_entries")
        .Tier(params::Tier::kDeveloper)
        .Doc("Most frames kept in the place recognition map; 0 means no limit."),
};
static_assert(params::FieldCount<VprOptions>() == std::size(kVprOptionsFields));

struct VprMatch {
  bool found = false;                      ///< passed the score and ratio tests
  KeyFrameId node_id = InvalidKeyFrameId;  ///< matched pose graph node
  float score = 0.f;                       ///< similarity in [0, 1]
};

}  // namespace cuvslam::slam::vpr
