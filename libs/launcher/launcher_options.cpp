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

#include "launcher/launcher_options.h"

#include "params/schema.h"

namespace cuvslam::launcher {

const params::Index& ParamIndex() {
  static const odom::Settings kOdometryDefaults;
  static const slam::AsyncSlamOptions kSlamDefaults;
  static const params::Index kIndex(params::Catalog{
      params::MakeRoot("odometry", odom::kSettingsFields, &kOdometryDefaults),
      params::MakeRoot("slam", slam::kAsyncSlamOptionsFields, &kSlamDefaults),
  });
  return kIndex;
}

std::string ParamHelp(std::string_view subtree) { return params::HelpText(ParamIndex().GetCatalog(), subtree); }

}  // namespace cuvslam::launcher
