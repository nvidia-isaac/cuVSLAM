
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

#include <string>
#include <vector>

#include "cuvslam/cuvslam2.h"
#include "odometry/svo_config.h"

namespace cuvslam {

// Writes the rig and the odometry parameters into the EDEX header of a dump; the header's "params" object holds them.
void DumpConfiguration(const std::string& input_dump_root_dir, const Rig& rig, const odom::Settings& settings,
                       const std::vector<ParamValue>& params);

void DumpTrackCall(const std::string& input_dump_root_dir, size_t frame_id, const std::vector<Image>& images,
                   const std::vector<Image>& masks = {}, const std::vector<Image>& depths = {});

void DumpRegisterImuMeasurementCall(const std::string& input_dump_root_dir, const ImuMeasurement& data);

}  // namespace cuvslam
