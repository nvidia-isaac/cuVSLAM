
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
#include <functional>
#include <vector>

#include "camera/observation.h"
#include "camera/rig.h"
#include "common/isometry.h"
#include "common/types.h"
#include "common/vector_3t.h"
#include "params/field.h"
#include "profiler/profiler.h"
#include "profiler/profiler_enable.h"

namespace cuvslam::pnp {

struct PNPSettings {
  static PNPSettings LCSettings();
  static PNPSettings SLAMRansacSettings();
  static PNPSettings InertialSettings();

  bool recalculate_cov = true;
  float lambda = 1e-3;

  float huber = 2e-2;
  int32_t max_iteration = 13;

  bool filter_new_observations = true;
  int32_t max_obs_per_camera = 270;

  float point_z_thresh = 0.01f;

  bool verbose = false;

  int32_t min_observations = 13;

  float cost_thresh = 0.6;
};

inline constexpr params::FieldInfo kPNPSettingsFields[] = {
    params::Field<&PNPSettings::recalculate_cov>("recalculate_cov")
        .Tier(params::Tier::kFineTunable)
        .Doc("Whether to recompute the covariance matrix after a successful solve."),
    params::Field<&PNPSettings::lambda>("lambda")
        .Range(0, 1e6)
        .Tier(params::Tier::kFineTunable)
        .Doc("Levenberg-Marquardt damping factor."),
    params::Field<&PNPSettings::huber>("huber")
        .Range(0, 1e6)
        .Tier(params::Tier::kFineTunable)
        .Doc("Huber robustifier scale for reprojection residuals."),
    params::Field<&PNPSettings::max_iteration>("max_iteration")
        .Range(0, 1000)
        .Tier(params::Tier::kFineTunable)
        .Doc("Maximum Levenberg-Marquardt solver iterations."),
    params::Field<&PNPSettings::filter_new_observations>("filter_new_observations")
        .Tier(params::Tier::kFineTunable)
        .Doc("Whether to filter and sort observations to max_obs_per_camera, oldest tracks first."),
    params::Field<&PNPSettings::max_obs_per_camera>("max_obs_per_camera")
        .Range(1, 100000)
        .Tier(params::Tier::kFineTunable)
        .Doc("Maximum observations fed to the solver per camera."),
    params::Field<&PNPSettings::point_z_thresh>("point_z_thresh")
        .Tier(params::Tier::kFineTunable)
        .Doc("Minimum depth, in the camera frame, of a landmark the solver uses."),
    params::Field<&PNPSettings::verbose>("verbose").Tier(params::Tier::kDeveloper).Doc("Logs solver details."),
    params::Field<&PNPSettings::min_observations>("min_observations")
        .Range(0, 100000)
        .Tier(params::Tier::kFineTunable)
        .Doc("Minimum number of observations required to attempt a solve."),
    params::Field<&PNPSettings::cost_thresh>("cost_thresh")
        .Tier(params::Tier::kFineTunable)
        .Doc("Absolute convergence threshold: a solve succeeds when the final cost is below it or below the initial "
             "cost."),
};
static_assert(params::FieldCount<PNPSettings>() == std::size(kPNPSettingsFields));

class PNPSolver {
public:
  explicit PNPSolver(const camera::Rig& rig);

  // IN:  rig_from_world  - used as start guess
  // OUT: rig_from_world  - if success updated pose otherwise it has unpredicted behavior
  //      static_info_exp - information matrix for the static pose in exponential mapping form in
  //                        the world coordinate system
  bool solve(Isometry3T& rig_from_world, Matrix6T& static_info_exp,
             const std::vector<camera::Observation>& observations,
             const std::unordered_map<TrackId, Vector3T>& landmarks, const PNPSettings& settings) const;

private:
  float evaluate_cost(const Isometry3T& rig_from_world, const PNPSettings& settings) const;

  void build_hessian(const Isometry3T& rig_from_world, Matrix6T& H, Vector6T& rhs, const PNPSettings& settings) const;

  void build_camera_from_world(const Isometry3T& rig_from_world) const;

  using ObservationRef = std::reference_wrapper<const camera::Observation>;

  camera::Rig rig_;

  mutable std::vector<std::reference_wrapper<const Vector3T>> landmark_for_observation_;
  mutable std::vector<std::reference_wrapper<const camera::Observation>> observations_;
  mutable std::vector<std::vector<ObservationRef>> obs_per_camera_;
  mutable std::vector<Isometry3T> cam_from_w_;
  profiler::PnPProfiler::DomainHelper profiler_domain_ = profiler::PnPProfiler::DomainHelper("PNPSolver");
};

}  // namespace cuvslam::pnp
