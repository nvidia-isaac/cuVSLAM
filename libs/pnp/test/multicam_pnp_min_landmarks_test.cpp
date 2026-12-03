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

#include <unordered_map>
#include <vector>

#include "camera/observation.h"
#include "camera/rig.h"
#include "common/include_gtest.h"
#include "pnp/multicam_pnp.h"

namespace cuvslam::pnp {
namespace {

// Stereo rig (camera 1 is 5 cm along +X); PnP works in normalized coordinates, so no intrinsics are needed.
camera::Rig MakeStereoRig() {
  camera::Rig rig;
  rig.num_cameras = 2;
  rig.camera_from_rig[0] = Isometry3T::Identity();
  rig.camera_from_rig[1] = Isometry3T::Identity();
  rig.camera_from_rig[1].translation() = Vector3T(-0.05f, 0.f, 0.f);
  return rig;
}

struct Scene {
  std::vector<camera::Observation> observations;
  std::unordered_map<TrackId, Vector3T> landmarks;
};

// `num_landmarks` points seen by both cameras of a rig at the world origin, plus `num_untriangulated`
// observed tracks that have no 3D landmark.
Scene MakeScene(const camera::Rig& rig, int num_landmarks, int num_untriangulated) {
  Scene scene;
  TrackId id = 0;
  for (int i = 0; i < num_landmarks + num_untriangulated; ++i, ++id) {
    const Vector3T p(0.1f * static_cast<float>(i % 7) - 0.3f, 0.05f * static_cast<float>(i % 5) - 0.1f,
                     1.f + 0.1f * static_cast<float>(i % 3));
    for (CameraId cam_id = 0; cam_id < 2; ++cam_id) {
      const Vector3T c = rig.camera_from_rig[cam_id] * p;
      scene.observations.emplace_back(cam_id, id, Vector2T(c.x() / c.z(), c.y() / c.z()), Matrix2T::Identity());
    }
    if (i < num_landmarks) {
      scene.landmarks[id] = p;
    }
  }
  return scene;
}

bool Solve(const camera::Rig& rig, const Scene& scene, int min_landmarks) {
  PNPSolver solver(rig);
  PNPSettings settings;
  settings.min_landmarks = min_landmarks;
  Isometry3T rig_from_world = Isometry3T::Identity();
  Matrix6T info;
  return solver.solve(rig_from_world, info, scene.observations, scene.landmarks, settings);
}

TEST(PnpMinLandmarks, DisabledByDefault) {
  EXPECT_EQ(PNPSettings{}.min_landmarks, 0);
  const camera::Rig rig = MakeStereoRig();
  EXPECT_TRUE(Solve(rig, MakeScene(rig, 10, 0), 0));
}

TEST(PnpMinLandmarks, FailsBelowMinimum) {
  const camera::Rig rig = MakeStereoRig();
  const Scene scene = MakeScene(rig, 10, 0);  // 10 landmarks, 20 observations
  EXPECT_FALSE(Solve(rig, scene, 15));
  EXPECT_TRUE(Solve(rig, scene, 10));
}

TEST(PnpMinLandmarks, CountsOnlyObservationsWithLandmarks) {
  const camera::Rig rig = MakeStereoRig();
  // 200 observations pass min_observations, but only 5 of the tracks have a 3D landmark.
  const Scene scene = MakeScene(rig, 5, 95);
  EXPECT_FALSE(Solve(rig, scene, 15));
  EXPECT_TRUE(Solve(rig, MakeScene(rig, 20, 95), 15));
}

TEST(PnpMinLandmarks, NegativeMinimumIsRejected) {
  const camera::Rig rig = MakeStereoRig();
  EXPECT_FALSE(Solve(rig, MakeScene(rig, 20, 0), -1));
}

}  // namespace
}  // namespace cuvslam::pnp
