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

#include <algorithm>
#include <vector>

#include "camera/observation.h"
#include "camera/rig.h"
#include "common/include_gtest.h"
#include "pipelines/landmark_bounds.h"
#include "pipelines/triangulator.h"

namespace cuvslam::pipelines {
namespace {

constexpr float kBaseline = 0.05f;

// Rectified stereo rig: camera 0 is the rig origin, camera 1 sits kBaseline along +X. The triangulator only uses
// normalized coordinates, so no intrinsics are needed.
camera::Rig MakeStereoRig() {
  camera::Rig rig;
  rig.num_cameras = 2;
  rig.camera_from_rig[0] = Isometry3T::Identity();
  rig.camera_from_rig[1] = Isometry3T::Identity();
  rig.camera_from_rig[1].translation() = Vector3T(-kBaseline, 0.f, 0.f);
  return rig;
}

// Both stereo observations of a world point seen from a rig at the world origin.
void AddStereoObservations(const camera::Rig& rig, TrackId id, const Vector3T& point_world,
                           std::vector<camera::Observation>& observations) {
  for (CameraId cam_id = 0; cam_id < 2; ++cam_id) {
    const Vector3T p = rig.camera_from_rig[cam_id] * point_world;
    observations.emplace_back(cam_id, id, Vector2T(p.x() / p.z(), p.y() / p.z()), Matrix2T::Identity());
  }
}

std::vector<TrackId> Ids(const std::vector<Landmark>& landmarks) {
  std::vector<TrackId> ids;
  for (const auto& landmark : landmarks) {
    ids.push_back(landmark.id);
  }
  std::sort(ids.begin(), ids.end());
  return ids;
}

TEST(LandmarkBounds, EmptyBoundsKeepEverything) { EXPECT_TRUE(IsInsideLandmarkBounds({}, Vector3T(1e6f, -1e6f, 0.f))); }

TEST(LandmarkBounds, CornersAreInclusiveAndBoxesAreUnited) {
  const LandmarkBounds bounds = {{Vector3T(0.f, 0.f, 0.f), Vector3T(1.f, 1.f, 1.f)},
                                 {Vector3T(5.f, 5.f, 5.f), Vector3T(6.f, 6.f, 6.f)}};
  EXPECT_TRUE(IsInsideLandmarkBounds(bounds, Vector3T(0.f, 0.f, 0.f)));
  EXPECT_TRUE(IsInsideLandmarkBounds(bounds, Vector3T(1.f, 1.f, 1.f)));
  EXPECT_TRUE(IsInsideLandmarkBounds(bounds, Vector3T(5.5f, 5.5f, 5.5f)));
  EXPECT_FALSE(IsInsideLandmarkBounds(bounds, Vector3T(1.01f, 0.5f, 0.5f)));
  EXPECT_FALSE(IsInsideLandmarkBounds(bounds, Vector3T(3.f, 3.f, 3.f)));
}

TEST(LandmarkBounds, TriangulatorDropsLandmarksOutsideBounds) {
  const camera::Rig rig = MakeStereoRig();
  std::vector<camera::Observation> observations;
  AddStereoObservations(rig, 1, Vector3T(0.1f, 0.f, 1.f), observations);    // inside
  AddStereoObservations(rig, 2, Vector3T(-0.2f, 0.1f, 3.f), observations);  // beyond z = 1.5
  const LandmarkBounds bounds = {{Vector3T(-1.f, -1.f, 0.5f), Vector3T(1.f, 1.f, 1.5f)}};

  MulticamTriangulator triangulator(rig);
  const auto landmarks = triangulator.triangulate(Isometry3T::Identity(), observations, bounds);

  ASSERT_EQ(Ids(landmarks), std::vector<TrackId>({1}));
  EXPECT_LT((landmarks[0].point_w - Vector3T(0.1f, 0.f, 1.f)).norm(), 1e-3f);
}

TEST(LandmarkBounds, TriangulatorWithoutBoundsKeepsAll) {
  const camera::Rig rig = MakeStereoRig();
  std::vector<camera::Observation> observations;
  AddStereoObservations(rig, 1, Vector3T(0.1f, 0.f, 1.f), observations);
  AddStereoObservations(rig, 2, Vector3T(-0.2f, 0.1f, 3.f), observations);

  MulticamTriangulator triangulator(rig);
  EXPECT_EQ(Ids(triangulator.triangulate(Isometry3T::Identity(), observations)), std::vector<TrackId>({1, 2}));
}

TEST(LandmarkBounds, DroppedTrackIsRetriedOnNextKeyframe) {
  const camera::Rig rig = MakeStereoRig();
  std::vector<camera::Observation> observations;
  AddStereoObservations(rig, 1, Vector3T(0.1f, 0.f, 1.f), observations);
  AddStereoObservations(rig, 2, Vector3T(-0.2f, 0.1f, 3.f), observations);

  MulticamTriangulator triangulator(rig);
  const LandmarkBounds near_box = {{Vector3T(-1.f, -1.f, 0.5f), Vector3T(1.f, 1.f, 1.5f)}};
  ASSERT_EQ(Ids(triangulator.triangulate(Isometry3T::Identity(), observations, near_box)), std::vector<TrackId>({1}));

  // Next keyframe with wider bounds: track 2 was not marked triangulated, so it is accepted now;
  // track 1 is already triangulated and is not returned again.
  const LandmarkBounds wide_box = {{Vector3T(-1.f, -1.f, 0.5f), Vector3T(1.f, 1.f, 5.f)}};
  EXPECT_EQ(Ids(triangulator.triangulate(Isometry3T::Identity(), observations, wide_box)), std::vector<TrackId>({2}));
}

}  // namespace
}  // namespace cuvslam::pipelines
