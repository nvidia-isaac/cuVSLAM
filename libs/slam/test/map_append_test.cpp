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

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "camera/camera.h"
#include "common/include_gtest.h"
#include "slam/map/descriptor/st_descriptor_ops.h"
#include "slam/map/pose_graph/pose_graph.h"
#include "slam/map/pose_graph/pose_graph_hypothesis.h"
#include "slam/map/spatial_index/lsi_grid.h"

namespace test::slam {
using namespace cuvslam;
using namespace cuvslam::slam;

namespace {

Isometry3T Translation(float x, float y, float z) {
  Isometry3T pose = Isometry3T::Identity();
  pose.translation() = Vector3T(x, y, z);
  return pose;
}

// A chain of `count` keyframes; keyframe i has landmark i + 100 and an edge i-1 -> i of statistic (i, i / 10).
void BuildChain(PoseGraph& graph, const PoseGraphHypothesis& hypothesis, int count, const std::string& name) {
  const Matrix6T covariance = Matrix6T::Identity() * 0.01f;
  for (int i = 0; i < count; ++i) {
    PoseGraphKeyframeInfo info;
    info.timestamp_ns = 1000 + i;
    const Isometry3T relative = Translation(0.5f + static_cast<float>(i), 0.f, 0.f);
    const PoseGraphEdgeStat stat{static_cast<size_t>(i), static_cast<float>(i) / 10.f};
    const KeyFrameId keyframe_id =
        graph.AddKeyframe(hypothesis, i == 0 ? nullptr : &relative, i == 0 ? nullptr : &covariance,
                          name + std::to_string(i), info, &stat);
    ASSERT_TRUE(graph.AddLandmarkRelation(static_cast<LandmarkId>(100 + i), keyframe_id));
  }
}

struct EdgeRecord {
  Isometry3T from_to;
  Matrix6T covariance;
};

std::map<std::pair<KeyFrameId, KeyFrameId>, EdgeRecord> Edges(const PoseGraph& graph) {
  std::map<std::pair<KeyFrameId, KeyFrameId>, EdgeRecord> edges;
  graph.QueryEdges([&](KeyFrameId from, KeyFrameId to, const Isometry3T& from_to, const Matrix6T& covariance) {
    edges[{from, to}] = {from_to, covariance};
    return true;
  });
  return edges;
}

}  // namespace

TEST(PoseGraphAppend, CopiesKeyframesAndEdgesWithShiftedIds) {
  PoseGraphHypothesis hypothesis;
  PoseGraph target;
  PoseGraph other;
  BuildChain(target, hypothesis, 2, "t");
  BuildChain(other, hypothesis, 3, "o");

  constexpr KeyFrameId kKeyframeOffset = 10;
  constexpr LandmarkId kLandmarkOffset = 1000;
  ASSERT_TRUE(target.AppendFrom(other, kKeyframeOffset, kLandmarkOffset));

  EXPECT_EQ(target.GetKeyframeCount(), 5u);
  EXPECT_EQ(target.GetNextKeyframeId(), kKeyframeOffset + other.GetNextKeyframeId());
  for (KeyFrameId id = 0; id < 3; ++id) {
    const PoseGraphKeyFrame& source = other.GetKeyframe(id);
    const PoseGraphKeyFrame& copy = target.GetKeyframe(id + kKeyframeOffset);
    EXPECT_EQ(copy.frame_information, source.frame_information);
    EXPECT_EQ(copy.keyframe_info.timestamp_ns, source.keyframe_info.timestamp_ns);
    ASSERT_EQ(copy.landmarks.size(), source.landmarks.size());
    EXPECT_EQ(copy.landmarks[0], source.landmarks[0] + kLandmarkOffset);
  }
  // the target's own keyframes are untouched
  EXPECT_EQ(target.GetKeyframe(1).frame_information, "t1");
  EXPECT_EQ(target.GetKeyframe(1).landmarks, std::vector<LandmarkId>{101});

  const auto target_edges = Edges(target);
  const auto other_edges = Edges(other);
  ASSERT_EQ(target_edges.size(), 1 + other_edges.size());
  for (const auto& [key, edge] : other_edges) {
    const std::pair<KeyFrameId, KeyFrameId> shifted{key.first + kKeyframeOffset, key.second + kKeyframeOffset};
    ASSERT_EQ(target_edges.count(shifted), 1u);
    EXPECT_TRUE(target_edges.at(shifted).from_to.matrix().isApprox(edge.from_to.matrix()));
    EXPECT_TRUE(target_edges.at(shifted).covariance.isApprox(edge.covariance));
    const PoseGraphEdgeStat* stat = target.GetEdgeStatistic(shifted.first, shifted.second);
    const PoseGraphEdgeStat* source_stat = other.GetEdgeStatistic(key.first, key.second);
    ASSERT_NE(stat, nullptr);
    ASSERT_NE(source_stat, nullptr);
    EXPECT_EQ(stat->tracks3d_number, source_stat->tracks3d_number);
    EXPECT_FLOAT_EQ(stat->square_reprojection_errors, source_stat->square_reprojection_errors);
  }
  // the edge bookkeeping works for appended keyframes
  size_t edges_of_middle = 0;
  target.QueryKeyframeEdges(kKeyframeOffset + 1,
                            [&](KeyFrameId, KeyFrameId, const Isometry3T&, const Matrix6T&) { ++edges_of_middle; });
  EXPECT_EQ(edges_of_middle, 2u);

  KeyFrameId head = InvalidKeyFrameId;
  ASSERT_TRUE(target.GetHeadKeyframe(head));
  EXPECT_EQ(head, 1u);  // the target keeps its own head
}

TEST(PoseGraphAppend, EmptyTargetTakesTheHeadOfTheAppendedGraph) {
  PoseGraphHypothesis hypothesis;
  PoseGraph target;
  PoseGraph other;
  BuildChain(other, hypothesis, 3, "o");
  ASSERT_TRUE(target.AppendFrom(other, 0, 0));
  KeyFrameId head = InvalidKeyFrameId;
  ASSERT_TRUE(target.GetHeadKeyframe(head));
  EXPECT_EQ(head, 2u);
  EXPECT_EQ(Edges(target).size(), Edges(other).size());
}

TEST(PoseGraphAppend, RefusesAnOffsetThatWouldCollide) {
  PoseGraphHypothesis hypothesis;
  PoseGraph target;
  PoseGraph other;
  BuildChain(target, hypothesis, 2, "t");
  BuildChain(other, hypothesis, 3, "o");
  EXPECT_FALSE(target.AppendFrom(other, 1, 0));
  EXPECT_EQ(target.GetKeyframeCount(), 2u);
  EXPECT_EQ(Edges(target).size(), 1u);
}

namespace {

// LSIGrid with its landmarks open to the test.
class AppendGrid : public LSIGrid {
public:
  using LSIGrid::LSIGrid;
  using LSIGrid::staged_landmarks_;
};

class LandmarkAppend : public ::testing::Test {
protected:
  void SetUp() override {
    camera_ = camera::CreateCameraModel(Vector2T(640, 480), Vector2T(320, 320), Vector2T(320, 240),
                                        Distortion::Model::Pinhole, nullptr, 0);
    rig_.intrinsics[0] = camera_.get();
    rig_.num_cameras = 1;
    rig_.camera_from_rig[0].setIdentity();
  }

  // A landmark with a descriptor, observed by two keyframes, linked to keyframe 0 (xyz given in its space).
  static LandmarkId AddLandmark(AppendGrid& grid, const PoseGraphHypothesis& hypothesis, const Vector3T& xyz_in_kf0) {
    FeatureDescriptor fd;
    fd.pull_memory = std::make_shared<IFeatureDescriptor>();
    const LandmarkId id = grid.AddLandmark(fd, 42);
    const Vector3T xyz = xyz_in_kf0;
    grid.AddLandmarkRelation(id, 0, &xyz, Vector2T(0.1f, 0.2f), hypothesis);
    grid.AddLandmarkRelation(id, 1, nullptr, Vector2T(-0.1f, 0.3f), hypothesis);
    grid.AddLandmarkProbeStatistic(id, LP_SOLVER_OK);
    return id;
  }

  STDescriptorOps ops_{20, 0};
  std::unique_ptr<camera::ICameraModel> camera_;
  camera::Rig rig_;
};

}  // namespace

TEST_F(LandmarkAppend, CopiesLandmarksWithShiftedIdsKeepingKeyframeSpaceData) {
  PoseGraphHypothesis hypothesis;
  hypothesis.SetKeyframePose(0, Translation(1.f, 0.f, 0.f));
  hypothesis.SetKeyframePose(1, Translation(2.f, 0.f, 0.f));
  AppendGrid target(ops_, rig_, 0.25f, 0);
  AppendGrid other(ops_, rig_, 0.25f, 0);
  const LandmarkId target_id = AddLandmark(target, hypothesis, Vector3T(0.f, 0.f, 3.f));
  AddLandmark(other, hypothesis, Vector3T(0.f, 1.f, 3.f));
  AddLandmark(other, hypothesis, Vector3T(0.f, 2.f, 3.f));

  constexpr KeyFrameId kKeyframeOffset = 10;
  const LandmarkId landmark_offset = target.GetNextLandmarkId() + 5;
  ASSERT_TRUE(target.AppendFrom(other, kKeyframeOffset, landmark_offset));

  EXPECT_EQ(target.staged_landmarks_.size(), 3u);
  EXPECT_EQ(target.GetNextLandmarkId(), landmark_offset + other.GetNextLandmarkId());
  ASSERT_EQ(target.staged_landmarks_.count(target_id), 1u);
  for (LandmarkId id = 0; id < 2; ++id) {
    const auto& source = other.staged_landmarks_.at(id);
    const auto& copy = target.staged_landmarks_.at(id + landmark_offset);
    EXPECT_TRUE(copy.fd);
    EXPECT_EQ(copy.timestamp_ns, source.timestamp_ns);
    EXPECT_EQ(copy.probes_types, source.probes_types);
    EXPECT_TRUE(copy.cells.empty());  // built from the keyframe poses when the map is written
    ASSERT_EQ(copy.keyframes.size(), source.keyframes.size());
    for (size_t k = 0; k < copy.keyframes.size(); ++k) {
      EXPECT_EQ(copy.keyframes[k].keyframe_id, source.keyframes[k].keyframe_id + kKeyframeOffset);
      EXPECT_EQ(copy.keyframes[k].has_link, source.keyframes[k].has_link);
      EXPECT_EQ(copy.keyframes[k].has_xyz, source.keyframes[k].has_xyz);
      EXPECT_TRUE(copy.keyframes[k].xyz_in_keyframe.isApprox(source.keyframes[k].xyz_in_keyframe));
      EXPECT_TRUE(copy.keyframes[k].uv_norm_in_keyframe.isApprox(source.keyframes[k].uv_norm_in_keyframe));
    }
  }

  // moving the appended keyframes moves the landmark: world = keyframe pose * keyframe-space xyz
  PoseGraphHypothesis moved;
  moved.SetKeyframePose(kKeyframeOffset, Translation(5.f, 0.f, 0.f));
  moved.SetKeyframePose(kKeyframeOffset + 1, Translation(6.f, 0.f, 0.f));
  const Vector3T world = target.GetLandmarkOrStagedCoords(landmark_offset + 1, moved);
  EXPECT_TRUE(world.isApprox(Vector3T(5.f, 2.f, 3.f)));
}

TEST_F(LandmarkAppend, RefusesDifferentCellSizeAndCollidingOffset) {
  PoseGraphHypothesis hypothesis;
  hypothesis.SetKeyframePose(0, Translation(1.f, 0.f, 0.f));
  hypothesis.SetKeyframePose(1, Translation(2.f, 0.f, 0.f));
  AppendGrid target(ops_, rig_, 0.25f, 0);
  AppendGrid other(ops_, rig_, 0.25f, 0);
  AppendGrid other_cells(ops_, rig_, 0.08f, 0);
  AddLandmark(target, hypothesis, Vector3T(0.f, 0.f, 3.f));
  AddLandmark(other, hypothesis, Vector3T(0.f, 1.f, 3.f));
  AddLandmark(other_cells, hypothesis, Vector3T(0.f, 1.f, 3.f));

  EXPECT_FALSE(target.AppendFrom(other_cells, 10, 100));
  EXPECT_FALSE(target.AppendFrom(other, 10, 0));
  EXPECT_EQ(target.staged_landmarks_.size(), 1u);
}

}  // namespace test::slam
