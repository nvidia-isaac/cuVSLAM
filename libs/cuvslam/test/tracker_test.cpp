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

#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/include_gtest.h"
#include "cuvslam/cuvslam2.h"
#include "cuvslam/vpr_vocabulary_builder2.h"

#ifdef USE_CUDA
#include "cuda_modules/cuda_helper.h"
#endif

namespace {

using cuvslam::Odometry;
using cuvslam::ParamValue;
using cuvslam::Rig;
using cuvslam::Slam;
using cuvslam::Tracker;
using cuvslam::VprVocabularyBuilder;
using Mode = Tracker::Mode;
using Params = std::vector<ParamValue>;

static_assert(std::is_same_v<decltype(std::declval<Tracker&>().GetOdometry()), const Odometry&>);
static_assert(std::is_same_v<decltype(std::declval<Tracker&>().GetSlam()), Slam&>);
// The folder goes by value and the guess pose as a nullable pointer, like Slam::Track's gt_pose.
static_assert(std::is_same_v<decltype(&Slam::LocalizeInMap),
                             void (Slam::*)(std::string_view, int64_t, const cuvslam::Pose*, const Slam::ImageSet&,
                                            const Slam::LocalizationSettings&, Slam::LocalizeStartCB,
                                            Slam::LocalizeFinishCB, bool)>);

constexpr int32_t kWidth = 640;
constexpr int32_t kHeight = 480;
constexpr float kFocal = 500.f;
constexpr float kBaseline = 0.1f;
constexpr int64_t kFramePeriodNs = 33'333'333;

Rig MakeStereoRig() {
  cuvslam::Camera camera;
  camera.size = {kWidth, kHeight};
  camera.focal = {kFocal, kFocal};
  camera.principal = {kWidth / 2.f, kHeight / 2.f};

  Rig rig;
  rig.cameras.push_back(camera);
  rig.cameras.push_back(camera);
  rig.cameras[1].rig_from_camera.translation = {kBaseline, 0.f, 0.f};
  return rig;
}

/// Checks that the rig is rejected as invalid, with a message naming the field that is at fault.
testing::AssertionResult RejectedWith(const Rig& rig, std::string_view field) {
  try {
    Tracker{rig, Mode::OdometryOnlyRealtime};
  } catch (const std::invalid_argument& e) {
    if (std::string_view{e.what()}.find(field) != std::string_view::npos) {
      return testing::AssertionSuccess();
    }
    return testing::AssertionFailure() << "rejected with \"" << e.what() << "\", which does not name " << field;
  }
  return testing::AssertionFailure() << "rig was accepted";
}

/// Checks that Mono turns the rig away naming camera 0's extrinsic, rather than for some unrelated
/// calibration failure - the frustum graph check runs first and also throws std::invalid_argument.
testing::AssertionResult MonoRejects(const Rig& rig) {
  try {
    Tracker{rig, Mode::OdometryOnlyRealtime, {{"odometry.odometry_mode", "\"mono\""}}};
  } catch (const std::invalid_argument& e) {
    if (std::string_view{e.what()}.find("rig_from_camera") != std::string_view::npos) {
      return testing::AssertionSuccess();
    }
    return testing::AssertionFailure() << "rejected with \"" << e.what() << "\", which does not name rig_from_camera";
  }
  return testing::AssertionFailure() << "rig was accepted";
}

/// SLAM internals readable, for the trackers of these tests; an offline mode runs everything in the calling thread,
/// so the tests do not depend on background workers.
const Params kReadableSlam = {{"slam.enable_reading_internals", "true"}};

/// A standalone Slam in the calling thread with readable internals, then `extra`.
Params OfflineSlamParams(const Params& extra = {}) {
  Params params = {{"slam.reproduce_mode", "true"}, {"slam.enable_reading_internals", "true"}};
  params.insert(params.end(), extra.begin(), extra.end());
  return params;
}

/// A small search grid; zero steps never finish building the localization probes.
Slam::LocalizationSettings MakeLocalizationSettings() {
  Slam::LocalizationSettings settings{};
  settings.horizontal_search_radius = 1.5f;
  settings.vertical_search_radius = 0.5f;
  settings.horizontal_step = 0.5f;
  settings.vertical_step = 0.25f;
  settings.angular_step_rads = 0.1f;
  return settings;
}

class TrackerTest : public testing::Test {
protected:
  /// A blank stereo frame with a strictly increasing timestamp.
  ///
  /// These tests cover the Tracker interface - what it constructs, what it delegates, and how it
  /// behaves with SLAM disabled - so the image content is irrelevant. Tracking behaviour itself is
  /// covered by the Python test suite, which drives real datasets.
  Odometry::ImageSet NextFrame() {
    timestamp_ns_ += kFramePeriodNs;
    return {MakeImage(left_, timestamp_ns_, 0), MakeImage(right_, timestamp_ns_, 1)};
  }

  Rig rig{MakeStereoRig()};

private:
  static cuvslam::Image MakeImage(const std::vector<uint8_t>& pixels, int64_t timestamp_ns, uint32_t camera_index) {
    return cuvslam::Image{{pixels.data(), kWidth, kHeight, kWidth, cuvslam::ImageData::Encoding::MONO,
                           cuvslam::ImageData::DataType::UINT8, false /* is_gpu_mem */},
                          timestamp_ns,
                          camera_index};
  }

  std::vector<uint8_t> left_ = std::vector<uint8_t>(static_cast<size_t>(kWidth) * kHeight, 0);
  std::vector<uint8_t> right_ = std::vector<uint8_t>(static_cast<size_t>(kWidth) * kHeight, 0);
  int64_t timestamp_ns_{0};
};

TEST_F(TrackerTest, OdometryOnlyModeHasNoSlam) {
  Tracker tracker{rig, Mode::OdometryOnlyRealtime};

  EXPECT_FALSE(tracker.IsSlamEnabled());
  EXPECT_THROW(tracker.GetSlam(), std::logic_error);

  const auto result = tracker.Track(NextFrame());
  EXPECT_TRUE(result.odometry.world_from_rig.has_value());
  EXPECT_FALSE(result.slam.has_value());
}

TEST_F(TrackerTest, GtAlignModeRequiresManualDispatch) {
  EXPECT_THROW(Tracker(rig, Mode::OdometryWithSlamOffline, {{"slam.gt_align_mode", "true"}}), std::invalid_argument);
}

// The mode says what runs and where, and sets the parameters that say so; params may repeat them but not
// contradict them. The realtime cases below only construct, so they still do not depend on what the background
// threads do.
TEST_F(TrackerTest, RealtimeModeAcceptsDefaults) {
  Tracker odometry_only{rig, Mode::OdometryOnlyRealtime};
  EXPECT_FALSE(odometry_only.IsSlamEnabled());

  Tracker with_slam{rig, Mode::OdometryWithSlamRealtime};
  EXPECT_TRUE(with_slam.IsSlamEnabled());
}

/// The value of `key` among the parameters of `tracker`, or an empty string.
std::string ValueOf(const Tracker& tracker, const std::string& key) {
  for (const ParamValue& param : tracker.GetParams()) {
    if (param.key == key) {
      return param.value;
    }
  }
  return {};
}

TEST_F(TrackerTest, ModeSetsAndChecksAsyncSba) {
  EXPECT_EQ(ValueOf(Tracker(rig, Mode::OdometryOnlyOffline), "odometry.sba.async"), "false");
  EXPECT_EQ(ValueOf(Tracker(rig, Mode::OdometryOnlyRealtime), "odometry.sba.async"), "true");
  EXPECT_NO_THROW(Tracker(rig, Mode::OdometryOnlyOffline, {{"odometry.sba.async", "false"}}));
  EXPECT_THROW(Tracker(rig, Mode::OdometryOnlyOffline, {{"odometry.sba.async", "true"}}), std::invalid_argument);
  EXPECT_THROW(Tracker(rig, Mode::OdometryOnlyRealtime, {{"odometry.sba.async", "false"}}), std::invalid_argument);
}

TEST_F(TrackerTest, ModeSetsAndChecksSlamSyncMode) {
  EXPECT_EQ(ValueOf(Tracker(rig, Mode::OdometryWithSlamOffline), "slam.reproduce_mode"), "true");
  EXPECT_EQ(ValueOf(Tracker(rig, Mode::OdometryWithSlamRealtime), "slam.reproduce_mode"), "false");
  EXPECT_THROW(Tracker(rig, Mode::OdometryWithSlamOffline, {{"slam.reproduce_mode", "false"}}), std::invalid_argument);
  EXPECT_THROW(Tracker(rig, Mode::OdometryWithSlamRealtime, {{"slam.reproduce_mode", "true"}}), std::invalid_argument);
}

// One list of parameters can configure every mode: SLAM keys are skipped in the odometry-only ones.
TEST_F(TrackerTest, OdometryOnlyModeSkipsSlamParams) {
  Tracker tracker{
      rig, Mode::OdometryOnlyOffline, {{"slam.max_pose_graph_nodes", "40"}, {"slam.reproduce_mode", "false"}}};
  EXPECT_FALSE(tracker.IsSlamEnabled());
  EXPECT_EQ(ValueOf(tracker, "slam.max_pose_graph_nodes"), "");
}

TEST_F(TrackerTest, MonoModeRequiresCameraZeroAtTheRigOrigin) {
  // Mono estimates camera 0's pose and reports its landmarks in camera 0's frame, so it can only treat camera 0 as
  // the rig. Any other mount silently turns and offsets every pose and landmark the tracker reports.
  EXPECT_NO_THROW(Tracker(rig, Mode::OdometryOnlyRealtime, {{"odometry.odometry_mode", "\"mono\""}}));

  Rig offset_camera{rig};
  offset_camera.cameras[0].rig_from_camera.translation = {0.5f, 0.f, 0.f};
  EXPECT_TRUE(MonoRejects(offset_camera));

  // A rotated mount has no lever arm at all, but still reports its landmark coordinates in the wrong axes.
  // 10 degrees about y, small enough that the cameras keep the frustum overlap the earlier check wants.
  Rig rotated_camera{rig};
  rotated_camera.cameras[0].rig_from_camera.rotation = {0.f, 0.0871557f, 0.f, 0.9961947f};
  EXPECT_TRUE(MonoRejects(rotated_camera));
}

TEST_F(TrackerTest, RgbdModeChecksDepthCameraId) {
  // The depth camera id has to name a camera of the rig: the default -1 means "not set", and an id
  // past the end of the rig would reach the frustum graph as a camera that does not exist.
  const ParamValue rgbd = {"odometry.odometry_mode", "\"rgbd\""};
  EXPECT_THROW(Tracker(rig, Mode::OdometryOnlyRealtime, {rgbd}), std::invalid_argument);

  const ParamValue past_the_end = {"odometry.rgbd_settings.depth_camera_id", std::to_string(rig.cameras.size())};
  EXPECT_THROW(Tracker(rig, Mode::OdometryOnlyRealtime, {rgbd, past_the_end}), std::invalid_argument);
}

TEST_F(TrackerTest, RejectsNonFiniteCalibration) {
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

  // a non-finite calibration makes every projection NaN, and the range tests on the way in are all
  // `<` or `<=`, which a NaN passes. Each rig must be turned away by the check for its own field,
  // not by some unrelated one further down.
  Rig bad_focal{rig};
  bad_focal.cameras[0].focal = {kNan, kFocal};
  EXPECT_TRUE(RejectedWith(bad_focal, "Focal length"));

  Rig bad_principal{rig};
  bad_principal.cameras[0].principal = {kWidth / 2.f, kNan};
  EXPECT_TRUE(RejectedWith(bad_principal, "Principal point"));

  Rig bad_distortion{rig};
  bad_distortion.cameras[0].distortion.model = cuvslam::Distortion::Model::Fisheye;
  bad_distortion.cameras[0].distortion.parameters = {0.f, kNan, 0.f, 0.f};
  EXPECT_TRUE(RejectedWith(bad_distortion, "Distortion parameters"));

  Rig bad_pose{rig};
  bad_pose.cameras[1].rig_from_camera.translation = {kNan, 0.f, 0.f};
  EXPECT_TRUE(RejectedWith(bad_pose, "rig_from_camera"));

  // Slam is constructible on its own, so it has to reject the rig without Odometry's help
  EXPECT_THROW(Slam(bad_pose, {0}), std::invalid_argument);
}

// The per-camera checks run from SetTrackerRigAndIntrinsics, which Slam calls, but the whole-rig
// ones live in CheckCameras, which only Odometry used to reach.
TEST_F(TrackerTest, StandaloneSlamChecksTheWholeRig) {
  Rig mismatched_resolutions{rig};
  mismatched_resolutions.cameras[1].size = {kWidth / 2, kHeight};

  EXPECT_THROW(Slam(mismatched_resolutions, {0}), std::invalid_argument);
}

// Primary camera ids index fixed-size arrays inside SLAM, and only Tracker derives them from Odometry.
TEST_F(TrackerTest, StandaloneSlamChecksPrimaryCameras) {
  const Params cpu = {{"slam.use_gpu", "false"}};
  EXPECT_THROW(Slam(rig, {}, cpu), std::invalid_argument);
  EXPECT_THROW(Slam(rig, {2}, cpu), std::invalid_argument);
  EXPECT_THROW(Slam(rig, {255}, cpu), std::invalid_argument);
  EXPECT_THROW(Slam(rig, {1, 1}, cpu), std::invalid_argument);
  EXPECT_NO_THROW(Slam(rig, {1}, cpu));
  EXPECT_NO_THROW(Slam(rig, {0, 1}, cpu));
}

TEST_F(TrackerTest, StandaloneSlamChecksCameraCount) {
  const Params cpu = {{"slam.use_gpu", "false"}};
  Rig full;
  for (int32_t k = 0; k < 33; ++k) {
    full.cameras.push_back(rig.cameras[0]);
    full.cameras.back().rig_from_camera.translation = {kBaseline * static_cast<float>(k), 0.f, 0.f};
  }
  EXPECT_THROW(Slam(full, {0}, cpu), std::invalid_argument);

  full.cameras.pop_back();
  EXPECT_NO_THROW(Slam(full, {0, 31}, cpu));
}

TEST_F(TrackerTest, TrackReturnsSlamPoseWhenEnabled) {
  Tracker tracker{rig, Mode::OdometryWithSlamOffline, kReadableSlam};

  EXPECT_TRUE(tracker.IsSlamEnabled());
  EXPECT_NO_THROW(tracker.GetSlam());

  const auto result = tracker.Track(NextFrame());
  ASSERT_TRUE(result.odometry.world_from_rig.has_value());
  EXPECT_TRUE(result.slam.has_value());

  Slam::Metrics metrics;
  EXPECT_NO_THROW(tracker.GetSlam().GetSlamMetrics(metrics));
}

/// Parameters that turn off the exports SLAM needs.
const Params kNoExports = {{"odometry.enable_observations_export", "false"},
                           {"odometry.enable_landmarks_export", "false"}};

// A SLAM mode must turn on the exports SLAM depends on, whatever the params said: SLAM cannot run without them, so
// there is no caller intent to preserve.
TEST_F(TrackerTest, SlamModesEnableRequiredExports) {
  Tracker tracker{rig, Mode::OdometryWithSlamOffline, kNoExports};
  tracker.Track(NextFrame());

  EXPECT_NO_THROW(tracker.GetOdometry().GetLastObservations(0));
  EXPECT_NO_THROW(tracker.GetOdometry().GetLastLandmarks());
}

// Without SLAM the exports stay as set, which is what makes the test above meaningful.
TEST_F(TrackerTest, ExportsStayDisabledWithoutSlam) {
  Tracker tracker{rig, Mode::OdometryOnlyOffline, kNoExports};
  tracker.Track(NextFrame());

  EXPECT_THROW(tracker.GetOdometry().GetLastObservations(0), std::invalid_argument);
  EXPECT_THROW(tracker.GetOdometry().GetLastLandmarks(), std::invalid_argument);
}

// Tracker sends odometry.* keys to its odometry and slam.* keys to its SLAM.
TEST_F(TrackerTest, RoutesParamsByComponent) {
  Tracker tracker{rig,
                  Mode::OdometryWithSlamOffline,
                  {{"slam.max_pose_graph_nodes", "40"}, {"odometry.sof.num_desired_tracks", "300"}}};
  EXPECT_EQ(ValueOf(tracker, "slam.max_pose_graph_nodes"), "40");
  EXPECT_EQ(ValueOf(tracker, "odometry.sof.num_desired_tracks"), "300");

  tracker.SetParams({{"odometry.sof.num_desired_tracks", "200"}});
  EXPECT_EQ(ValueOf(tracker, "odometry.sof.num_desired_tracks"), "200");
  EXPECT_THROW(tracker.SetParams({{"slam.max_pose_graph_nodes", "10"}}), std::invalid_argument);  // set at start

  Tracker odometry_only{rig, Mode::OdometryOnlyOffline, {{"slam.max_pose_graph_nodes", "40"}}};
  try {
    odometry_only.SetParams({{"odometry.sof.num_desired_tracks", "200"}, {"slam.max_pose_graph_nodes", "10"}});
    ADD_FAILURE() << "a slam.* key was accepted without SLAM";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("Applied before it: odometry.sof.num_desired_tracks"), std::string::npos)
        << e.what();
  }
}

TEST_F(TrackerTest, ExposesUnderlyingComponents) {
  Tracker tracker{rig, Mode::OdometryWithSlamOffline, kReadableSlam};

  EXPECT_FALSE(tracker.GetOdometry().GetPrimaryCameras().empty());

  tracker.Track(NextFrame());

  // Data layer reading is reached through the SLAM accessor rather than mirrored on Tracker.
  Slam& slam = tracker.GetSlam();
  slam.EnableReadingData(Slam::DataLayer::Landmarks, 1000);
  EXPECT_NO_THROW(slam.ReadLandmarks(Slam::DataLayer::Landmarks));
}

// Moving must carry the odometry and SLAM instances over intact. Note that a blank scene has nothing
// to match against, so the tracker legitimately reports no pose from the second frame onwards; this
// test is about the moved-to tracker still owning working components, not about tracking success.
TEST_F(TrackerTest, MoveKeepsComponentsUsable) {
  Tracker tracker{rig, Mode::OdometryWithSlamOffline, kReadableSlam};
  tracker.Track(NextFrame());

  Tracker moved{std::move(tracker)};

  EXPECT_TRUE(moved.IsSlamEnabled());
  EXPECT_NO_THROW(moved.GetSlam());
  EXPECT_FALSE(moved.GetOdometry().GetPrimaryCameras().empty());
  EXPECT_NO_THROW(moved.Track(NextFrame()));
}

// A null guess pose asks the map's place recognition for candidates, which needs slam.vpr_options.enabled.
TEST_F(TrackerTest, LocalizeInMapWithoutGuessPoseNeedsVpr) {
  Slam slam{rig, {0}, OfflineSlamParams()};

  try {
    slam.LocalizeInMap("/nonexistent/map", 0, nullptr, NextFrame(), MakeLocalizationSettings(), nullptr, nullptr);
    FAIL() << "LocalizeInMap without a guess pose was accepted without slam.vpr_options.enabled";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string_view{e.what()}.find("vpr_options.enabled"), std::string_view::npos) << e.what();
  }
}

// A guess pose needs no place recognition, so the call reaches the map and reports it missing.
TEST_F(TrackerTest, LocalizeInMapWithGuessPoseReportsAMissingMap) {
  Slam slam{rig, {0}, OfflineSlamParams()};
  const cuvslam::Pose guess;
  std::optional<std::string> error;

  slam.LocalizeInMap("/nonexistent/map", 0, &guess, NextFrame(), MakeLocalizationSettings(), nullptr,
                     [&error](const cuvslam::Result<cuvslam::Pose>& result) {
                       EXPECT_FALSE(result.data.has_value());
                       error = std::string{result.error_message};
                     });

  ASSERT_TRUE(error.has_value());  // reproduce_mode localizes before returning
  EXPECT_NE(error->find("database"), std::string::npos) << *error;
}

TEST_F(TrackerTest, SlamRejectsVprVocabularySettingsWithoutUseVpr) {
  EXPECT_THROW(
      Slam(rig, {0}, OfflineSlamParams({{"slam.vpr_options.vocabulary_path", "\"/nonexistent/test.vocabulary\""}})),
      std::invalid_argument);
  EXPECT_THROW(Slam(rig, {0}, OfflineSlamParams({{"slam.vpr_options.min_training_keyframes", "3"}})),
               std::invalid_argument);
  EXPECT_THROW(Slam(rig, {0}, OfflineSlamParams({{"slam.vpr_options.max_training_keyframes", "200"}})),
               std::invalid_argument);
}

// The engine does not exist, so each std::invalid_argument comes from a check that runs before it loads.
TEST_F(TrackerTest, SlamRejectsOnlineFitSettingsBesideAVocabularyFile) {
  if (!cuvslam::IsCudaBuild()) {
    GTEST_SKIP() << "slam.vpr_options.enabled needs slam.use_gpu, which needs a CUDA build";
  }
  const Params vpr = OfflineSlamParams({{"slam.vpr_options.enabled", "true"},
                                        {"slam.vpr_options.model_path", "\"/nonexistent/anyloc.engine\""},
                                        {"slam.vpr_options.vocabulary_path", "\"/nonexistent/test.vocabulary\""}});
  EXPECT_THROW(Slam(rig, {0}, vpr), std::runtime_error);

  Params min_keyframes = vpr;
  min_keyframes.push_back({"slam.vpr_options.min_training_keyframes", "3"});
  EXPECT_THROW(Slam(rig, {0}, min_keyframes), std::invalid_argument);

  Params max_keyframes = vpr;
  max_keyframes.push_back({"slam.vpr_options.max_training_keyframes", "200"});
  EXPECT_THROW(Slam(rig, {0}, max_keyframes), std::invalid_argument);
}

TEST_F(TrackerTest, SlamRejectsOnlineFitSettingsOutOfOrder) {
  if (!cuvslam::IsCudaBuild()) {
    GTEST_SKIP() << "slam.vpr_options.enabled needs slam.use_gpu, which needs a CUDA build";
  }
  const Params vpr = OfflineSlamParams(
      {{"slam.vpr_options.enabled", "true"}, {"slam.vpr_options.model_path", "\"/nonexistent/anyloc.engine\""}});

  Params min_keyframes = vpr;
  min_keyframes.push_back({"slam.vpr_options.min_training_keyframes", "0"});
  EXPECT_THROW(Slam(rig, {0}, min_keyframes), std::invalid_argument);

  Params max_keyframes = vpr;
  max_keyframes.push_back({"slam.vpr_options.max_training_keyframes", "9"});  // the minimum is 10
  EXPECT_THROW(Slam(rig, {0}, max_keyframes), std::invalid_argument);
}

TEST_F(TrackerTest, VprVocabularyBuilderRejectsFitSettingsOutOfOrderBeforeLoadingAnEngine) {
  const ParamValue engine = {"slam.vpr_options.model_path", "\"/nonexistent/anyloc.engine\""};
  EXPECT_THROW(VprVocabularyBuilder(Params{engine, {"slam.vpr_options.min_training_keyframes", "0"}}),
               std::invalid_argument);
  EXPECT_THROW(VprVocabularyBuilder(Params{engine, {"slam.vpr_options.max_training_keyframes", "9"}}),
               std::invalid_argument);
}

// Also what a build without TensorRT reports.
TEST_F(TrackerTest, VprVocabularyBuilderNeedsAnEngine) {
  EXPECT_THROW(VprVocabularyBuilder(Params{{"slam.vpr_options.model_path", "\"/nonexistent/anyloc.engine\""}}),
               std::runtime_error);
}

#ifdef USE_CUDA
// A vertically flipped GPU array has a negative pitch; place recognition refuses it rather than read past it.
TEST_F(TrackerTest, VprVocabularyBuilderRefusesANegativePitch) {
  const char* engine = std::getenv("CUVSLAM_TEST_ANYLOC_ENGINE");
  if (engine == nullptr || !std::filesystem::is_regular_file(engine)) {
    GTEST_SKIP() << "no AnyLoc engine: set CUVSLAM_TEST_ANYLOC_ENGINE";
  }
  VprVocabularyBuilder builder(Params{{"slam.vpr_options.model_path", "\"" + std::string(engine) + "\""}});

  constexpr int32_t kWidth = 32;
  constexpr int32_t kHeight = 16;
  cuvslam::cuda::GPUOnlyArray<uint8_t> pixels(kWidth * kHeight);
  cuvslam::ImageData image{};
  image.pixels = pixels.ptr() + (kHeight - 1) * kWidth;  // a flipped array starts at its last row
  image.width = kWidth;
  image.height = kHeight;
  image.pitch = -kWidth;
  image.encoding = cuvslam::ImageData::Encoding::MONO;
  image.data_type = cuvslam::ImageData::DataType::UINT8;
  image.is_gpu_mem = true;
  EXPECT_THROW(builder.AddImage(image), std::invalid_argument);
}
#endif

// The SLAM thread releases a callback after running it, so a callback that holds the last reference to its Slam
// destroys the Slam on that thread, which cannot join itself.
TEST(SlamDeathTest, CallbackThatOwnsItsSlamTerminates) {
  // Runs the child from a fresh process, which initializes CUDA itself
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        // slam.reproduce_mode defaults to false: callbacks run on the SLAM thread
        auto slam = std::make_shared<Slam>(MakeStereoRig(), std::vector<uint8_t>{0});
        std::promise<void> release;
        std::shared_future<void> released = release.get_future().share();
        Slam& session = *slam;
        // Without a map file, flushing fails, but the callbacks still run on the SLAM thread.
        // The first holds that thread until the second is the only owner.
        session.FlushMap([released](bool) { released.wait(); });
        session.FlushMap([owner = std::move(slam)](bool) {});
        release.set_value();
        std::this_thread::sleep_for(std::chrono::seconds(30));
        std::_Exit(0);
      },
      ::testing::KilledBySignal(SIGABRT), "");
}

}  // namespace

#ifndef USE_CUDA
TEST_F(TrackerTest, UseGpuRequiresCudaBuild) {
  EXPECT_FALSE(cuvslam::IsCudaBuild());
  EXPECT_NO_THROW(Tracker(rig, Mode::OdometryWithSlamRealtime));  // use_gpu defaults to false

  EXPECT_THROW(Tracker(rig, Mode::OdometryOnlyRealtime, {{"odometry.use_gpu", "true"}}), std::invalid_argument);
  EXPECT_THROW(Slam(rig, {0}, {{"slam.use_gpu", "true"}}), std::invalid_argument);
}

TEST_F(TrackerTest, RgbdModeRequiresCudaBuild) {
  // RGBDOdometry is only compiled under USE_CUDA, so the mode has to be reported as unavailable
  // rather than silently constructing a tracker that cannot run it.
  try {
    Tracker{rig,
            Mode::OdometryOnlyRealtime,
            {{"odometry.odometry_mode", "\"rgbd\""}, {"odometry.rgbd_settings.depth_camera_id", "0"}}};
    FAIL() << "RGBD mode was accepted by a build without CUDA";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string_view{e.what()}.find("USE_CUDA"), std::string_view::npos) << e.what();
  }
}
#endif

#ifndef USE_CUNLS
TEST_F(TrackerTest, MultisensorModeRequiresCunlsBuild) {
  // MultisensorOdometry is only compiled under USE_CUNLS, so the mode has to name the build option
  // it needs rather than failing somewhere deeper in setup.
  try {
    Tracker{rig,
            Mode::OdometryOnlyRealtime,
            {{"odometry.odometry_mode", "\"multisensor\""}, {"odometry.multisensor_settings.depth_camera_ids", "[0]"}}};
    FAIL() << "Multisensor mode was accepted by a build without cuNLS";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string_view{e.what()}.find("USE_CUNLS"), std::string_view::npos) << e.what();
  }
}
#endif

TEST(ResultTest, ErrorOwnsMessageFromStringView) {
  std::string message = "map not found";
  const auto result = cuvslam::Result<cuvslam::Pose>::Error(std::string_view{message});
  message.assign(message.size(), 'x');

  EXPECT_FALSE(result.data.has_value());
  EXPECT_EQ(result.error_message, "map not found");
}
