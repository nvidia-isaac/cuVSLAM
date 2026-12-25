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
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/include_gtest.h"
#include "cuvslam/cuvslam2.h"

namespace {

using cuvslam::Image;
using cuvslam::Odometry;
using cuvslam::ParamValue;

constexpr int32_t kWidth = 640;
constexpr int32_t kHeight = 480;
constexpr int64_t kFramePeriodNs = 33'333'333;
constexpr int32_t kMaxShift = 64;
constexpr int32_t kFrames = 20;

// Blocky random texture, wider than the image so that frames can slide over it.
std::vector<uint8_t> MakeTexture() {
  constexpr int32_t kBlock = 8;
  const int32_t width = kWidth + kMaxShift;
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> value(0, 255);
  std::vector<uint8_t> blocks((width / kBlock + 1) * (kHeight / kBlock + 1));
  for (auto& b : blocks) {
    b = static_cast<uint8_t>(value(rng));
  }
  std::vector<uint8_t> texture(width * kHeight);
  for (int32_t y = 0; y < kHeight; ++y) {
    for (int32_t x = 0; x < width; ++x) {
      texture[y * width + x] = blocks[(y / kBlock) * (width / kBlock + 1) + x / kBlock];
    }
  }
  return texture;
}

std::vector<uint8_t> MakeFrame(const std::vector<uint8_t>& texture, int32_t shift) {
  const int32_t width = kWidth + kMaxShift;
  std::vector<uint8_t> frame(kWidth * kHeight);
  for (int32_t y = 0; y < kHeight; ++y) {
    for (int32_t x = 0; x < kWidth; ++x) {
      frame[y * kWidth + x] = texture[y * width + x + shift];
    }
  }
  return frame;
}

Image MakeImage(const std::vector<uint8_t>& pixels, int64_t timestamp_ns) {
  Image img;
  img.pixels = pixels.data();
  img.width = kWidth;
  img.height = kHeight;
  img.pitch = kWidth;
  img.encoding = Image::Encoding::MONO;
  img.data_type = Image::DataType::UINT8;
  img.is_gpu_mem = false;
  img.timestamp_ns = timestamp_ns;
  img.camera_index = 0;
  return img;
}

cuvslam::Rig MakeMonoRig() {
  cuvslam::Camera camera;
  camera.size = {kWidth, kHeight};
  camera.focal = {320.f, 320.f};
  camera.principal = {kWidth / 2.f, kHeight / 2.f};
  cuvslam::Rig rig;
  rig.cameras.push_back(camera);
  return rig;
}

// A mono rig whose camera ignores the left half of the image.
cuvslam::Rig MakeRigWithLeftBorder() {
  cuvslam::Rig rig = MakeMonoRig();
  rig.cameras[0].border_left = kWidth / 2;
  return rig;
}

// The parameters of the mono odometry these tests run, then `extra`.
std::vector<ParamValue> MonoParams(const std::vector<ParamValue>& extra = {}) {
  std::vector<ParamValue> params = {{"odometry.odometry_mode", "\"mono\""},
                                    {"odometry.sba.async", "false"},
                                    {"odometry.enable_observations_export", "true"}};
  params.insert(params.end(), extra.begin(), extra.end());
  return params;
}

// The value of `key` in `params`, or an empty string if it isn't there.
std::string ValueOf(const std::vector<ParamValue>& params, const std::string& key) {
  const auto it = std::find_if(params.begin(), params.end(), [&key](const ParamValue& p) { return p.key == key; });
  return it == params.end() ? std::string() : it->value;
}

// The message of the std::invalid_argument that `call` throws, or an empty string if it throws none.
template <class Call>
std::string InvalidArgumentMessage(Call call) {
  try {
    call();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return {};
}

}  // namespace

// The rig's borders hold on every frame, not only on the first one: Track() must not replace them with defaults.
TEST(Settings, RigBordersHoldOnEveryFrame) {
  Odometry odometry(MakeRigWithLeftBorder(), MonoParams());

  const auto texture = MakeTexture();
  size_t observations = 0;
  size_t inside_border = 0;
  for (int32_t frame = 0; frame < kFrames; ++frame) {
    const auto pixels = MakeFrame(texture, frame);
    odometry.Track({MakeImage(pixels, (frame + 1) * kFramePeriodNs)});
    for (const cuvslam::Observation& observation : odometry.GetLastObservations(0)) {
      ++observations;
      if (observation.u < kWidth / 2) {
        ++inside_border;
      }
    }
  }
  ASSERT_GT(observations, 0u) << "the texture gave nothing to track";
  EXPECT_EQ(inside_border, 0u) << inside_border << " of " << observations
                               << " observations lie in the left half, which border_left excludes";
}

// params apply in order, so a later value wins, and keys of other components are skipped.
TEST(Params, ConstructorAppliesParamsInOrder) {
  Odometry odometry(MakeMonoRig(), MonoParams({{"odometry.sof.num_desired_tracks", "300"},
                                               {"odometry.sba.async", "true"},
                                               {"slam.max_pose_graph_nodes", "50"}}));
  const std::vector<ParamValue> params = odometry.GetParams();
  EXPECT_EQ(ValueOf(params, "odometry.sof.num_desired_tracks"), "300");
  EXPECT_EQ(ValueOf(params, "odometry.sba.async"), "true");
  EXPECT_EQ(ValueOf(params, "odometry.odometry_mode"), "\"mono\"");
  EXPECT_EQ(ValueOf(params, "slam.max_pose_graph_nodes"), "");
  EXPECT_TRUE(std::is_sorted(params.begin(), params.end(),
                             [](const ParamValue& a, const ParamValue& b) { return a.key < b.key; }));
}

// Every key is checked against all components, so a misspelled key fails even for a component the object skips.
TEST(Params, ConstructorRejectsUnknownKeysAndInvalidValues) {
  const auto make = [](const std::vector<ParamValue>& params) {
    return [params] { Odometry(MakeMonoRig(), MonoParams(params)); };
  };
  EXPECT_NE(InvalidArgumentMessage(make({{"odometry.sof.num_desired_trackz", "300"}})).find("unknown key"),
            std::string::npos);
  EXPECT_NE(InvalidArgumentMessage(make({{"slam.max_map_sise", "50"}})).find("unknown key"), std::string::npos);
  EXPECT_NE(InvalidArgumentMessage(make({{"odometry.kf.survivor_from_last", "150"}})), "");
  EXPECT_NE(InvalidArgumentMessage(make({{"odometry.sof.num_desired_tracks", "\"many\""}})), "");
  EXPECT_NE(InvalidArgumentMessage(make({{"odometry.sof.num_desired_tracks", "many"}})).find("JSON"),
            std::string::npos);
  EXPECT_NE(InvalidArgumentMessage(make({{"odometry.odometry_mode", "\"stereo\""}})), "");
}

// While odometry runs, only dynamic keys of its own component can change. Keys before a failing one stay applied.
TEST(Params, SetParamsChangesOnlyDynamicKeys) {
  Odometry odometry(MakeMonoRig(), MonoParams());

  odometry.SetParams({{"odometry.kf.survivor_from_last", "50"}, {"odometry.sba.num_sba_iterations", "5"}});
  EXPECT_EQ(ValueOf(odometry.GetParams(), "odometry.kf.survivor_from_last"), "50.0");
  EXPECT_EQ(ValueOf(odometry.GetParams(), "odometry.sba.num_sba_iterations"), "5");

  EXPECT_NE(InvalidArgumentMessage([&] {
              odometry.SetParams({{"odometry.use_gpu", "false"}});
            }).find("set at start"),
            std::string::npos);
  EXPECT_NE(InvalidArgumentMessage([&] {
              odometry.SetParams({{"slam.max_pose_graph_nodes", "5"}});
            }).find("belongs to slam"),
            std::string::npos);

  const std::string message = InvalidArgumentMessage([&] {
    odometry.SetParams({{"odometry.sba.num_sba_frames", "9"}, {"odometry.sba.num_sba_frames", "0"}});
  });
  EXPECT_NE(message.find("Applied before it: odometry.sba.num_sba_frames"), std::string::npos) << message;
  EXPECT_EQ(ValueOf(odometry.GetParams(), "odometry.sba.num_sba_frames"), "9");

  // A value that isn't JSON text stops the values there too: the ones before it stay applied.
  const std::string not_json = InvalidArgumentMessage([&] {
    odometry.SetParams({{"odometry.sba.num_sba_frames", "8"}, {"odometry.sba.num_sba_iterations", "{"}});
  });
  EXPECT_NE(not_json.find("odometry.sba.num_sba_iterations: the value is not JSON text"), std::string::npos)
      << not_json;
  EXPECT_NE(not_json.find("Applied before it: odometry.sba.num_sba_frames"), std::string::npos) << not_json;
  EXPECT_EQ(ValueOf(odometry.GetParams(), "odometry.sba.num_sba_frames"), "8");
}

// Lowering num_desired_tracks below the tracks still alive while odometry runs selects no new tracks.
TEST(Params, LoweringDesiredTracksWhileRunning) {
  Odometry odometry(MakeMonoRig(), MonoParams());
  const auto texture = MakeTexture();
  int32_t frame = 0;
  const auto track = [&] {
    const auto pixels = MakeFrame(texture, frame);
    ++frame;
    odometry.Track({MakeImage(pixels, frame * kFramePeriodNs)});
    return odometry.GetLastObservations(0).size();
  };
  size_t observations = 0;
  for (int32_t i = 0; i < kFrames / 2; ++i) {
    observations = track();
  }
  ASSERT_GT(observations, 100u) << "the texture gave too little to track";

  odometry.SetParams({{"odometry.sof.num_desired_tracks", "50"}});
  for (int32_t i = 0; i < kFrames / 2; ++i) {
    const size_t now = track();
    EXPECT_LE(now, observations) << "frame " << frame << " selected new tracks";
    observations = now;
  }
}

TEST(Params, ResolveParamsMergesSourcesInOrder) {
  const std::filesystem::path profile = std::filesystem::temp_directory_path() / "cuvslam_settings_test_profile.json";
  {
    std::ofstream file(profile);
    file << R"({"odometry": {"sof": {"num_desired_tracks": 600}, "kf.survivor_from_last": 45}})";
  }
  cuvslam::ParamSources sources;
  sources.profiles = {profile.string()};
  sources.sets = {"odometry.sof.num_desired_tracks=700", "odometry.sof.tracker=klt", "slam.max_pose_graph_nodes=20"};
  const std::vector<ParamValue> params = cuvslam::ResolveParams(sources);
  std::filesystem::remove(profile);

  EXPECT_EQ(ValueOf(params, "odometry.sof.num_desired_tracks"), "700");
  EXPECT_EQ(ValueOf(params, "odometry.kf.survivor_from_last"), "45");
  EXPECT_EQ(ValueOf(params, "odometry.sof.tracker"), "\"klt\"");
  EXPECT_EQ(ValueOf(params, "slam.max_pose_graph_nodes"), "20");

  sources.profiles.clear();  // the profile is gone, so only the unknown key can fail
  sources.sets = {"odometry.sof.no_such_key=1"};
  const std::string message = InvalidArgumentMessage([&] { cuvslam::ResolveParams(sources); });
  EXPECT_NE(message.find("odometry.sof.no_such_key: unknown key"), std::string::npos) << message;
}

// A dataset file describes its data, so it cannot choose where cuVSLAM writes, or what a dump directory replaces.
TEST(Params, DatasetFilesCannotSetOutputPaths) {
  const std::filesystem::path edex = std::filesystem::temp_directory_path() / "cuvslam_settings_test_output.edex";
  for (const std::string key : {"odometry.debug_dump_directory", "slam.map_path"}) {
    {
      std::ofstream file(edex);
      file << R"([{"version": "0.9", "params": {")" << key << R"(": "/nonexistent/out"}}])";
    }
    cuvslam::ParamSources sources;
    sources.edex = edex.string();
    const std::string message = InvalidArgumentMessage([&] { cuvslam::ResolveParams(sources); });
    EXPECT_NE(message.find(key + ": names an output location"), std::string::npos) << message;

    sources.edex.clear();
    sources.sets = {key + "=/nonexistent/out"};  // the caller can
    EXPECT_EQ(ValueOf(cuvslam::ResolveParams(sources), key), "\"/nonexistent/out\"");
  }
  std::filesystem::remove(edex);
}

TEST(Params, SchemaDescribesEveryKey) {
  const std::string schema = cuvslam::GetParamSchema();
  for (const char* key : {"\"odometry.sof.num_desired_tracks\"", "\"odometry.use_gpu\"",
                          "\"slam.max_pose_graph_nodes\"", "\"slam.vpr_options.score_threshold\""}) {
    EXPECT_NE(schema.find(key), std::string::npos) << key;
  }
  EXPECT_NE(cuvslam::GetParamHelp("odometry.kf").find("odometry.kf.survivor_from_last"), std::string::npos);
}
