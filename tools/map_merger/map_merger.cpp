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

// Merges several saved SLAM maps (LMDB folders written by Slam::SaveMap) into one new map.
//
// Every input map keeps its keyframes, edges (transform, covariance, statistic), landmarks (observations in keyframe
// space, probes, descriptors) and pose graph hypothesis. Each map's keyframe poses are moved by a 4x4 matrix
// ref_from_map into the common reference frame; keyframe-space landmark data is unchanged by that. Ids are shifted
// so that the maps do not collide. With --link_maps one loose edge per extra map connects its nearest keyframe to the
// nearest keyframe of the first map, so that the merged pose graph is connected.
//
// Config (--config), e.g.:
//   {"maps": [{"path": "maps/top",  "ref_from_map": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
//             {"path": "maps/left", "ref_from_map": [[...4x4...]]}]}

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

#include "gflags/gflags.h"
#include "json/json.h"

#include "camera/rig.h"
#include "slam/map/database/lmdb_slam_database.h"
#include "slam/map/map.h"

using namespace cuvslam::slam;

DEFINE_string(config, "", "JSON file: {\"maps\": [{\"path\": <map folder>, \"ref_from_map\": <4x4 row-major>}, ...]}");
DEFINE_string(out, "", "Folder of the merged map (its database is replaced)");
DEFINE_bool(link_maps, true,
            "Connect the maps with one loose pose graph edge each (nearest keyframes to the first map)");
DEFINE_double(link_sigma, 0.05,
              "Standard deviation of the linking edges: metres for translation, radians for rotation");

namespace {

struct Input {
  std::string path;
  cuvslam::Isometry3T ref_from_map = cuvslam::Isometry3T::Identity();
};

bool ReadConfig(const std::string& file, std::vector<Input>& inputs) {
  std::ifstream stream(file);
  Json::Value root;
  Json::CharReaderBuilder builder;
  std::string errors;
  if (!stream || !Json::parseFromStream(builder, stream, &root, &errors)) {
    std::cerr << "Failed to read config " << file << ": " << errors << std::endl;
    return false;
  }
  for (const Json::Value& entry : root["maps"]) {
    Input input;
    input.path = entry["path"].asString();
    const Json::Value& m = entry["ref_from_map"];
    if (!m.isArray() || m.size() != 4) {
      std::cerr << "ref_from_map of " << input.path << " must be a 4x4 matrix" << std::endl;
      return false;
    }
    cuvslam::Matrix4T matrix = cuvslam::Matrix4T::Identity();
    for (int r = 0; r < 4; ++r) {
      if (m[r].size() != 4) {
        std::cerr << "ref_from_map of " << input.path << " must be a 4x4 matrix" << std::endl;
        return false;
      }
      for (int c = 0; c < 4; ++c) {
        matrix(r, c) = m[r][c].asFloat();
      }
    }
    input.ref_from_map.linear() = matrix.topLeftCorner<3, 3>();
    input.ref_from_map.translation() = matrix.topRightCorner<3, 1>();
    inputs.push_back(input);
  }
  return !inputs.empty();
}

struct LoadedMap {
  std::shared_ptr<LmdbSlamDatabase> database;
  std::unique_ptr<Map> map;
};

bool LoadMap(const std::string& path, const cuvslam::camera::Rig& rig, LoadedMap& loaded) {
  loaded.database = std::make_shared<LmdbSlamDatabase>();
  if (!loaded.database->Open(path.c_str(), LmdbSlamDatabase::OpenMode::READ_ONLY_EXISTS)) {
    std::cerr << "Failed to open map " << path << std::endl;
    return false;
  }
  loaded.map = std::make_unique<Map>(rig, FeatureDescriptorType::kNone, false);
  if (!loaded.map->AttachDatabase(loaded.database, true)) {
    std::cerr << "Failed to load map " << path << std::endl;
    return false;
  }
  if (loaded.database->TryGetSingleton(SlamDatabaseSingleton::VprMap, [](const BlobReader&) { return true; })) {
    std::cerr << "warning: " << path << " has a place recognition (VPR) map; it is not merged" << std::endl;
  }
  return true;
}

}  // namespace

int main(int arg_c, char** arg_v) {
  gflags::ParseCommandLineFlags(&arg_c, &arg_v, /*remove flags = */ true);
  std::vector<Input> inputs;
  if (arg_c != 1 || FLAGS_config.empty() || FLAGS_out.empty() || !ReadConfig(FLAGS_config, inputs)) {
    std::cerr << "Usage: map_merger --config=<merge.json> --out=<folder> [--link_maps] [--link_sigma=<m>]" << std::endl;
    return EXIT_FAILURE;
  }

  const cuvslam::camera::Rig rig;
  auto out_database = std::make_shared<LmdbSlamDatabase>();
  if (!out_database->Open(FLAGS_out.c_str(), LmdbSlamDatabase::OpenMode::READ_WRITE_NEW)) {
    std::cerr << "Failed to create map " << FLAGS_out << std::endl;
    return EXIT_FAILURE;
  }
  Map merged(rig, FeatureDescriptorType::kNone, false);
  merged.AttachDatabase(out_database, false);

  std::vector<std::vector<KeyFrameId>> merged_keyframes(inputs.size());
  Json::Value info;  // merge_info.json: where each input map went, for tools that read the merged map
  for (size_t i = 0; i < inputs.size(); ++i) {
    LoadedMap loaded;
    if (!LoadMap(inputs[i].path, rig, loaded)) {
      return EXIT_FAILURE;
    }
    const Map& src = *loaded.map;
    if (i == 0) {
      // The merged index takes its settings from the first map.
      merged.landmarks_spatial_index_ =
          std::make_shared<LSIGrid>(*merged.feature_descriptor_ops_, rig, src.landmarks_spatial_index_->GetCellSize(),
                                    static_cast<int>(src.landmarks_spatial_index_->GetMaxLandmarksInCell()));
      merged.landmarks_spatial_index_->SetDatabase(out_database);
    }
    const KeyFrameId keyframe_offset = merged.pose_graph_.GetNextKeyframeId();
    const LandmarkId landmark_offset = merged.landmarks_spatial_index_->GetNextLandmarkId();
    if (!merged.landmarks_spatial_index_->AppendFrom(*src.landmarks_spatial_index_, keyframe_offset, landmark_offset) ||
        !merged.pose_graph_.AppendFrom(src.pose_graph_, keyframe_offset, landmark_offset)) {
      std::cerr << "Failed to append map " << inputs[i].path << std::endl;
      return EXIT_FAILURE;
    }
    size_t no_pose = 0;
    src.pose_graph_.QueryKeyframes([&](KeyFrameId keyframe_id) {
      const cuvslam::Isometry3T* pose = src.pose_graph_hypothesis_.GetKeyframePose(keyframe_id);
      if (pose == nullptr) {
        ++no_pose;
        return;
      }
      merged.pose_graph_hypothesis_.SetKeyframePose(keyframe_id + keyframe_offset, inputs[i].ref_from_map * (*pose));
      merged_keyframes[i].push_back(keyframe_id + keyframe_offset);
    });
    size_t landmark_count = 0;
    src.landmarks_spatial_index_->Query([&](LandmarkId) {
      ++landmark_count;
      return true;
    });
    Json::Value entry;
    entry["path"] = inputs[i].path;
    entry["keyframe_id_offset"] = static_cast<Json::UInt64>(keyframe_offset);
    entry["keyframe_count"] = static_cast<Json::UInt64>(src.pose_graph_.GetKeyframeCount());
    entry["landmark_id_offset"] = static_cast<Json::UInt64>(landmark_offset);
    entry["landmark_count"] = static_cast<Json::UInt64>(landmark_count);
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        entry["ref_from_map"][r][c] = inputs[i].ref_from_map.matrix()(r, c);
      }
    }
    info["maps"].append(entry);
    std::cout << inputs[i].path << ": " << src.pose_graph_.GetKeyframeCount() << " keyframes, " << landmark_count
              << " landmarks, keyframe id offset " << keyframe_offset << ", landmark id offset " << landmark_offset
              << (no_pose ? " (keyframes without pose skipped)" : "") << std::endl;
  }

  if (FLAGS_link_maps) {
    const float sigma = static_cast<float>(FLAGS_link_sigma);
    const cuvslam::Matrix6T covariance = cuvslam::Matrix6T::Identity() * (sigma * sigma);
    for (size_t i = 1; i < inputs.size(); ++i) {
      float best = std::numeric_limits<float>::max();
      KeyFrameId best_ref = InvalidKeyFrameId;
      KeyFrameId best_other = InvalidKeyFrameId;
      for (const KeyFrameId a : merged_keyframes[0]) {
        for (const KeyFrameId b : merged_keyframes[i]) {
          const float d = (merged.pose_graph_hypothesis_.GetKeyframePose(a)->translation() -
                           merged.pose_graph_hypothesis_.GetKeyframePose(b)->translation())
                              .norm();
          if (d < best) {
            best = d;
            best_ref = a;
            best_other = b;
          }
        }
      }
      if (best_ref == InvalidKeyFrameId) {
        continue;
      }
      const cuvslam::Isometry3T from_to = merged.pose_graph_hypothesis_.GetKeyframePose(best_ref)->inverse() *
                                          (*merged.pose_graph_hypothesis_.GetKeyframePose(best_other));
      merged.pose_graph_.AddEdge(merged.pose_graph_hypothesis_, best_ref, best_other, from_to, covariance);
      Json::Value link;
      link["from_keyframe"] = static_cast<Json::UInt64>(best_ref);
      link["to_keyframe"] = static_cast<Json::UInt64>(best_other);
      info["link_edges"].append(link);
      std::cout << "link edge " << best_ref << " -> " << best_other << " (keyframes " << best << " m apart)"
                << std::endl;
    }
  }

  // Writes the spatial index (cells are built from the keyframe poses), pose graph and hypothesis, then flushes.
  merged.DetachDatabase(false);
  {
    std::ofstream file(std::filesystem::path(FLAGS_out) / "merge_info.json");
    Json::StreamWriterBuilder builder;
    builder["indentation"] = "  ";
    file << Json::writeString(builder, info) << std::endl;
  }
  std::cout << "merged map written to " << FLAGS_out << std::endl;
  return EXIT_SUCCESS;
}
