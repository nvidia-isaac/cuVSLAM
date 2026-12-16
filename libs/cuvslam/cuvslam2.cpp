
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

#include "cuvslam/cuvslam2.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#include "common/error.h"
#include "common/isometry.h"
#include "common/rerun.h"
#include "math/twist_to_angle.h"
#include "odometry/increment_pose.h"
#include "odometry/mono_visual_odometry.h"
#include "odometry/multi_visual_odometry.h"
#include "odometry/stereo_inertial_odometry.h"
#include "odometry/svo_config.h"
#include "pipelines/visualizer.h"
#include "slam/async_slam/async_slam.h"
#include "slam/vpr/vpr_image.h"
#include "visualizer/visualizer.hpp"
#ifdef USE_CUDA
#include "odometry/rgbd_odometry.h"
#endif
#ifdef USE_CUNLS
#include "odometry/multisensor_odometry.h"
#endif

#include "cuvslam/debug_dump.h"
#include "cuvslam/internal.h"
#include "cuvslam/param_catalog.h"

namespace cuvslam {

namespace {

#ifdef USE_RERUN
bool Camera0ProvidesDepth(const odom::Settings& settings) {
  if (settings.odometry_mode == odom::OdometryMode::RGBD) {
    return settings.rgbd_settings.depth_camera_id == 0;
  }
  if (settings.odometry_mode == odom::OdometryMode::Multisensor) {
    const auto& ids = settings.multisensor_settings.depth_camera_ids;
    return std::find(ids.begin(), ids.end(), 0) != ids.end();
  }
  return false;
}

// Only 8-bit CPU images are logged; GPU buffers would need a device-to-host copy.
// A frame without a loggable camera 0 image clears the previous one (the static pinhole stays).
void LogCamera0Image(const std::vector<Image>& images) {
  auto& recording = visualizer::RerunVisualizer::getInstance().getRecordingStream();
  for (const auto& image : images) {
    if (image.camera_index != 0 || image.is_gpu_mem || image.data_type != ImageData::DataType::UINT8) {
      continue;
    }
    const auto color_model = image.encoding == ImageData::Encoding::RGB ? rerun::datatypes::ColorModel::RGB
                                                                        : rerun::datatypes::ColorModel::L;
    recording.log(pipelines::kCamera0ImageEntity,
                  rerun::Image(static_cast<const uint8_t*>(image.pixels),
                               {static_cast<uint32_t>(image.width), static_cast<uint32_t>(image.height)}, color_model));
    return;
  }
  recording.log(pipelines::kCamera0ImageEntity, rerun::Image::clear_fields());
}

// Only CPU depth images are logged; GPU buffers would need a device-to-host copy.
// A frame without a loggable camera 0 depth clears the previous one, which would otherwise be drawn at the new pose.
void LogCamera0Depth(const std::vector<Image>& depths, float depth_scale_factor) {
  auto& recording = visualizer::RerunVisualizer::getInstance().getRecordingStream();
  for (const auto& depth : depths) {
    if (depth.camera_index != 0 || depth.is_gpu_mem) {
      continue;
    }
    const rerun::WidthHeight resolution{static_cast<uint32_t>(depth.width), static_cast<uint32_t>(depth.height)};
    if (depth.data_type == ImageData::DataType::UINT16) {
      recording.log(
          pipelines::kCamera0DepthEntity,
          rerun::DepthImage(static_cast<const uint16_t*>(depth.pixels), resolution).with_meter(depth_scale_factor));
      return;
    }
    if (depth.data_type == ImageData::DataType::FLOAT32) {
      recording.log(
          pipelines::kCamera0DepthEntity,
          rerun::DepthImage(static_cast<const float*>(depth.pixels), resolution).with_meter(depth_scale_factor));
      return;
    }
  }
  recording.log(pipelines::kCamera0DepthEntity, rerun::DepthImage::clear_fields());
}
#endif

ImageEncoding ToImageEncoding(Image::Encoding mode) {
  switch (mode) {
    case Image::Encoding::MONO:
      return ImageEncoding::MONO8;
    case Image::Encoding::RGB:
      return ImageEncoding::RGB8;
  }
  throw std::invalid_argument{"Incorrect image encoding: " + std::to_string(ToUnderlying<Image::Encoding>(mode))};
}

void CreateCameraModel(const Camera& camera, std::unique_ptr<camera::ICameraModel>& camera_model) {
  Vector2T resolution{camera.size[0], camera.size[1]};
  Vector2T focal{camera.focal[0], camera.focal[1]};
  Vector2T principal{camera.principal[0], camera.principal[1]};

  // the finiteness tests are separate: a NaN passes `<` and `<=` just as happily as a valid number
  THROW_INVALID_ARG_IF(!principal.allFinite() || principal[0] < 0.0 || principal[1] < 0.0,
                       "Principal point coords must be finite and >= 0.0");
  THROW_INVALID_ARG_IF(!focal.allFinite() || focal[0] <= 0.0 || focal[1] <= 0.0,
                       "Focal length must be finite and > 0.0");
  THROW_INVALID_ARG_IF(resolution[0] <= 0 || resolution[1] <= 0, "Image width/height must be > 0");

  const auto& distortion = camera.distortion.parameters;
  THROW_INVALID_ARG_IF(std::any_of(distortion.begin(), distortion.end(), [](float p) { return !std::isfinite(p); }),
                       "Distortion parameters must be finite");

  // everything built from the extrinsics inherits a NaN: rays, epipolar curves, frustum overlap
  const auto is_finite = [](float v) { return std::isfinite(v); };
  const auto& pose = camera.rig_from_camera;
  THROW_INVALID_ARG_IF(!std::all_of(pose.rotation.begin(), pose.rotation.end(), is_finite) ||
                           !std::all_of(pose.translation.begin(), pose.translation.end(), is_finite),
                       "Camera rig_from_camera must be finite");

  camera_model = camera::CreateCameraModel(resolution, focal, principal, camera.distortion.model,
                                           camera.distortion.parameters.data(), camera.distortion.parameters.size());
  THROW_INVALID_ARG_IF(!camera_model, "Failed to create camera model with " +
                                          std::to_string(camera.distortion.parameters.size()) + " parameters");
}

void SetTrackerRigAndIntrinsics(std::vector<std::unique_ptr<camera::ICameraModel>>& cameras_models,
                                camera::Rig& internal_rig, const std::vector<Camera>& cameras) {
  internal_rig.num_cameras = cameras.size();
  cameras_models.resize(cameras.size());

  for (size_t k = 0; k < cameras.size(); ++k) {
    CreateCameraModel(cameras[k], cameras_models[k]);
    internal_rig.intrinsics[k] = cameras_models[k].get();
    {
      const Isometry3T rig_from_camera = ConvertPoseToIsometry(cameras[k].rig_from_camera);
      internal_rig.camera_from_rig[k] = rig_from_camera.inverse();
    }
  }
}

void CheckCameras(const cuvslam::Rig& rig) {
  THROW_INVALID_ARG_IF(rig.cameras.empty(), "No cameras in a rig");
  THROW_INVALID_ARG_IF(rig.cameras.size() > camera::Rig::kMaxCameras, "Number of cameras limit exceeded");
  for (const auto& cam : rig.cameras) {
    THROW_INVALID_ARG_IF(cam.size[0] != rig.cameras[0].size[0] || cam.size[1] != rig.cameras[0].size[1],
                         "All cameras resolutions must be the same");
  }
  // Check that no two cameras have identical poses
  for (size_t i = 0; i < rig.cameras.size(); i++) {
    for (size_t j = i + 1; j < rig.cameras.size(); j++) {
      const auto& p_i = rig.cameras[i].rig_from_camera;
      const auto& p_j = rig.cameras[j].rig_from_camera;
      bool same_r = std::equal(p_i.rotation.begin(), p_i.rotation.end(), p_j.rotation.begin());
      bool same_t = std::equal(p_i.translation.begin(), p_i.translation.end(), p_j.translation.begin());
      THROW_INVALID_ARG_IF(same_r && same_t,
                           "Cameras " + std::to_string(i) + " and " + std::to_string(j) + " have identical poses");
    }
  }
}

// Primary camera ids index the fixed-size internal rig, so they must name distinct cameras of the rig.
void CheckPrimaryCameras(const std::vector<uint8_t>& primary_cameras, size_t num_cameras) {
  THROW_INVALID_ARG_IF(primary_cameras.empty(), "No primary cameras");
  std::vector<bool> seen(num_cameras, false);
  for (const uint8_t cam_id : primary_cameras) {
    THROW_INVALID_ARG_IF(cam_id >= num_cameras,
                         "Primary camera " + std::to_string(cam_id) + " is not a camera of the rig");
    THROW_INVALID_ARG_IF(seen[cam_id], "Primary camera " + std::to_string(cam_id) + " is listed twice");
    seen[cam_id] = true;
  }
}

void CheckRectifiedStereoCamera(const cuvslam::Rig& rig) {
  THROW_INVALID_ARG_IF(rig.cameras.size() % 2 != 0,
                       "Rectified stereo camera mode only works with 1+ stereo cameras. "
                       "Number of cameras must be even.");
  for (size_t i = 0; i < rig.cameras.size(); ++i) {
    const auto& dist = rig.cameras[i].distortion;
    THROW_INVALID_ARG_IF(
        dist.model != Distortion::Model::Pinhole ||
            std::any_of(dist.parameters.begin(), dist.parameters.end(), [](const float& p) { return p != 0.0f; }),
        "Rectified stereo camera mode requires pinhole distortion model for camera " + std::to_string(i));
  }
  for (size_t i = 0; i < rig.cameras.size(); i += 2) {
    const auto& rot_0 = rig.cameras[i].rig_from_camera.rotation;
    const auto& rot_1 = rig.cameras[i + 1].rig_from_camera.rotation;
    THROW_INVALID_ARG_IF(
        !std::equal(rot_0.begin(), rot_0.end(), rot_1.begin(),
                    [](float a, float b) { return std::abs(a - b) < 1e-6f; }),
        "Rectified stereo camera mode requires rectified stereo cameras. Rotation matrices of cameras " +
            std::to_string(i) + " and " + std::to_string(i + 1) + " differ");
  }
}

void CheckImuCalibration(const ImuCalibration& imu_calibration) {
  Eigen::Quaternionf quat{imu_calibration.rig_from_imu.rotation.data()};
  // The user-supplied quaternion may be only near-unit (numerical drift in
  // upstream calibrations is common, ~1e-4 is normal).  Normalise before
  // building the rotation matrix so the orthonormality check below tests
  // geometric validity, not float precision.  We only reject when the
  // norm itself is degenerate (zero or NaN).
  THROW_INVALID_ARG_IF(!std::isfinite(quat.norm()) || quat.norm() < 1e-6f,
                       "IMU Calibration: rig from IMU rotation quaternion is degenerate");
  quat.normalize();
  Matrix3T rot = quat.toRotationMatrix();

  THROW_INVALID_ARG_IF(rot.array().isNaN().any() ||
                           vec<3>(imu_calibration.rig_from_imu.translation).array().isNaN().any() ||
                           !rot.inverse().isApprox(rot.transpose()) || std::abs(rot.determinant() - 1.f) > 1e-6,
                       "IMU Calibration: rig from IMU transform is not valid");
  THROW_INVALID_ARG_IF(std::isnan(imu_calibration.gyroscope_noise_density),
                       "IMU Calibration: gyroscope_noise_density is not valid");
  THROW_INVALID_ARG_IF(std::isnan(imu_calibration.gyroscope_random_walk),
                       "IMU Calibration: gyroscope_random_walk is not valid");
  THROW_INVALID_ARG_IF(std::isnan(imu_calibration.accelerometer_noise_density),
                       "IMU Calibration: accelerometer_noise_density is not valid");
  THROW_INVALID_ARG_IF(std::isnan(imu_calibration.accelerometer_random_walk),
                       "IMU Calibration: accelerometer_random_walk is not valid");
  THROW_INVALID_ARG_IF(std::isnan(imu_calibration.frequency), "IMU Calibration: IMU data frequency is not valid");
}

// Device memory is only readable when tracking runs on the GPU. The CPU pipeline dereferences
// `pixels` itself, so a device address handed to it would be read as if it were host memory.
void CheckImageMemory(const ImageData& image, bool use_gpu, const std::string& what) {
  THROW_INVALID_ARG_IF(
      image.is_gpu_mem && !use_gpu,
      "is_gpu_mem is set for " + what + ", but tracking runs on the CPU. Pass host memory or set use_gpu to true.");
}

// Checks shared by images and masks: a buffer in a memory space tracking can read, tied to a camera of the rig.
void CheckImageBuffer(const Image& image, bool use_gpu, size_t num_cameras, const std::string& what) {
  THROW_INVALID_ARG_IF(image.pixels == nullptr, "No buffer provided for " + what);
#ifdef USE_CUDA
  THROW_INVALID_ARG_IF(image.is_gpu_mem != cuda::IsGpuPointer(image.pixels), "is_gpu_mem flag mismatch for " + what);
#else
  THROW_INVALID_ARG_IF(image.is_gpu_mem, "GPU memory requires a build with CUDA support (USE_CUDA=ON) for " + what);
#endif
  CheckImageMemory(image, use_gpu, what);
  THROW_INVALID_ARG_IF(image.camera_index >= num_cameras, "camera_index >= number of cameras for " + what);
}

void CheckImages(const Odometry::ImageSet& images, bool use_gpu, int64_t frame_sync_threshold_ns,
                 const std::vector<std::unique_ptr<camera::ICameraModel>>& cameras_models) {
  THROW_INVALID_ARG_IF(images.empty(), "No images provided");
  for (size_t i = 0; i < images.size(); ++i) {
    CheckImageBuffer(images[i], use_gpu, cameras_models.size(), "image " + std::to_string(i));
    THROW_INVALID_ARG_IF(images[i].data_type != Image::DataType::UINT8,
                         "Image data type must be UINT8 for image " + std::to_string(i));
    const auto& resolution = cameras_models[images[i].camera_index].get()->getResolution();
    THROW_INVALID_ARG_IF(images[i].width != resolution[0] || images[i].height != resolution[1],
                         "Image dimensions (" + std::to_string(images[i].width) + "x" +
                             std::to_string(images[i].height) + ") do not correspond to camera resolution (" +
                             std::to_string(resolution[0]) + "x" + std::to_string(resolution[1]) + ") for image " +
                             std::to_string(i));

    for (size_t j = 0; j < i; ++j) {
      THROW_INVALID_ARG_IF(std::abs(images[i].timestamp_ns - images[j].timestamp_ns) >= frame_sync_threshold_ns,
                           "Timestamps differ by more than " + std::to_string(frame_sync_threshold_ns / 1e6) + " ms" +
                               " for images " + std::to_string(j) + ", " + std::to_string(i));
      THROW_INVALID_ARG_IF(images[j].pixels == images[i].pixels,
                           "The same image buffer for images " + std::to_string(j) + ", " + std::to_string(i));
      THROW_INVALID_ARG_IF(images[j].camera_index == images[i].camera_index,
                           "The same camera index for images " + std::to_string(j) + ", " + std::to_string(i));
    }
  }
}

// Masks travel with the images they belong to, so they must live in the same memory space.
void CheckMasks(const Odometry::ImageSet& masks, bool use_gpu,
                const std::vector<std::unique_ptr<camera::ICameraModel>>& cameras_models) {
  for (size_t i = 0; i < masks.size(); ++i) {
    const std::string what = "mask " + std::to_string(i);
    CheckImageBuffer(masks[i], use_gpu, cameras_models.size(), what);
    THROW_INVALID_ARG_IF(masks[i].data_type != Image::DataType::UINT8 || masks[i].encoding != Image::Encoding::MONO,
                         "Mask data type must be UINT8 with MONO encoding for " + what);
    THROW_INVALID_ARG_IF(masks[i].width <= 0 || masks[i].height <= 0, "Mask dimensions must be positive for " + what);
    for (size_t j = 0; j < i; ++j) {
      THROW_INVALID_ARG_IF(masks[j].camera_index == masks[i].camera_index,
                           "The same camera index for masks " + std::to_string(j) + ", " + std::to_string(i));
    }
  }
}

void FillImageSourceAndShape(const Image& image, ImageSource& source, ImageShape& shape) {
  source.data = const_cast<void*>(image.pixels);
  switch (image.data_type) {
    case Image::DataType::UINT8:
      source.type = ImageSource::U8;
      break;
    case Image::DataType::UINT16:
      source.type = ImageSource::U16;
      break;
    case Image::DataType::FLOAT32:
      source.type = ImageSource::F32;
      break;
    default:
      throw std::invalid_argument{"Unsupported image data type"};
  }
  source.memory_type = image.is_gpu_mem ? ImageSource::Device : ImageSource::Host;
  source.pitch = image.pitch;
  source.image_encoding = ToImageEncoding(image.encoding);

  shape.width = image.width;
  shape.height = image.height;
}

// First image from a primary camera (the only cameras SLAM maps with), or nullptr if there is none.
const Image* SelectVprImage(const Slam::ImageSet& images, const std::vector<uint8_t>& primary_cameras) {
  for (const auto& image : images) {
    for (const uint8_t cam_id : primary_cameras) {
      if (image.camera_index == cam_id) {
        return &image;
      }
    }
  }
  return nullptr;
}

// Validates depth images for the RGBD path: exactly one depth image is required.
void CheckDepths(const Odometry::ImageSet& depths, bool use_gpu,
                 const std::vector<std::unique_ptr<camera::ICameraModel>>& cameras_models) {
  THROW_INVALID_ARG_IF(depths.empty(), "Depth images are required for RGBD odometry");
  THROW_INVALID_ARG_IF(depths.size() > 1, "Only one depth image is supported by RGBD odometry");
  for (size_t i = 0; i < depths.size(); ++i) {
    THROW_INVALID_ARG_IF(depths[i].pixels == nullptr, "No buffer provided for depth image " + std::to_string(i));
#ifdef USE_CUDA
    THROW_INVALID_ARG_IF(depths[i].is_gpu_mem != cuda::IsGpuPointer(depths[i].pixels),
                         "is_gpu_mem flag mismatch for depth image " + std::to_string(i));
#else
    THROW_INVALID_ARG_IF(
        depths[i].is_gpu_mem,
        "GPU memory requires a build with CUDA support (USE_CUDA=ON) for depth image " + std::to_string(i));
#endif
    CheckImageMemory(depths[i], use_gpu, "depth image " + std::to_string(i));
    THROW_INVALID_ARG_IF(
        depths[i].data_type != Image::DataType::UINT16 && depths[i].data_type != Image::DataType::FLOAT32,
        "Depth data type must be UINT16 or FLOAT32");
    THROW_INVALID_ARG_IF(depths[i].camera_index >= cameras_models.size(),
                         "camera_index >= number of cameras for depth image " + std::to_string(i));
    const auto& resolution = cameras_models[depths[i].camera_index].get()->getResolution();
    THROW_INVALID_ARG_IF(depths[i].width != resolution[0] || depths[i].height != resolution[1],
                         "Depth image dimensions (" + std::to_string(depths[i].width) + "x" +
                             std::to_string(depths[i].height) + ") do not correspond to camera resolution (" +
                             std::to_string(resolution[0]) + "x" + std::to_string(resolution[1]) + ")");
  }
}

// Validates depth images for the Multisensor path: zero or more depth images, each tied to a
// distinct camera id from `expected_depth_cam_ids` (the configured depth-camera set). Permitting
// fewer than configured covers frame drops on individual depth streams.
void CheckMultisensorDepths(const Odometry::ImageSet& depths, bool use_gpu,
                            const std::vector<int32_t>& expected_depth_cam_ids,
                            const std::vector<std::unique_ptr<camera::ICameraModel>>& cameras_models) {
  for (size_t i = 0; i < depths.size(); ++i) {
    THROW_INVALID_ARG_IF(depths[i].pixels == nullptr,
                         "No buffer provided for multisensor depth image " + std::to_string(i));
#ifdef USE_CUDA
    THROW_INVALID_ARG_IF(depths[i].is_gpu_mem != cuda::IsGpuPointer(depths[i].pixels),
                         "is_gpu_mem flag mismatch for multisensor depth image " + std::to_string(i));
#else
    THROW_INVALID_ARG_IF(
        depths[i].is_gpu_mem,
        "GPU memory requires a build with CUDA support (USE_CUDA=ON) for multisensor depth image " + std::to_string(i));
#endif
    CheckImageMemory(depths[i], use_gpu, "multisensor depth image " + std::to_string(i));
    THROW_INVALID_ARG_IF(
        depths[i].data_type != Image::DataType::UINT16 && depths[i].data_type != Image::DataType::FLOAT32,
        "Multisensor depth data type must be UINT16 or FLOAT32");
    THROW_INVALID_ARG_IF(depths[i].camera_index >= cameras_models.size(),
                         "camera_index >= number of cameras for multisensor depth image " + std::to_string(i));
    const auto& resolution = cameras_models[depths[i].camera_index]->getResolution();
    THROW_INVALID_ARG_IF(depths[i].width != resolution[0] || depths[i].height != resolution[1],
                         "Multisensor depth image dimensions do not match camera resolution");
    const auto cam_id = static_cast<int32_t>(depths[i].camera_index);
    THROW_INVALID_ARG_IF(
        std::find(expected_depth_cam_ids.begin(), expected_depth_cam_ids.end(), cam_id) == expected_depth_cam_ids.end(),
        "Multisensor depth image for camera " + std::to_string(cam_id) +
            " was not configured in MultisensorSettings::depth_camera_ids");
    for (size_t j = 0; j < i; ++j) {
      THROW_INVALID_ARG_IF(depths[j].camera_index == depths[i].camera_index,
                           "Duplicate depth image for camera " + std::to_string(cam_id));
    }
  }
}

}  // anonymous namespace

// The vocabulary fit's limits, the same for a session and VprVocabularyBuilder.
void CheckVocabularyFit(const slam::vpr::VprOptions& options) {
  THROW_INVALID_ARG_IF(options.min_training_keyframes == 0,
                       "slam.vpr_options.min_training_keyframes must be at least 1.");
  THROW_INVALID_ARG_IF(options.max_training_keyframes < options.min_training_keyframes,
                       "slam.vpr_options.max_training_keyframes must be at least "
                       "slam.vpr_options.min_training_keyframes.");
}

// Copy a user image into a grayscale host VprImage, which VPR may keep after the call returns.
slam::vpr::VprImage MakeVprImage(const ImageData& image, const bool use_gpu) {
  if (image.pixels == nullptr || image.width <= 0 || image.height <= 0) {
    return slam::vpr::VprImage{};
  }
  THROW_INVALID_ARG_IF(image.data_type != ImageData::DataType::UINT8,
                       "Place recognition images must use ImageData::DataType::UINT8");

#ifdef USE_CUDA
  THROW_INVALID_ARG_IF(image.is_gpu_mem != cuda::IsGpuPointer(image.pixels),
                       "is_gpu_mem flag mismatch for the place recognition image");
#else
  THROW_INVALID_ARG_IF(image.is_gpu_mem,
                       "GPU memory requires a build with CUDA support (USE_CUDA=ON) for the place recognition image");
#endif

  const int channels = image.encoding == ImageData::Encoding::RGB ? 3 : 1;
  const auto format =
      image.encoding == ImageData::Encoding::RGB ? slam::vpr::VprPixelFormat::kRgb8 : slam::vpr::VprPixelFormat::kMono8;

  if (!image.is_gpu_mem) {
    // Host images are tightly packed; pitch applies to GPU memory only.
    return slam::vpr::MakeVprImage(image.pixels, image.width, image.height, 0, format);
  }

#ifdef USE_CUDA
  CheckImageMemory(image, use_gpu, "place recognition image");
  // A vertically flipped array has a negative pitch; copying forward from its first row would leave the buffer.
  THROW_INVALID_ARG_IF(image.pitch < 0, "Place recognition images in GPU memory need a non-negative pitch.");
  const size_t row_bytes = static_cast<size_t>(image.width) * channels;
  const size_t pitch = image.pitch > 0 ? static_cast<size_t>(image.pitch) : row_bytes;
  std::vector<uint8_t> host(row_bytes * static_cast<size_t>(image.height));
  CUDA_CHECK(cudaMemcpy2D(host.data(), row_bytes, image.pixels, pitch, row_bytes, static_cast<size_t>(image.height),
                          cudaMemcpyDeviceToHost));
  return slam::vpr::MakeVprImage(host.data(), image.width, image.height, 0, format);
#else
  (void)use_gpu;
  (void)channels;
  THROW_INVALID_ARG_IF(true, "GPU memory requires a build with CUDA support (USE_CUDA=ON)");
  return slam::vpr::VprImage{};
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Public API
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void SetVerbosity(int verbosity) {
  constexpr Trace::Verbosity max_allowed =
#if defined(NDEBUG)
      Trace::Verbosity::Message;
#else
      Trace::Verbosity::Debug;
#endif
  Trace::SetVerbosity(Trace::ToVerbosity(verbosity, max_allowed));
}

void WarmUpGPU() { WarmUpGpuImpl(); }

bool IsCudaBuild() {
#ifdef USE_CUDA
  return true;
#else
  return false;
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Odometry class implementation
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// using ImageContexts = std::unordered_map<CameraId, std::shared_ptr<Odometry::State::Context>>;

class Odometry::Impl {
public:
  // Every odometry.* value, in one place. Declared first, so it outlives the components that read it.
  odom::Settings settings;
  // objects
  camera::Rig rig;  // rig and cameras_models
  camera::FrustumIntersectionGraph fig;
  std::vector<std::unique_ptr<camera::ICameraModel>> cameras_models;
  std::unique_ptr<sof::ImageManager> image_manager;
  std::unique_ptr<odom::IVisualOdometry> visual_odometry;
  // state
  FrameId frame_id{0};
  sof::Images prev_image_ptrs;
  Sources image_sources;
  Sources masks_sources;
  DepthSources depth_sources;
  Metas image_metas;
  sof::Images curr_image_ptrs;
  Isometry3T prev_abs_pose{Isometry3T::Identity()};
  int64_t last_timestamp_ns{std::numeric_limits<int64_t>::min()};
  int64_t last_frame_timestamp_ns;
  Isometry3T last_delta{Isometry3T::Identity()};
  State::ContextMap image_contexts;
  int64_t frame_sync_threshold_ns{1'000'000};  // 1 ms
  // stats
  std::unordered_map<uint64_t, Vector3f> final_landmarks;

  // Inertial mode fuses the rig's IMU; Multisensor mode fuses it when the rig has one.
  bool ImuFusionEnabled() const {
    return settings.odometry_mode == odom::OdometryMode::Inertial ||
           (settings.odometry_mode == odom::OdometryMode::Multisensor && settings.multisensor_settings.with_imu);
  }

  // data helpers

  // if camera_index == std::numeric_limits<uint32_t>::max() will return observations for all cameras
  void GetLastObservations(uint32_t camera_index, std::vector<Observation>& observations) const {
    const auto& stat = visual_odometry->get_last_stat();
    THROW_INVALID_ARG_IF(stat == nullptr, "Set enable_observations_export to true to get last observations");
    observations.clear();
    if (camera_index == std::numeric_limits<uint32_t>::max()) {
      observations.reserve(stat->tracks2d.size());
      for (const auto& t : stat->tracks2d) {
        observations.emplace_back(Observation{t.track_id, t.uv.x(), t.uv.y(), t.cam_id});
      }
    } else {
      observations.reserve(stat->tracks2d.size() / fig.primary_cameras().size());
      for (const auto& t : stat->tracks2d) {
        if (t.cam_id == camera_index) {
          observations.emplace_back(Observation{t.track_id, t.uv.x(), t.uv.y(), t.cam_id});
        }
      }
    }
  }

  void GetLastLandmarks(std::vector<Landmark>& landmarks) const {
    const auto& stat = visual_odometry->get_last_stat();
    THROW_INVALID_ARG_IF(stat == nullptr, "Set enable_landmarks_export to true to get last landmarks");
    landmarks.clear();
    landmarks.reserve(stat->tracks3d.size());
    for (const auto& t : stat->tracks3d) {
      landmarks.emplace_back(Landmark{t.first, {{t.second.x(), t.second.y(), t.second.z()}}});
    }
  }
};

Odometry::Odometry(Odometry&&) noexcept = default;

Odometry::~Odometry() = default;

Odometry::Odometry(const Rig& rig, const std::vector<ParamValue>& params) {
  auto tracker{std::make_unique<Odometry::Impl>()};
  odom::Settings& settings = tracker->settings;
  // Every value starts at its default and params change it; keys of other components are skipped.
  SetOrThrow(odom::kSettingsFields, &settings, params, params::Stage::kCreate);
  const odom::OdometryMode mode = settings.odometry_mode;

  THROW_INVALID_ARG_IF(settings.use_gpu && !IsCudaBuild(),
                       "odometry.use_gpu requires a build with CUDA support (USE_CUDA=ON)");
  std::string message;
  TracePrintIf(settings.use_gpu && !CheckCudaCompatibility(message), "[WARNING] %s\n", message.c_str());
  CheckCameras(rig);

  THROW_INVALID_ARG_IF(mode == odom::OdometryMode::Inertial && rig.imus.empty(),
                       "IMU fusion is enabled, but IMU calibration is not provided");
  THROW_INVALID_ARG_IF(rig.imus.size() > 1, "Only one IMU sensor is supported");

  // The values that come from the rig and the mode; they have no keys.
  settings.verbose = Trace::GetVerbosity() > Trace::Verbosity::None;
  settings.multisensor_settings.with_imu = mode == odom::OdometryMode::Multisensor && !rig.imus.empty();
  const bool imu_fusion_enabled = tracker->ImuFusionEnabled();
  // Inertial bundler with IMU fusion, visual otherwise; on the GPU only with use_gpu in CUDA builds.
  settings.sba_settings.mode = sba::SelectMode(imu_fusion_enabled, settings.use_gpu);
  // Use only first camera border settings. Other camera border settings are ignored now.
  settings.sof_settings.border_top = rig.cameras[0].border_top;
  settings.sof_settings.border_bottom = rig.cameras[0].border_bottom;
  settings.sof_settings.border_left = rig.cameras[0].border_left;
  settings.sof_settings.border_right = rig.cameras[0].border_right;
  if (settings.sof_settings.rectified_stereo_camera) {
    CheckRectifiedStereoCamera(rig);
  }

  SetTrackerRigAndIntrinsics(tracker->cameras_models, tracker->rig, rig.cameras);

  // Build the frustum-intersection graph. Each odometry mode contributes a different depth-camera
  // list and stereo-depth-tracking choice; collect them up front for clarity.
  std::vector<CameraId> depth_ids;
  bool enable_depth_stereo_tracking_fig = false;
  if (mode == odom::OdometryMode::RGBD) {
    const int32_t depth_camera_id = settings.rgbd_settings.depth_camera_id;
    THROW_INVALID_ARG_IF(depth_camera_id < 0 || static_cast<size_t>(depth_camera_id) >= rig.cameras.size(),
                         "odometry.rgbd_settings.depth_camera_id (" + std::to_string(depth_camera_id) +
                             ") is not a camera id of the rig");
    depth_ids.push_back(static_cast<CameraId>(depth_camera_id));
    enable_depth_stereo_tracking_fig = settings.rgbd_settings.enable_depth_stereo_tracking;
  } else if (mode == odom::OdometryMode::Multisensor) {
    depth_ids.reserve(settings.multisensor_settings.depth_camera_ids.size());
    for (int32_t id : settings.multisensor_settings.depth_camera_ids) {
      THROW_INVALID_ARG_IF(id < 0 || static_cast<size_t>(id) >= rig.cameras.size(),
                           "odometry.multisensor_settings.depth_camera_ids contains out-of-range camera id");
      THROW_INVALID_ARG_IF(std::find(depth_ids.begin(), depth_ids.end(), static_cast<CameraId>(id)) != depth_ids.end(),
                           "odometry.multisensor_settings.depth_camera_ids contains duplicate camera id");
      depth_ids.push_back(static_cast<CameraId>(id));
    }
    enable_depth_stereo_tracking_fig = settings.multisensor_settings.enable_depth_stereo_tracking;
  } else {
    depth_ids.push_back(static_cast<CameraId>(0));
  }
  camera::FigSettings fig_settings{
      /*.mode=*/settings.sof_settings.multicam_mode,
      /*.depth_ids=*/depth_ids,
      /*.allow_stereo_track_for_depth=*/enable_depth_stereo_tracking_fig,
      /*.manual_setup=*/settings.sof_settings.multicam_setup,
  };
  tracker->fig = camera::FrustumIntersectionGraph(tracker->rig, fig_settings);
  if (!tracker->fig.is_valid()) {
    if (mode == odom::OdometryMode::Multisensor) {
      throw std::invalid_argument{
          "Bad calibration. Multisensor mode needs at least one RGB-D camera configured in "
          "odometry.multisensor_settings.depth_camera_ids or one camera pair with overlapping frustums."};
    }
    throw std::invalid_argument{
        "Bad calibration. cuVSLAM needs at least one stereo pair for Multicamera or Inertial mode."};
  }

  if (imu_fusion_enabled) {
    const auto& imu_calibration = rig.imus[0];
    CheckImuCalibration(imu_calibration);
    const Isometry3T rig_from_imu = ConvertPoseToIsometry(imu_calibration.rig_from_imu);
    settings.imu_calibration =
        imu::ImuCalibration(rig_from_imu, imu_calibration.gyroscope_noise_density,
                            imu_calibration.gyroscope_random_walk, imu_calibration.accelerometer_noise_density,
                            imu_calibration.accelerometer_random_walk, imu_calibration.frequency);
  }

  switch (mode) {
    case odom::OdometryMode::Multicamera: {
      tracker->visual_odometry =
          std::make_unique<odom::MultiVisualOdometry>(tracker->rig, tracker->fig, settings, settings.use_gpu);
      break;
    }
    case odom::OdometryMode::Inertial: {
      tracker->visual_odometry = std::make_unique<odom::StereoInertialOdometry>(
          tracker->rig, tracker->fig, settings, settings.use_gpu, settings.debug_imu_mode,
          /*disable_fusion_except_gravity=*/true);
      break;
    }
    case odom::OdometryMode::Mono: {
      // Mono estimates camera 0's pose and reports its landmarks in camera 0's frame, so camera 0 has to be the
      // rig origin for the tracker to report rig poses and rig space landmark coordinates.
      const Pose& rig_from_camera = rig.cameras[0].rig_from_camera;
      THROW_INVALID_ARG_IF(
          rig_from_camera.rotation != Pose{}.rotation || rig_from_camera.translation != Pose{}.translation,
          "Mono mode tracks camera 0 as the rig, so cameras[0].rig_from_camera must be identity");
      tracker->visual_odometry = std::make_unique<odom::MonoVisualOdometry>(tracker->rig, settings, settings.use_gpu);
      break;
    }
    case odom::OdometryMode::RGBD: {
#ifdef USE_CUDA
      tracker->visual_odometry =
          std::make_unique<odom::RGBDOdometry>(tracker->rig, tracker->fig, settings, settings.use_gpu);
      break;
#else
      throw std::invalid_argument{"odometry.odometry_mode rgbd requires a build with CUDA support (USE_CUDA=ON)"};
#endif
    }
    case odom::OdometryMode::Multisensor: {
#ifdef USE_CUNLS
      tracker->visual_odometry =
          std::make_unique<odom::MultisensorOdometry>(tracker->rig, tracker->fig, settings, settings.use_gpu);
      break;
#else
      throw std::invalid_argument{
          "odometry.odometry_mode multisensor requires a build with cuNLS support (USE_CUNLS=ON)"};
#endif
    }
    default:
      throw std::invalid_argument{"Unsupported odometry mode " + std::to_string(ToUnderlying(mode))};
  }
  tracker->visual_odometry->enable_stat(settings.enable_observations_export || settings.enable_landmarks_export ||
                                        settings.enable_final_landmarks_export);

  RERUN(pipelines::logCameraPinhole, *tracker->rig.intrinsics[0], pipelines::kCamera0ImageEntity);
#ifdef USE_RERUN
  if (Camera0ProvidesDepth(settings)) {
    pipelines::logCameraPinhole(*tracker->rig.intrinsics[0], pipelines::kCamera0DepthEntity);
  }
#endif

  // Each depth-providing camera draws from the depth-capable pool, every other camera from the
  // no-depth pool. Both pools must hold cache_size contexts per camera so the pipeline can keep
  // the previous frame plus async pipelining slots alive while the current frame is being tracked.
  const size_t cache_size = 4;
  size_t num_depth_cams = 0;
  if (mode == odom::OdometryMode::RGBD) {
    num_depth_cams = 1;
  } else if (mode == odom::OdometryMode::Multisensor) {
    num_depth_cams = settings.multisensor_settings.depth_camera_ids.size();
  }
  const size_t num_no_depth_cams = rig.cameras.size() - num_depth_cams;
  tracker->image_manager = std::make_unique<sof::ImageManager>();
  ImageShape shape{rig.cameras[0].size[0], rig.cameras[0].size[1]};
  tracker->image_manager->init(shape, num_no_depth_cams * cache_size, settings.use_gpu, num_depth_cams * cache_size);

  impl = std::move(tracker);

  DumpConfiguration(impl->settings.debug_dump_directory, rig, impl->settings, GetParams());
}

void Odometry::RegisterImuMeasurement(uint32_t sensor_index, const ImuMeasurement& imu) {
  THROW_INVALID_ARG_IF(!impl->ImuFusionEnabled(), "IMU fusion is not enabled");
  THROW_INVALID_ARG_IF(sensor_index != 0, "Only one IMU sensor is supported");
  THROW_INVALID_ARG_IF(imu.timestamp_ns < impl->last_timestamp_ns, "Timestamps are non-monotonic");
  impl->last_timestamp_ns = imu.timestamp_ns;

  DumpRegisterImuMeasurementCall(impl->settings.debug_dump_directory, imu);

  Vector3T acc(imu.linear_accelerations[0], imu.linear_accelerations[1], imu.linear_accelerations[2]);
  Vector3T gyro(imu.angular_velocities[0], imu.angular_velocities[1], imu.angular_velocities[2]);

  const imu::ImuMeasurement m = {imu.timestamp_ns, acc, gyro};
  if (impl->settings.odometry_mode == odom::OdometryMode::Inertial) {
    static_cast<odom::StereoInertialOdometry*>(impl->visual_odometry.get())->add_imu_measurement(m);
  } else {
#ifdef USE_CUNLS
    static_cast<odom::MultisensorOdometry*>(impl->visual_odometry.get())->add_imu_measurement(m);
#else
    throw std::invalid_argument{"Multisensor IMU fusion requires a build with USE_CUNLS"};
#endif
  }
}

PoseEstimate Odometry::Track(const ImageSet& images, const ImageSet& masks, const ImageSet& depths) {
  CheckImages(images, impl->settings.use_gpu, impl->frame_sync_threshold_ns, impl->cameras_models);
  CheckMasks(masks, impl->settings.use_gpu, impl->cameras_models);
  if (impl->settings.odometry_mode == odom::OdometryMode::RGBD) {
    CheckDepths(depths, impl->settings.use_gpu, impl->cameras_models);
  } else if (impl->settings.odometry_mode == odom::OdometryMode::Multisensor) {
    CheckMultisensorDepths(depths, impl->settings.use_gpu, impl->settings.multisensor_settings.depth_camera_ids,
                           impl->cameras_models);
  } else {
    THROW_INVALID_ARG_IF(!depths.empty(), "Depth images are only accepted for RGBD or Multisensor odometry");
  }
  DumpTrackCall(impl->settings.debug_dump_directory, impl->frame_id, images, masks, depths);

  Sources& image_sources = impl->image_sources;
  Sources& masks_sources = impl->masks_sources;
  DepthSources& depth_sources = impl->depth_sources;
  Metas& image_metas = impl->image_metas;
  sof::Images& cuvslam_images_ptrs = impl->curr_image_ptrs;

  const auto num_cameras = static_cast<size_t>(impl->rig.num_cameras);
  image_sources.assign(num_cameras, {});
  masks_sources.assign(num_cameras, {});
  depth_sources.assign(num_cameras, {});
  image_metas.assign(num_cameras, {});
  cuvslam_images_ptrs.assign(num_cameras, nullptr);
  if (impl->prev_image_ptrs.size() != num_cameras) {
    impl->prev_image_ptrs.assign(num_cameras, nullptr);
  }
  impl->image_contexts.clear();

  const FrameId frame_id = impl->frame_id++;
  const int64_t current_time_ns = images[0].timestamp_ns;
  THROW_INVALID_ARG_IF(current_time_ns < impl->last_timestamp_ns, "Timestamps are non-monotonic");

  const bool has_prev_images = std::any_of(impl->prev_image_ptrs.begin(), impl->prev_image_ptrs.end(),
                                           [](const auto& image) { return image != nullptr; });
  if (has_prev_images) {
    THROW_INVALID_ARG_IF(current_time_ns <= impl->last_frame_timestamp_ns,
                         "Frame timestamps must be strictly increasing");
    auto current_frame_delta_ns = current_time_ns - impl->last_frame_timestamp_ns;
    const auto max_frame_delta_ns = static_cast<int64_t>(impl->settings.max_frame_delta_s * 1e9);
    TraceWarningIf(current_frame_delta_ns > max_frame_delta_ns,
                   "Delta between frames at frame %zu is %.0f ms that is longer than desired %.0f ms. Check camera fps "
                   "and sync settings.",
                   frame_id, current_frame_delta_ns / 1e6, max_frame_delta_ns / 1e6);
  }
  impl->last_timestamp_ns = current_time_ns;
  impl->last_frame_timestamp_ns = current_time_ns;
  // Rerun timelines are thread-local: set them on the caller's thread so VO logs land on frame_id/timestamp.
  RERUN(visualizer::RerunVisualizer::getInstance().setupTimeline, frame_id, current_time_ns);
  RERUN(LogCamera0Image, images);
#ifdef USE_RERUN
  if (Camera0ProvidesDepth(impl->settings)) {
    LogCamera0Depth(depths, impl->settings.odometry_mode == odom::OdometryMode::RGBD
                                ? impl->settings.rgbd_settings.depth_scale_factor
                                : impl->settings.multisensor_settings.depth_scale_factor);
  }
#endif

  for (const auto& image : images) {
    bool is_rgbd = false;
    auto cam_id = image.camera_index;
    ImageSource& source = image_sources[cam_id];
    ImageSource& mask_source = masks_sources[cam_id];  // a mask for each image is required even if it is empty
    ImageMeta& meta = image_metas[cam_id];

    meta.frame_id = frame_id;
    meta.camera_index = cam_id;
    meta.timestamp = current_time_ns;

    FillImageSourceAndShape(image, source, meta.shape);

    auto mask_it =
        std::find_if(masks.begin(), masks.end(), [&cam_id](const auto& mask) { return mask.camera_index == cam_id; });
    if (mask_it != masks.end()) {
      FillImageSourceAndShape(*mask_it, mask_source, meta.mask_shape);
    }

    // RGBD: exactly one depth image (validated in CheckDepths) → match it to its camera id.
    if (impl->settings.odometry_mode == odom::OdometryMode::RGBD && depths[0].camera_index == cam_id) {
      auto& depth_source = depth_sources[cam_id];
      FillImageSourceAndShape(depths[0], depth_source, meta.shape);
      meta.pixel_scale_factor = impl->settings.rgbd_settings.depth_scale_factor;
      is_rgbd = true;
    }
    // Multisensor: any of the supplied depth images can match this camera id (multi-RGBD rigs).
    if (impl->settings.odometry_mode == odom::OdometryMode::Multisensor) {
      for (const auto& depth : depths) {
        if (depth.camera_index == cam_id) {
          auto& depth_source = depth_sources[cam_id];
          FillImageSourceAndShape(depth, depth_source, meta.shape);
          meta.pixel_scale_factor = impl->settings.multisensor_settings.depth_scale_factor;
          is_rgbd = true;
          break;
        }
      }
    }

    sof::ImageContextPtr ptr = is_rgbd ? impl->image_manager->acquire_with_depth() : impl->image_manager->acquire();
    THROW_RUNTIME_ERROR_IF(ptr == nullptr, "Failed to acquire image context from image_manager");
    ptr->set_image_meta(meta);
    cuvslam_images_ptrs[cam_id] = ptr;
    impl->image_contexts.insert({cam_id, std::static_pointer_cast<Odometry::State::Context>(ptr)});
  }

  Matrix6T static_info_exp = Matrix6T::Identity();
  bool result = impl->visual_odometry->track(image_sources, depth_sources, cuvslam_images_ptrs, impl->prev_image_ptrs,
                                             masks_sources, impl->last_delta, static_info_exp);

  for (CameraId cam_id = 0; cam_id < cuvslam_images_ptrs.size(); ++cam_id) {
    if (cuvslam_images_ptrs[cam_id] != nullptr) {
      impl->prev_image_ptrs[cam_id] = cuvslam_images_ptrs[cam_id];
    }
  }

  if (result) {
    impl->prev_abs_pose = odom::increment_pose(impl->prev_abs_pose, impl->last_delta);
  } else {
#ifdef USE_RERUN
    // No new camera pose is logged, so this frame's depth would be drawn at the previous pose.
    if (Camera0ProvidesDepth(impl->settings)) {
      visualizer::RerunVisualizer::getInstance().getRecordingStream().log(pipelines::kCamera0DepthEntity,
                                                                          rerun::DepthImage::clear_fields());
    }
#endif
    return PoseEstimate{};
  }
  const Isometry3T internal_pose = impl->prev_abs_pose;
  RERUN(pipelines::logCameraPose, internal_pose * impl->rig.camera_from_rig[0].inverse(), pipelines::kCamera0Entity);

  // static pose covariance in exponential mapping form in WCS
  const Matrix6T static_pose_covariance_exp = static_info_exp.ldlt().solve(Matrix6T::Identity());
  // static pose covariance in WCS, ordered as [x, y, z, roll, pitch, yaw]
  const Matrix6T static_pose_covariance_xyz_rpy =
      math::PoseCovToXYZRollPitchYawCov(static_pose_covariance_exp, internal_pose);

  PoseEstimate pose_estimate;
  pose_estimate.timestamp_ns = current_time_ns;
  PoseWithCovariance pose_with_covariance;
  pose_with_covariance.pose = ConvertIsometryToPose(internal_pose);
  mat<6>(pose_with_covariance.covariance_xyz_rpy) = static_pose_covariance_xyz_rpy;
  pose_estimate.world_from_rig = pose_with_covariance;

  if (impl->settings.enable_final_landmarks_export) {
    const auto& stat = impl->visual_odometry->get_last_stat();
    assert(stat != nullptr);  // Final landmarks need to be saved, but VO stats are not enabled; this should not happen

    for (const auto& t : stat->tracks3d) {
      const TrackId id = t.first;
      const Vector3T internal_lm = internal_pose * t.second;
      impl->final_landmarks[id] = {{internal_lm.x(), internal_lm.y(), internal_lm.z()}};
    }
  }

  return pose_estimate;
}

std::vector<Observation> Odometry::GetLastObservations(uint32_t camera_index) const {
  std::vector<Observation> observations;
  THROW_INVALID_ARG_IF(camera_index > static_cast<uint32_t>(impl->rig.num_cameras), "Camera index out of range");
  impl->GetLastObservations(camera_index, observations);
  return observations;
}

std::vector<Landmark> Odometry::GetLastLandmarks() const {
  std::vector<Landmark> landmarks;
  impl->GetLastLandmarks(landmarks);
  return landmarks;
}

std::optional<Odometry::Gravity> Odometry::GetLastGravity() const {
  THROW_INVALID_ARG_IF(!impl->ImuFusionEnabled(), "IMU fusion is disabled");

  std::optional<Vector3T> gravity_estimate;
  if (impl->settings.odometry_mode == odom::OdometryMode::Inertial) {
    gravity_estimate = static_cast<odom::StereoInertialOdometry*>(impl->visual_odometry.get())->get_gravity();
  } else {
#ifdef USE_CUNLS
    gravity_estimate = static_cast<odom::MultisensorOdometry*>(impl->visual_odometry.get())->get_gravity();
#endif
  }
  if (!gravity_estimate.has_value()) {
    return std::nullopt;  // Gravity is not available yet
  }

  const auto& internal_g = gravity_estimate.value();
  return Gravity{internal_g.x(), internal_g.y(), internal_g.z()};
}

std::optional<Odometry::ImuState> Odometry::GetImuState() const {
  THROW_INVALID_ARG_IF(!impl->ImuFusionEnabled(), "IMU fusion is disabled");

  if (impl->settings.odometry_mode == odom::OdometryMode::Inertial) {
    const auto s = static_cast<odom::StereoInertialOdometry*>(impl->visual_odometry.get())->GetImuState();
    if (!s.has_value()) return std::nullopt;
    return ImuState{
        {s->velocity.x(), s->velocity.y(), s->velocity.z()},
        {s->gyro_bias.x(), s->gyro_bias.y(), s->gyro_bias.z()},
        {s->acc_bias.x(), s->acc_bias.y(), s->acc_bias.z()},
    };
  }
#ifdef USE_CUNLS
  const auto s = static_cast<odom::MultisensorOdometry*>(impl->visual_odometry.get())->GetImuState();
  if (!s.has_value()) return std::nullopt;
  return ImuState{
      {s->velocity.x(), s->velocity.y(), s->velocity.z()},
      {s->gyro_bias.x(), s->gyro_bias.y(), s->gyro_bias.z()},
      {s->acc_bias.x(), s->acc_bias.y(), s->acc_bias.z()},
  };
#else
  return std::nullopt;
#endif
}

void Odometry::GetState(Odometry::State& state) const {
  const auto& stat = impl->visual_odometry->get_last_stat();
  THROW_INVALID_ARG_IF(stat == nullptr, "Enable export of observations and/or landmarks to get state");
  state.frame_id = impl->frame_id - 1;  // frame_id is incremented after tracking, so we need to subtract 1
  state.timestamp_ns = impl->last_frame_timestamp_ns;
  state.delta = ConvertIsometryToPose(impl->last_delta);
  state.keyframe = stat->keyframe;
  state.warming_up = stat->heating;
  state.gravity = impl->ImuFusionEnabled() ? GetLastGravity() : std::nullopt;
  impl->GetLastObservations(std::numeric_limits<uint32_t>::max(), state.observations);
  impl->GetLastLandmarks(state.landmarks);
  state.context = impl->image_contexts;
}

std::unordered_map<uint64_t, Vector3f> Odometry::GetFinalLandmarks() const {
  const auto& stat = impl->visual_odometry->get_last_stat();
  THROW_INVALID_ARG_IF(stat == nullptr, "Set enable_final_landmarks_export to true to get final landmarks");
  // final_landmarks are already in OpenCV coordinate system
  return impl->final_landmarks;
}

const std::vector<uint8_t>& Odometry::GetPrimaryCameras() const { return impl->fig.primary_cameras(); }

void Odometry::SetParams(const std::vector<ParamValue>& params) {
  SetOrThrow(odom::kSettingsFields, &impl->settings, params, params::Stage::kRunning);
}

std::vector<ParamValue> Odometry::GetParams() const {
  return ToParamValues(params::Get(ParamIndex(), odom::kSettingsFields, &impl->settings, /*non_default_only=*/false));
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Slam class implementation
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

class Slam::Impl {
public:
  camera::Rig rig_;
  std::vector<std::unique_ptr<camera::ICameraModel>> cameras_models_;
  std::vector<uint8_t> primary_cameras_;
  // Keeps every slam.* value, in one place: Settings().
  std::unique_ptr<slam::AsyncSlam> async_slam_;
  std::atomic<uint64_t> frame_id_ = 0;

  // views
  static constexpr auto kMaxDataLayer = ToUnderlying(DataLayer::Max);
  std::shared_ptr<slam::ViewManager<slam::ViewLandmarks>> landmarks_views_[kMaxDataLayer];
  std::shared_ptr<Landmarks> landmarks_[kMaxDataLayer];
  std::shared_ptr<slam::ViewManager<slam::ViewPoseGraph>> pose_graph_view_;
  std::shared_ptr<PoseGraph> pose_graph_;  // return type is different, so cannot just return a pointer to a view

  slam::AsyncSlamOptions& Settings() { return async_slam_->Options(); }
  const slam::AsyncSlamOptions& Settings() const { return async_slam_->Options(); }

  Impl(const Rig& rig, const std::vector<uint8_t>& primary_cameras, const std::vector<ParamValue>& params)
      : primary_cameras_(primary_cameras) {
    // Every value starts at its default and params change it; keys of other components are skipped. AsyncSlam keeps
    // the result.
    slam::AsyncSlamOptions settings;
    SetOrThrow(slam::kAsyncSlamOptionsFields, &settings, params, params::Stage::kCreate);
    settings.pose_for_frame_required = true;  // required for localization

    THROW_INVALID_ARG_IF(settings.use_gpu && !IsCudaBuild(),
                         "slam.use_gpu requires a build with CUDA support (USE_CUDA=ON)");
    std::string message;
    TracePrintIf(settings.use_gpu && !CheckCudaCompatibility(message), "[WARNING] %s\n", message.c_str());

    // Slam can be constructed on its own, so it cannot rely on Odometry having vetted the rig
    CheckCameras(rig);
    CheckPrimaryCameras(primary_cameras, rig.cameras.size());

    SetTrackerRigAndIntrinsics(cameras_models_, rig_, rig.cameras);

    const slam::vpr::VprOptions& vpr = settings.vpr_options;
    THROW_INVALID_ARG_IF(vpr.enabled && !settings.use_gpu,
                         "slam.vpr_options.enabled runs AnyLoc as a TensorRT engine on the GPU, so it needs "
                         "slam.use_gpu.");
    const slam::vpr::VprOptions defaults;
    const bool fit_changed = vpr.min_training_keyframes != defaults.min_training_keyframes ||
                             vpr.max_training_keyframes != defaults.max_training_keyframes;
    THROW_INVALID_ARG_IF(!vpr.enabled && (!vpr.vocabulary_path.empty() || fit_changed),
                         "slam.vpr_options.vocabulary_path, min_training_keyframes and max_training_keyframes "
                         "configure place recognition, so they need slam.vpr_options.enabled.");
    THROW_INVALID_ARG_IF(!vpr.vocabulary_path.empty() && fit_changed,
                         "slam.vpr_options.vocabulary_path replaces the per-session vocabulary fit of "
                         "min_training_keyframes and max_training_keyframes; leave them at their defaults.");
    CheckVocabularyFit(vpr);
    THROW_INVALID_ARG_IF(settings.loop_closure_solver_type == slam::LoopClosureSolverType::kVpr && !vpr.enabled,
                         "slam.loop_closure_solver_type is vpr but slam.vpr_options.enabled is false.");
    if (settings.gt_align_mode) {
      THROW_INVALID_ARG_IF(!settings.reproduce_mode, "slam.reproduce_mode should be enabled for slam.gt_align_mode.");
      THROW_INVALID_ARG_IF(settings.planar_constraints,
                           "slam.planar_constraints should be disabled for slam.gt_align_mode.");
      THROW_INVALID_ARG_IF(settings.loop_closure_solver_type != slam::LoopClosureSolverType::kTwoStepsEasy,
                           "slam.loop_closure_solver_type should be two_steps_easy for slam.gt_align_mode.");
    }
    async_slam_ = std::make_unique<slam::AsyncSlam>(rig_, primary_cameras_, settings);

    if (Settings().enable_reading_internals) {
      pose_graph_view_ = std::make_shared<slam::ViewManager<slam::ViewPoseGraph>>();
      pose_graph_ = std::make_shared<PoseGraph>();

      for (DataLayer layer : {DataLayer::Map, DataLayer::LoopClosure, DataLayer::Landmarks}) {
        landmarks_views_[ToUnderlying(layer)] = std::make_shared<slam::ViewManager<slam::ViewLandmarks>>();
        landmarks_[ToUnderlying(layer)] = std::make_shared<Landmarks>();
      }

      async_slam_->SetLandmarksView(landmarks_views_[ToUnderlying(DataLayer::Map)]);
      async_slam_->SetLoopClosureView(landmarks_views_[ToUnderlying(DataLayer::LoopClosure)]);
      async_slam_->SetPoseGraphView(pose_graph_view_);
    }
  }

  ~Impl() = default;

  void Track(FrameId frame_id, int64_t timestamp_ns, const odom::IVisualOdometry::VOFrameStat& stat,
             const Isometry3T& delta, const sof::Images& images) {
    sof::Images slam_images(rig_.num_cameras, nullptr);
    // only pass images for primary cameras; TODO: custom primary cameras
    for (CameraId cam_id : primary_cameras_) {
      if (cam_id < images.size() && images[cam_id] != nullptr) {
        slam_images[cam_id] = images[cam_id];
      }
    }
    async_slam_->TrackResult(frame_id, timestamp_ns, stat, slam_images, delta);
    // for synchronous execution:
    async_slam_->ProcessInputSynchronously();
  }
};

Slam::Slam(const Rig& rig, const std::vector<uint8_t>& primary_cameras, const std::vector<ParamValue>& params)
    : impl(std::make_unique<Impl>(rig, primary_cameras, params)) {}

Slam::Slam(Slam&& other) noexcept = default;

Slam::~Slam() {
  // The SLAM thread releases callbacks after running them, so one that held the last owner lands here. That thread
  // cannot join itself, and a teardown left running elsewhere can outlive the process and crash its exit.
  if (impl && impl->async_slam_->IsWorkerThread()) {
    TraceError("Slam destroyed on its own SLAM thread: a callback held the last reference to it");
    std::terminate();
  }
}

void Slam::Track(const Odometry::State& state, const Pose* gt_pose) {
  // Convert from public API types to internal types
  Isometry3T internal_delta = ConvertPoseToIsometry(state.delta);
  if (impl->Settings().gt_align_mode) {
    THROW_INVALID_ARG_IF(gt_pose == nullptr, "gt_pose should be provided if gt_align_mode is enabled.");
    const Isometry3T prev_pose = impl->async_slam_->GetSlamPose();
    internal_delta = prev_pose.inverse() * ConvertPoseToIsometry(*gt_pose);
    internal_delta.linear() = common::CalculateRotationFromSVD(internal_delta.matrix());
  } else {
    THROW_INVALID_ARG_IF(gt_pose != nullptr, "gt_pose should be nullptr if gt_align_mode is disabled.");
  }

  odom::IVisualOdometry::VOFrameStat stat;
  stat.keyframe = state.keyframe;
  stat.heating = state.warming_up;

  // Convert observations to tracks2d
  stat.tracks2d.reserve(state.observations.size());
  for (const auto& obs : state.observations) {
    Track2D track;
    track.track_id = obs.id;
    track.uv = Vector2T(obs.u, obs.v);
    track.cam_id = obs.camera_index;
    stat.tracks2d.push_back(track);
  }

  // Convert landmarks to tracks3d
  for (const auto& lm : state.landmarks) {
    Vector3T internal_lm{lm.coords[0], lm.coords[1], lm.coords[2]};
    stat.tracks3d[lm.id] = internal_lm;
  }

  // Convert image contexts to sof::Images
  sof::Images slam_images(impl->rig_.num_cameras, nullptr);
  for (CameraId cam_id : impl->primary_cameras_) {
    if (cam_id >= slam_images.size()) {
      continue;
    }
    auto it = state.context.find(cam_id);
    if (it != state.context.end()) {
      slam_images[cam_id] = std::static_pointer_cast<sof::ImageContext>(it->second);
    }
  }

  impl->Track(state.frame_id, state.timestamp_ns, stat, internal_delta, slam_images);
  impl->frame_id_ = state.frame_id;

  // copy odometry landmarks to observations view
  auto view_manager = impl->landmarks_views_[ToUnderlying(DataLayer::Landmarks)];
  auto landmarks_view = view_manager ? view_manager->acquire_earliest() : nullptr;
  if (landmarks_view) {
    const Isometry3T slam_pose = impl->async_slam_->GetSlamPose();
    for (const auto& [id, v] : stat.tracks3d) {
      if (landmarks_view->landmarks.size() >= landmarks_view->landmarks.capacity()) {
        break;
      }
      landmarks_view->landmarks.push_back({static_cast<uint64_t>(id), 1, ToArray<float, 3>(slam_pose * v)});
    }
    landmarks_view->timestamp_ns = state.timestamp_ns;
  }
}

void Slam::SetParams(const std::vector<ParamValue>& params) {
  SetOrThrow(slam::kAsyncSlamOptionsFields, &impl->Settings(), params, params::Stage::kRunning);
}

std::vector<ParamValue> Slam::GetParams() const {
  return ToParamValues(
      params::Get(ParamIndex(), slam::kAsyncSlamOptionsFields, &impl->Settings(), /*non_default_only=*/false));
}

Pose Slam::GetPose() const { return ConvertIsometryToPose(impl->async_slam_->GetSlamPose()); }

void Slam::GetAllSlamPoses(std::vector<PoseStamped>& poses, uint32_t max_poses_count) const {
  std::map<uint64_t, storage::Isometry3<float>> frames;
  if (!impl->async_slam_->GetPosesForAllFrames(frames)) {
    throw std::runtime_error("Failed to get SLAM poses");
  }

  // Resize output vector to match the number of frames, but respect max_poses_count if specified
  size_t num_poses =
      max_poses_count > 0 ? std::min(frames.size(), static_cast<size_t>(max_poses_count)) : frames.size();
  poses.resize(num_poses);

  // Convert each pose to the public API format
  size_t i = 0;
  for (const auto& [timestamp_ns, pose] : frames) {
    if (i >= num_poses) {
      break;
    }
    poses[i].timestamp_ns = static_cast<int64_t>(timestamp_ns);
    poses[i].pose = ConvertIsometryToPose(pose);
    i++;
  }
}

void Slam::SaveMap(std::string_view folder_name, std::function<void(bool success)> callback) const {
  impl->async_slam_->CopyToDatabase(std::string{folder_name}, callback);
}

void Slam::FlushMap(std::function<void(bool success)> callback) const { impl->async_slam_->FlushMap(callback); }

#define CALLBACK_AND_RETURN_IF(condition, callback, type, message) \
  if (condition) {                                                 \
    callback(Result<type>::Error(message));                        \
    return;                                                        \
  }

// timestamp_ns - localization timestamp
void Slam::LocalizeInMap(std::string_view folder_name, int64_t timestamp_ns, const Pose* guess_pose,
                         const ImageSet& images, const LocalizationSettings& settings, LocalizeStartCB start_cb,
                         LocalizeFinishCB finish_cb, bool attach) {
  slam::LocalizerOptions localizer_options;
  localizer_options.use_gpu = impl->Settings().use_gpu;

  localizer_options.horizontal_search_radius = settings.horizontal_search_radius;
  localizer_options.vertical_search_radius = settings.vertical_search_radius;
  localizer_options.horizontal_step = settings.horizontal_step;
  localizer_options.vertical_step = settings.vertical_step;
  localizer_options.angle_step_rads = settings.angular_step_rads;

  THROW_INVALID_ARG_IF(images.empty(), "No images provided");
  for (size_t i = 0; i < images.size(); ++i) {
    CheckImageMemory(images[i], impl->Settings().use_gpu, "image " + std::to_string(i));
  }

  THROW_INVALID_ARG_IF(guess_pose == nullptr && !impl->async_slam_->IsVprEnabled(),
                       "LocalizeInMap without a guess pose searches the map by appearance, which needs "
                       "slam.vpr_options.enabled and a map saved with it.");
  THROW_INVALID_ARG_IF(guess_pose == nullptr && settings.vpr_candidates == 0,
                       "LocalizeInMap without a guess pose needs settings.vpr_candidates > 0.");

  std::optional<Isometry3T> isometry_guess_pose;
  if (guess_pose != nullptr) {
    isometry_guess_pose = ConvertPoseToIsometry(*guess_pose);
  }

  // copy user images
  Sources image_sources(impl->rig_.num_cameras);
  Metas image_metas(impl->rig_.num_cameras);
  sof::Images images_ptrs(impl->rig_.num_cameras, nullptr);
  // Get image dimensions from the first camera (assuming all cameras have same resolution)
  const ImageShape shape{images[0].width, images[0].height};
  constexpr size_t cache_size = 4;
  const auto image_manager = std::make_unique<sof::ImageManager>();
  const auto& primary_cameras = impl->primary_cameras_;
  const bool use_gpu = impl->Settings().use_gpu;
  image_manager->init(shape, primary_cameras.size() * cache_size, use_gpu, 0);

#ifdef USE_CUDA
  // Without use_gpu, the GPU may be absent or have a driver too old for this build
  std::optional<cuda::Stream> s;
  if (use_gpu) {
    s.emplace(true);
  }
#endif
  for (const auto& image : images) {
    auto cam_id = image.camera_index;
    if (std::none_of(primary_cameras.begin(), primary_cameras.end(), [cam_id](auto&& id) { return id == cam_id; })) {
      continue;
    }

    ImageSource& source = image_sources[cam_id];
    ImageMeta& meta = image_metas[cam_id];

    meta.frame_id = impl->frame_id_;
    meta.camera_index = cam_id;
    meta.timestamp = images[0].timestamp_ns;  // image timestamp could be different from localization timestamp

    FillImageSourceAndShape(image, source, meta.shape);

    sof::ImageContextPtr ptr = image_manager->acquire();
    THROW_INVALID_ARG_IF(ptr == nullptr, "Failed to acquire image context from image_manager");
    ptr->set_image_meta(meta);
    if (use_gpu) {
#ifdef USE_CUDA
      ptr->build_gpu_image_pyramid(source, false, s->get_stream());
      ptr->build_gpu_gradient_pyramid(false, s->get_stream());
#endif
    } else {
      ptr->build_cpu_image_pyramid(source, false);
      ptr->build_cpu_gradient_pyramid(false);
    }
    images_ptrs[cam_id] = ptr;
  }
#ifdef USE_CUDA
  if (use_gpu) {
    CUDA_CHECK(cudaStreamSynchronize(s->get_stream()));  // Synchronize once after all pyramids are built
  }
#endif

  const bool has_images =
      std::any_of(images_ptrs.begin(), images_ptrs.end(), [](const auto& image) { return image != nullptr; });
  THROW_INVALID_ARG_IF(!has_images, "No valid images to localize");

  impl->async_slam_->LocalizeInMap(folder_name, timestamp_ns, isometry_guess_pose, images_ptrs, settings, attach,
                                   start_cb, finish_cb);
}

void Slam::RecognizePlaceByFrame(const ImageSet& images, RecognizePlaceFinishCB finish_cb) {
  if (!finish_cb) {
    return;
  }
  if (!impl->async_slam_->IsVprEnabled()) {
    finish_cb(Result<PlaceRecognition>::Error("Place recognition is off: slam.vpr_options.enabled is false."));
    return;
  }

  const Image* image = images.empty() ? nullptr : SelectVprImage(images, impl->primary_cameras_);
  if (image == nullptr) {
    finish_cb(Result<PlaceRecognition>::Error("No image from a primary camera was provided."));
    return;
  }
  slam::vpr::VprImage vpr_image = MakeVprImage(*image, impl->Settings().use_gpu);
  if (vpr_image.Empty()) {
    finish_cb(Result<PlaceRecognition>::Error("The provided image could not be read."));
    return;
  }

  impl->async_slam_->RecognizePlace(std::move(vpr_image), std::move(finish_cb));
}

void Slam::GetSlamMetrics(Metrics& metrics) const {
  slam::AsyncSlamLCTelemetry telemetry;

  if (!impl->async_slam_->GetLastTelemetry(telemetry)) {
    throw std::runtime_error("Failed to get SLAM metrics");
  }

  // Convert metrics
  metrics.timestamp_ns = telemetry.timestamp_ns;
  metrics.lc_status = telemetry.lc_status;
  metrics.pgo_status = telemetry.pgo_status;
  metrics.lc_selected_landmarks_count = telemetry.lc_selected_landmarks_count;
  metrics.lc_tracked_landmarks_count = telemetry.lc_tracked_landmarks_count;
  metrics.lc_pnp_landmarks_count = telemetry.lc_pnp_landmarks_count;
  metrics.lc_good_landmarks_count = telemetry.lc_good_landmarks_count;
}

void Slam::GetLoopClosurePoses(std::vector<PoseStamped>& poses) const {
  // Get loop closure poses directly from AsyncSlam
  const std::list<slam::LoopClosureStamped>& last_loop_closures_stamped =
      impl->async_slam_->GetLastLoopClosuresStamped();

  // Resize output vector to match the number of loop closures
  poses.resize(last_loop_closures_stamped.size());

  // Convert each loop closure pose to the public API format
  size_t i = 0;
  for (const auto& lc_stamped : last_loop_closures_stamped) {
    poses[i].timestamp_ns = lc_stamped.timestamp_ns;
    poses[i].pose = ConvertIsometryToPose(lc_stamped.pose);
    i++;
  }
}

void Slam::EnableReadingData(DataLayer layer, uint32_t max_items_count) {
  if (!impl->Settings().enable_reading_internals) {
    throw std::runtime_error("Reading data is not available: set slam.enable_reading_internals");
  }
  switch (layer) {
    case DataLayer::Map:
    case DataLayer::LoopClosure:
    case DataLayer::Landmarks:
      assert(impl->landmarks_views_[ToUnderlying(layer)]);
      impl->landmarks_views_[ToUnderlying(layer)]->init(2, max_items_count);
      break;
    case DataLayer::PoseGraph:
      assert(impl->pose_graph_view_);
      impl->pose_graph_view_->init(2, max_items_count);
      break;
    default:
      throw std::runtime_error("Invalid data layer: " + std::to_string(ToUnderlying(layer)));
  }
}

void Slam::DisableReadingData(DataLayer layer) {
  if (!impl->Settings().enable_reading_internals) {
    throw std::runtime_error("Reading data is not available: set slam.enable_reading_internals");
  }
  switch (layer) {
    case DataLayer::Map:
    case DataLayer::LoopClosure:
    case DataLayer::Landmarks:
      assert(impl->landmarks_views_[ToUnderlying(layer)]);
      impl->landmarks_views_[ToUnderlying(layer)]->reset();
      break;
    case DataLayer::PoseGraph:
      assert(impl->pose_graph_view_);
      impl->pose_graph_view_->reset();
      break;
    default:
      throw std::runtime_error("Invalid data layer: " + std::to_string(ToUnderlying(layer)));
  }
}

std::shared_ptr<const Slam::Landmarks> Slam::ReadLandmarks(DataLayer layer) {
  if (!impl->Settings().enable_reading_internals) {
    throw std::runtime_error("Reading data is not available: set slam.enable_reading_internals");
  }
  const auto layer_index = ToUnderlying(layer);
  if (layer_index >= Slam::Impl::kMaxDataLayer) {
    throw std::runtime_error("Invalid data layer: " + std::to_string(ToUnderlying(layer)));
  } else if (layer == DataLayer::PoseGraph) {
    throw std::runtime_error("For DataLayer::PoseGraph use ReadPoseGraph() instead");
  }
  assert(impl->landmarks_views_[layer_index]);
  auto latest = impl->landmarks_views_[layer_index]->acquire_latest();
  if (latest) {
    impl->landmarks_[layer_index]->timestamp_ns = latest->timestamp_ns;
    impl->landmarks_[layer_index]->landmarks.clear();
    impl->landmarks_[layer_index]->landmarks.reserve(latest->landmarks.size());
    for (const auto& lm : latest->landmarks) {
      impl->landmarks_[layer_index]->landmarks.push_back({lm.id, lm.weight, lm.coords});
    }
  }
  return impl->landmarks_[layer_index];
}

std::shared_ptr<const Slam::PoseGraph> Slam::ReadPoseGraph() {
  if (!impl->Settings().enable_reading_internals) {
    throw std::runtime_error("Reading data is not available: set slam.enable_reading_internals");
  }
  assert(impl->pose_graph_view_);
  auto latest = impl->pose_graph_view_->acquire_latest();
  if (latest) {
    impl->pose_graph_->timestamp_ns = latest->timestamp_ns;
    impl->pose_graph_->nodes.clear();
    impl->pose_graph_->edges.clear();
    impl->pose_graph_->nodes.reserve(latest->nodes.size());
    impl->pose_graph_->edges.reserve(latest->edges.size());
    for (const auto& node : latest->nodes) {
      impl->pose_graph_->nodes.push_back({node.id, ConvertIsometryToPose(node.node_pose)});
    }
    for (const auto& edge : latest->edges) {
      PoseCovariance covariance;
      mat<6>(covariance) = edge.covariance;
      impl->pose_graph_->edges.push_back(
          {edge.node_from, edge.node_to, ConvertIsometryToPose(edge.transform), covariance});
    }
  }
  return impl->pose_graph_;
}

}  // namespace cuvslam
