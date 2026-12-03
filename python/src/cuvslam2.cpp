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
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "nanobind/nanobind.h"
#include "nanobind/ndarray.h"
#include "nanobind/stl/array.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/shared_ptr.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/string_view.h"
#include "nanobind/stl/tuple.h"
#include "nanobind/stl/unordered_map.h"
#include "nanobind/stl/vector.h"

#include "cuvslam/cuvslam2.h"
#include "cuvslam/cuvslam2_internal.h"
#include "cuvslam/vpr_vocabulary_builder2.h"

#define THROW_INVALID_ARG_IF(condition, message) \
  do {                                           \
    if (condition) {                             \
      throw std::invalid_argument(message);      \
    }                                            \
  } while (0)

namespace nb = nanobind;
// using namespace nb::literals;
NB_MAKE_OPAQUE(std::shared_ptr<cuvslam::Odometry::State::Context>);

namespace cuvslam {

namespace {

template <typename T, typename ElementType, size_t N>
auto bind_array_accessors(nb::class_<T>& cls, const char* name, std::array<ElementType, N> T::*member,
                          const char* doc = "") {
  return cls.def_prop_rw(
      name,
      // Getter returns numpy array referencing the underlying data
      [member](T& self) { return nb::ndarray<ElementType, nb::numpy, nb::shape<N>>((self.*member).data()); },
      // Setter accepts an ndarray (e.g. np.ndarray) or a sequence and copies it to the underlying data
      [member](T& self, const nb::object& arr) {
        if (nb::isinstance<nb::ndarray<ElementType, nb::shape<N>, nb::device::cpu>>(arr)) {
          auto a = nb::cast<nb::ndarray<ElementType, nb::shape<N>, nb::device::cpu>>(arr);
          std::copy_n(a.data(), N, (self.*member).data());
        } else if (nb::isinstance<nb::sequence>(arr)) {
          nb::sequence a = nb::cast<nb::sequence>(arr);
          // any better way to check the size of nb::sequence?
          if (PySequence_Size(a.ptr()) != N) {
            throw nb::value_error(("Sequence must have exactly " + std::to_string(N) + " elements").c_str());
          }
          for (size_t i = 0; i < N; i++) {
            (self.*member)[i] = nb::cast<ElementType>(a[i]);
          }
        } else {
          throw nb::type_error(("Data must be an np::array or sequence of size " + std::to_string(N) +
                                ". Array must be 1D with element type " + std::string(typeid(ElementType).name()))
                                   .c_str());
        }
      },
      doc);
}

// PyCuVSLAM prioritises convenience over the C++ defaults: observation and landmark export are on
// unless the caller turns them off. Both the Odometry.Config constructor and Tracker's default
// odometry config use these, so the two cannot drift apart.
constexpr bool kPyDefaultEnableObservationsExport = true;
constexpr bool kPyDefaultEnableLandmarksExport = true;

Odometry::Config PyDefaultOdometryConfig() {
  Odometry::Config cfg;
  cfg.enable_observations_export = kPyDefaultEnableObservationsExport;
  cfg.enable_landmarks_export = kPyDefaultEnableLandmarksExport;
  return cfg;
}

constexpr const char* kRequestDroppedMsg = "The Slam was destroyed before it ran the request.";

// The outcome of an asynchronous Slam request, which the SLAM thread settles. It holds no Python object, so that
// thread never takes the GIL, and never releases the last reference to a Slam or Tracker.
template <typename T>
class SlamRequest {
public:
  void Start() {
    std::lock_guard lock(mutex_);
    started_ = true;
  }

  void Finish(T outcome) {
    {
      std::lock_guard lock(mutex_);
      started_ = true;
      outcome_ = std::move(outcome);
    }
    settled_.notify_all();
  }

  // No-op once finished
  void Drop() {
    {
      std::lock_guard lock(mutex_);
      if (outcome_.has_value()) {
        return;
      }
      dropped_ = true;
    }
    settled_.notify_all();
  }

  bool Started() const {
    std::lock_guard lock(mutex_);
    return started_;
  }

  bool Done() const {
    std::lock_guard lock(mutex_);
    return IsSettled();
  }

  bool WaitFor(std::chrono::nanoseconds timeout) const {
    std::unique_lock lock(mutex_);
    return settled_.wait_for(lock, timeout, [this] { return IsSettled(); });
  }

  // Empty until finished, and for a dropped request
  std::optional<T> Outcome() const {
    std::lock_guard lock(mutex_);
    return outcome_;
  }

  bool Dropped() const {
    std::lock_guard lock(mutex_);
    return dropped_;
  }

private:
  bool IsSettled() const { return outcome_.has_value() || dropped_; }

  mutable std::mutex mutex_;
  mutable std::condition_variable settled_;
  bool started_ = false;
  bool dropped_ = false;
  std::optional<T> outcome_;
};

// Held by the callback that finishes a request. SLAM destroys that callback unrun when the Slam is destroyed with the
// request still queued, and this then marks the request dropped, so that waiting for it does not block forever.
template <typename T>
class RequestSettler {
public:
  explicit RequestSettler(std::shared_ptr<SlamRequest<T>> request) : request_(std::move(request)) {}
  RequestSettler(const RequestSettler&) = delete;
  RequestSettler& operator=(const RequestSettler&) = delete;
  ~RequestSettler() { request_->Drop(); }

  void Finish(T outcome) const { request_->Finish(std::move(outcome)); }

private:
  std::shared_ptr<SlamRequest<T>> request_;
};

// Callbacks are copied, so they share the settler
template <typename T>
std::shared_ptr<const RequestSettler<T>> MakeSettler(std::shared_ptr<SlamRequest<T>> request) {
  return std::make_shared<const RequestSettler<T>>(std::move(request));
}

// Waits without the GIL until `request` settles, for at most `timeout_s` seconds, or without a limit if it is empty.
// Waits in slices between which it checks for signals, so that Ctrl+C interrupts it.
template <typename T>
bool WaitForRequest(const SlamRequest<T>& request, std::optional<double> timeout_s) {
  using Clock = std::chrono::steady_clock;
  constexpr std::chrono::duration<double> kSlice = std::chrono::milliseconds(100);
  THROW_INVALID_ARG_IF(timeout_s.has_value() && !(*timeout_s >= 0), "timeout must be None or non-negative");
  const auto start = Clock::now();
  for (;;) {
    std::chrono::duration<double> slice = kSlice;
    if (timeout_s.has_value()) {
      const std::chrono::duration<double> left = std::chrono::duration<double>(*timeout_s) - (Clock::now() - start);
      if (left <= std::chrono::duration<double>::zero()) {
        return request.Done();
      }
      slice = std::min(slice, left);
    }
    bool settled;
    {
      nb::gil_scoped_release release;
      settled = request.WaitFor(std::chrono::duration_cast<std::chrono::nanoseconds>(slice));
    }
    if (settled) {
      return true;
    }
    if (PyErr_CheckSignals() != 0) {
      throw nb::python_error();
    }
  }
}

// Raises TimeoutError if `request` does not settle within `timeout_s`, and RuntimeError if it was dropped
template <typename T>
T WaitForOutcome(const SlamRequest<T>& request, std::optional<double> timeout_s) {
  if (!WaitForRequest(request, timeout_s)) {
    PyErr_SetString(PyExc_TimeoutError, "The SLAM request did not finish within the timeout.");
    throw nb::python_error();
  }
  std::optional<T> outcome = request.Outcome();
  if (!outcome.has_value()) {
    throw std::runtime_error(kRequestDroppedMsg);
  }
  return *std::move(outcome);
}

// Binds what all SlamRequest classes share; the caller adds `result`.
template <typename T>
nb::class_<SlamRequest<T>> BindSlamRequest(nb::handle scope, const char* name, const char* doc) {
  return nb::class_<SlamRequest<T>>(scope, name, doc)
      .def("done", &SlamRequest<T>::Done,
           "True once SLAM has run the request, or dropped it because the Slam was destroyed first.")
      .def(
          "wait",
          [](const SlamRequest<T>& self, std::optional<double> timeout) { return WaitForRequest(self, timeout); },
          nb::arg("timeout") = nb::none(),
          "Wait until the request is done, without holding the GIL.\n\n"
          "Parameters:\n"
          "    timeout: Most seconds to wait, or None to wait until it is done\n"
          "Returns:\n"
          "    True if the request is done, False if the timeout expired first");
}

// Binds `result` and `error_message` of a request whose outcome is a Result<Data>
template <typename Data>
void BindResultOutcome(nb::class_<SlamRequest<Result<Data>>>& cls, const char* result_doc) {
  cls.def(
         "result",
         [](const SlamRequest<Result<Data>>& self, std::optional<double> timeout) -> std::optional<Data> {
           return WaitForOutcome(self, timeout).data;
         },
         nb::arg("timeout") = nb::none(), result_doc)
      .def_prop_ro(
          "error_message",
          [](const SlamRequest<Result<Data>>& self) -> std::string {
            if (self.Dropped()) {
              return kRequestDroppedMsg;
            }
            const std::optional<Result<Data>> outcome = self.Outcome();
            return outcome.has_value() ? outcome->error_message : std::string{};
          },
          "Why the request failed; empty while it runs, and once it succeeds");
}

enum class ArrayType {
  Image,
  Mask,
  Depth,
};

constexpr const char* GetArrayErrorMsg(ArrayType type) {
  switch (type) {
    case ArrayType::Image:
      return "Image must be 2D or 3D uint8 ndarray of shape (height, width) or (height, width, channels), "
             "with 1 or 3 channels.";
    case ArrayType::Mask:
      return "Mask must be 2D uint8 ndarray of shape (height, width).";
    case ArrayType::Depth:
      return "Depth must be 2D uint16 ndarray of shape (height, width).";
    default:
      assert(false);
      return "Unknown array type";
  }
}

cuvslam::Image ImageFromNDArray(const nb::ndarray<nb::ro>& tensor, int64_t timestamp, uint32_t camera_index,
                                ArrayType array_type) {
  assert(tensor.data() && tensor.size() != 0);
  auto error_msg = GetArrayErrorMsg(array_type);
  switch (array_type) {
    case ArrayType::Image:
      THROW_INVALID_ARG_IF(tensor.ndim() < 2 || 3 < tensor.ndim(), error_msg);
      THROW_INVALID_ARG_IF(tensor.dtype() != nb::dtype<uint8_t>(), error_msg);
      break;
    case ArrayType::Mask:
      THROW_INVALID_ARG_IF(tensor.ndim() != 2, error_msg);
      THROW_INVALID_ARG_IF(tensor.dtype() != nb::dtype<uint8_t>(), error_msg);
      break;
    case ArrayType::Depth:
      THROW_INVALID_ARG_IF(tensor.ndim() != 2, error_msg);
      THROW_INVALID_ARG_IF(tensor.dtype() != nb::dtype<uint16_t>(), error_msg);
      break;
  }

  cuvslam::Image img;
  img.timestamp_ns = timestamp;
  img.camera_index = camera_index;

  img.data_type = array_type == ArrayType::Depth ? cuvslam::Image::DataType::UINT16 : cuvslam::Image::DataType::UINT8;
  img.height = tensor.shape(0);
  img.width = tensor.shape(1);
  img.pitch = tensor.stride(0) * tensor.itemsize();
  if (tensor.ndim() == 2) {
    THROW_INVALID_ARG_IF(tensor.stride(1) != 1, "For 2D ndarrays, the width must be contiguous (stride(1) == 1)");
    img.encoding = cuvslam::Image::Encoding::MONO;
  } else if (tensor.ndim() == 3 && (tensor.shape(2) == 1 || tensor.shape(2) == 3)) {
    THROW_INVALID_ARG_IF(tensor.stride(2) != 1 || tensor.stride(1) != (int64_t)tensor.shape(2),
                         "For 3D ndarrays, the width must be contiguous and the number of channels must be 1 or 3 "
                         "(stride(1) == shape(2), stride(2) == 1)");
    img.encoding = tensor.shape(2) == 1 ? cuvslam::Image::Encoding::MONO : cuvslam::Image::Encoding::RGB;
  } else {
    THROW_INVALID_ARG_IF(true, error_msg);
  }
  if (tensor.device_type() == nb::device::cpu::value || tensor.device_type() == nb::device::cuda_host::value) {
    THROW_INVALID_ARG_IF(tensor.stride(0) * tensor.shape(0) != tensor.size(),
                         "For CPU and CUDA Host ndarrays, the data must be contiguous");
    img.is_gpu_mem = false;
  } else if (tensor.device_type() == nb::device::cuda::value ||
             tensor.device_type() == nb::device::cuda_managed::value) {
    img.is_gpu_mem = true;
  } else {
    THROW_INVALID_ARG_IF(true, "ndarray device type must be CPU, CUDA, CUDA Host or CUDA Managed");
  }
  img.pixels = tensor.data();

  return img;
}

// Converts a per-camera list of arrays into an ImageSet. Cameras are identified by their position in
// the list; empty entries are skipped, which is how callers signal "no data for this camera".
Odometry::ImageSet ImageSetFromNDArrays(const std::vector<nb::ndarray<nb::ro>>& images, int64_t timestamp,
                                        ArrayType array_type) {
  Odometry::ImageSet images_set;
  images_set.reserve(images.size());
  uint32_t cam_id = 0;
  for (auto& image : images) {
    if (image.data() && image.size() != 0) {
      images_set.push_back(ImageFromNDArray(image, timestamp, cam_id, array_type));
    }
    ++cam_id;
  }
  return images_set;
}

}  // namespace

NB_MODULE(_cuvslam, m) {
  // Free functions

  m.def(
      "get_version",
      []() -> std::tuple<std::string_view, int32_t, int32_t, int32_t> {
        int32_t major_val, minor_val, patch_val;
        auto ret = GetVersion(&major_val, &minor_val, &patch_val);
        return std::make_tuple(ret, major_val, minor_val, patch_val);
      },
      "Get the version of cuVSLAM library.\n\n"
      "Returns a tuple with the semantic version string and major, minor and patch values.");

  m.def(
      "set_verbosity", [](int verbosity) { SetVerbosity(verbosity); },
      "Set the verbosity level of the library.\n\n"
      "Available values: 0 (default) for no output, 1 for error messages, 2 for warnings, 3 for info messages.");

  m.def("is_cuda_build", &IsCudaBuild,
        "Whether the library is built with CUDA support. `use_gpu` defaults to this, and needs it.");

  m.def(
      "warm_up_gpu", []() { WarmUpGPU(); },
      "Warm up the GPU (CUDA runtime).\n\n"
      "It is not necessary to call it before the first call to cuvslam, "
      "but it can help to reduce the first call latency."
      "Throws an exception if CUDA, cusolver or cublas initialization fails.");

  // Data structures

  auto pose_cls =
      nb::class_<Pose>(m, "Pose",
                       "Transformation from one frame to another.\n\n"
                       "Consists of rotation (quaternion in x, y, z, w order) and translation (3-vector).\n"
                       "cuVSLAM uses OpenCV coordinate system convention: x is right, y is down, z is forward.")
          .def(nb::init<>())
          .def(nb::init<Array<4>, Array<3>>(), nb::arg("rotation"), nb::arg("translation"))
          .def("__str__",
               [](const Pose& pose) {
                 return nb::str("(rotation={}, translation={})").format(pose.rotation, pose.translation);
               })
          .def("__repr__", [](const Pose& pose) { return nb::str("cuvslam.Pose{}").format(pose); });
  bind_array_accessors(pose_cls, "rotation", &Pose::rotation, "Rotation (quaternion in x, y, z, w order)");
  bind_array_accessors(pose_cls, "translation", &Pose::translation, "Translation (3-vector)");

  auto distortion_cls =
      nb::class_<Distortion>(
          m, "Distortion",
          "Camera distortion model with parameters.\n\n"
          "Supports Pinhole (no distortion), Brown (radial and tangential), "
          "Fisheye (equidistant), and Polynomial distortion models.\n\n"
          "Common definitions used below:\n\n"
          "* principal point :math:`(c_x, c_y)`\n"
          "* focal length :math:`(f_x, f_y)`\n\n"
          "Supported values of distortion_model:\n\n"
          "**Pinhole (0 parameters):**\n"
          "No distortion\n\n"
          "**Fisheye (4 parameters):**\n"
          "Also known as equidistant distortion model for pinhole cameras.\n"
          "Coefficients k1, k2, k3, k4 are 100% compatible with ethz-asl/kalibr/pinhole-equi and OpenCV::fisheye.\n"
          "See: 'A Generic Camera Model and Calibration Method for Conventional, Wide-Angle, and Fish-Eye Lenses' "
          "by Juho Kannala and Sami S. Brandt for further information.\n"
          "Please note, this approach (pinhole+undistort) has a limitation and works only field-of-view below 180°\n"
          "For the TUMVI dataset FOV is ~190°.\n"
          "EuRoC and ORB_SLAM3 use a different approach (direct project/unproject without pinhole) and support >180°,"
          " so their coefficient is incompatible with this model.\n\n"
          "* 0-3: fisheye distortion coefficients :math:`(k_1, k_2, k_3, k_4)`\n\n"
          "Each 3D point :math:`(x, y, z)` is projected in the following way:\n"
          ":math:`(u, v) = (c_x, c_y) + diag(f_x, f_y) \\cdot (distortedR(r) \\cdot (x_n, y_n) / r)`\n\n"
          "where:\n\n"
          ":math:`distortedR(r) = \\arctan(r) \\cdot (1 + k_1 \\cdot \\arctan^2(r) + k_2 \\cdot \\arctan^4(r) + "
          "k_3 \\cdot \\arctan^6(r) + k_4 \\cdot \\arctan^8(r))`\n"
          ":math:`x_n = x/z`\n"
          ":math:`y_n = y/z`\n"
          ":math:`r = \\sqrt{x_n^2 + y_n^2}`\n\n"
          "**Brown (5 parameters):**\n\n"
          "* 0-2: radial distortion coefficients :math:`(k_1, k_2, k_3)`\n"
          "* 3-4: tangential distortion coefficients :math:`(p_1, p_2)`\n\n"
          "Each 3D point :math:`(x, y, z)` is projected in the following way:\n"
          ":math:`(u, v) = (c_x, c_y) + diag(f_x, f_y) \\cdot (radial \\cdot (x_n, y_n) + tangential)`\n\n"
          "where:\n\n"
          ":math:`radial = (1 + k_1 \\cdot r^2 + k_2 \\cdot r^4 + k_3 \\cdot r^6)`\n"
          ":math:`tangential.x = 2 \\cdot p_1 \\cdot x_n \\cdot y_n + p_2 \\cdot (r^2 + 2 \\cdot x_n^2)`\n"
          ":math:`tangential.y = p_1 \\cdot (r^2 + 2 \\cdot y_n^2) + 2 \\cdot p_2 \\cdot x_n \\cdot y_n`\n"
          ":math:`x_n = x/z`\n"
          ":math:`y_n = y/z`\n"
          ":math:`r = \\sqrt{x_n^2 + y_n^2}`\n\n"
          "**Polynomial (8 parameters):**\n"
          "Coefficients are compatible with first 8 coefficients of OpenCV distortion model.\n\n"
          "* 0-1: radial distortion coefficients :math:`(k_1, k_2)`\n"
          "* 2-3: tangential distortion coefficients :math:`(p_1, p_2)`\n"
          "* 4-7: radial distortion coefficients :math:`(k_3, k_4, k_5, k_6)`\n\n"
          "Each 3D point :math:`(x, y, z)` is projected in the following way:\n"
          ":math:`(u, v) = (c_x, c_y) + diag(f_x, f_y) \\cdot (radial \\cdot (x_n, y_n) + tangential)`\n\n"
          "where:\n\n"
          ":math:`radial = \\frac{1 + k_1 \\cdot r^2 + k_2 \\cdot r^4 + k_3 \\cdot r^6}{1 + k_4 \\cdot r^2 + k_5 "
          "\\cdot r^4 + k_6 \\cdot r^6}`\n"
          ":math:`tangential.x = 2 \\cdot p_1 \\cdot x_n \\cdot y_n + p_2 \\cdot (r^2 + 2 \\cdot x_n^2)`\n"
          ":math:`tangential.y = p_1 \\cdot (r^2 + 2 \\cdot y_n^2) + 2 \\cdot p_2 \\cdot x_n \\cdot y_n`\n"
          ":math:`x_n = x/z`\n"
          ":math:`y_n = y/z`\n"
          ":math:`r = \\sqrt{x_n^2 + y_n^2}`")
          .def(nb::init<>())
          .def(nb::init<Distortion::Model, const std::vector<float>&>(), nb::arg("model"),
               nb::arg("parameters") = std::vector<float>{})
          .def_rw("model", &Distortion::model, "Distortion model type, see :class:`Distortion.Model`")
          .def_rw("parameters", &Distortion::parameters, "Array of distortion parameters depending on model")
          .def("__str__",
               [](const Distortion& distortion) {
                 return nb::str("(model={}, parameters={})").format(distortion.model, distortion.parameters);
               })
          .def("__repr__",
               [](const Distortion& distortion) { return nb::str("cuvslam.Distortion{}").format(distortion); });

  nb::enum_<Distortion::Model>(distortion_cls, "Model", "Distortion model types for camera calibration")
      .value("Pinhole", Distortion::Model::Pinhole, "No distortion (0 parameters)")
      .value("Brown", Distortion::Model::Brown, "Brown distortion model with 3 radial and 2 tangential coefficients")
      .value("Fisheye", Distortion::Model::Fisheye, "Fisheye distortion model (equidistant) with 4 coefficients")
      .value("Polynomial", Distortion::Model::Polynomial,
             "Polynomial distortion model with 8 coefficients, order: (k1, k2, p1, p2, k3, k4, k5, k6)");

  auto cam_cls =
      nb::class_<Camera>(m, "Camera",
                         "Camera calibration parameters.\n\n"
                         "Describes intrinsic and extrinsic parameters of a camera and per-camera settings.\n"
                         "For camera coordinate system, top left pixel has (0, 0) coordinate (y is down, x is right).")
          .def(nb::init<>())
          // WARNING: the order of init arguments in this definition must coincide with the order in the structure
          .def(nb::init<IntArray<2>, Array<2>, Array<2>, const Pose&, const Distortion&, int32_t, int32_t, int32_t,
                        int32_t>(),
               nb::kw_only(), nb::arg("size"), nb::arg("principal"), nb::arg("focal"),
               nb::arg("rig_from_camera") = Pose{}, nb::arg("distortion") = Distortion{}, nb::arg("border_top") = 0,
               nb::arg("border_bottom") = 0, nb::arg("border_left") = 0, nb::arg("border_right") = 0)
          .def_rw("rig_from_camera", &Camera::rig_from_camera,
                  "Transformation from the camera coordinate frame to the rig coordinate frame")
          .def_rw("distortion", &Camera::distortion, "Distortion parameters, see :class:`Distortion`")
          .def_rw("border_top", &Camera::border_top, "Top border to ignore in pixels (0 to use full frame)")
          .def_rw("border_bottom", &Camera::border_bottom, "Bottom border to ignore in pixels (0 to use full frame)")
          .def_rw("border_left", &Camera::border_left, "Left border to ignore in pixels (0 to use full frame)")
          .def_rw("border_right", &Camera::border_right, "Right border to ignore in pixels (0 to use full frame)")
          .def("__str__",
               [](const Camera& cam) {
                 return nb::str("(size={}, principal={}, focal={}, rig_from_cam={}, distortion={})")
                     .format(cam.size, cam.principal, cam.focal, cam.rig_from_camera, cam.distortion);
               })
          .def("__repr__", [](const Camera& cam) { return nb::str("cuvslam.Camera{}").format(cam); });
  bind_array_accessors(cam_cls, "size", &Camera::size, "Size of the camera (width, height)");
  bind_array_accessors(cam_cls, "principal", &Camera::principal, "Principal point (cx, cy)");
  bind_array_accessors(cam_cls, "focal", &Camera::focal, "Focal length (fx, fy)");

  nb::class_<ImuCalibration>(m, "ImuCalibration", "IMU Calibration parameters")
      .def(nb::init<>())
      .def(nb::init<const Pose&, float, float, float, float, float>(), nb::kw_only(), nb::arg("rig_from_imu") = Pose{},
           nb::arg("gyroscope_noise_density"), nb::arg("gyroscope_random_walk"), nb::arg("accelerometer_noise_density"),
           nb::arg("accelerometer_random_walk"), nb::arg("frequency"))
      .def_rw("rig_from_imu", &ImuCalibration::rig_from_imu,
              "Transformation from IMU coordinate frame to the rig coordinate frame")
      .def_rw("gyroscope_noise_density", &ImuCalibration::gyroscope_noise_density,
              "Gyroscope noise density in :math:`rad/(s*sqrt(hz))`")
      .def_rw("accelerometer_noise_density", &ImuCalibration::accelerometer_noise_density,
              "Accelerometer noise density in :math:`m/(s^2*sqrt(hz))`")
      .def_rw("gyroscope_random_walk", &ImuCalibration::gyroscope_random_walk,
              "Gyroscope random walk in :math:`rad/(s^2*sqrt(hz))`")
      .def_rw("accelerometer_random_walk", &ImuCalibration::accelerometer_random_walk,
              "Accelerometer random walk in :math:`m/(s^3*sqrt(hz))`")
      .def_rw("frequency", &ImuCalibration::frequency, "IMU frequency in :math:`hz`")
      .def("__repr__", [](const ImuCalibration& imu) {
        return nb::str("cuvslam.ImuCalibration(rig_from_imu={})").format(imu.rig_from_imu);
      });

  nb::class_<Rig>(m, "Rig", "Rig consisting of cameras and 0 or 1 IMU sensors")
      .def(nb::init<const std::vector<Camera>&, const std::vector<ImuCalibration>&>(),
           nb::arg("cameras") = std::vector<Camera>{}, nb::arg("imus") = std::vector<ImuCalibration>{})
      .def_rw("cameras", &Rig::cameras, "List of cameras in the rig, see :class:`Camera`")
      .def_rw("imus", &Rig::imus, "List of IMU sensors in the rig (0 or 1 only), see :class:`ImuCalibration`")
      .def("__repr__",
           [](const Rig& rig) { return nb::str("cuvslam.Rig(cameras={}, imus={})").format(rig.cameras, rig.imus); });

  nb::class_<PoseStamped>(m, "PoseStamped", "Pose with timestamp")
      .def(nb::init<>())
      .def_rw("timestamp_ns", &PoseStamped::timestamp_ns, "Pose timestamp in nanoseconds")
      .def_rw("pose", &PoseStamped::pose, "Pose (transformation between two coordinate frames)")
      .def("__repr__", [](const PoseStamped& ps) {
        return nb::str("cuvslam.PoseStamped(timestamp={}, pose={})").format(ps.timestamp_ns, ps.pose);
      });

  nb::class_<PoseWithCovariance>(m, "PoseWithCovariance", "Pose with covariance matrix")
      .def(nb::init<>())
      .def_ro("pose", &PoseWithCovariance::pose, "Pose (transformation between two coordinate frames)")
      .def_ro("covariance_xyz_rpy", &PoseWithCovariance::covariance_xyz_rpy,
              "6x6 covariance matrix for the pose (row-major)\n"
              "The orientation parameters use a fixed-axis representation.\n"
              "The parameters: (x, y, z, rotation about X axis, rotation about Y axis, rotation about Z axis)")
      .def("__repr__", [](const PoseWithCovariance& pwc) {
        return nb::str("cuvslam.PoseWithCovariance(pose={}, covariance_xyz_rpy={})")
            .format(pwc.pose, pwc.covariance_xyz_rpy);
      });

  nb::class_<PoseEstimate>(
      m, "PoseEstimate",
      "Rig pose estimate from the tracker. The pose is world_from_rig where:\n\n"
      "The rig coordinate frame is user-defined and depends on the extrinsic parameters of the cameras.\n"
      "Mono mode is the exception: it tracks camera 0 as the rig, so camera 0 must sit at the rig origin.\n"
      "The world coordinate frame is an arbitrary 3D coordinate frame, corresponding to the rig frame at the start of "
      "tracking.")
      .def(nb::init<>())
      .def_ro("timestamp_ns", &PoseEstimate::timestamp_ns, "Timestamp of the pose estimate in nanoseconds")
      .def_ro("world_from_rig", &PoseEstimate::world_from_rig, "Rig pose in the world coordinate frame")
      .def("__repr__", [](const PoseEstimate& pose) {
        return nb::str("cuvslam.PoseEstimate(timestamp={}, world_from_rig={})")
            .format(pose.timestamp_ns, pose.world_from_rig);
      });

  nb::class_<Observation>(m, "Observation", "2D observation of a landmark in an image")
      .def(nb::init<>())
      .def_rw("id", &Observation::id, "Unique ID of the observed landmark")
      .def_rw("u", &Observation::u, "Horizontal pixel coordinate of the observation")
      .def_rw("v", &Observation::v, "Vertical pixel coordinate of the observation")
      .def_rw("camera_index", &Observation::camera_index, "Index of the camera that made this observation")
      .def("__repr__", [](const Observation& obs) {
        return nb::str("cuvslam.Observation(id={}, u={}, v={}, camera_index={})")
            .format(obs.id, obs.u, obs.v, obs.camera_index);
      });

  nb::class_<Landmark>(m, "Landmark", "3D landmark point")
      .def(nb::init<>())
      .def_rw("id", &Landmark::id, "Unique ID of the landmark")
      .def_rw("coords", &Landmark::coords,
              "3D coordinates of the landmark in the rig coordinate frame of the VO frame it comes from")
      .def("__repr__",
           [](const Landmark& l) { return nb::str("cuvslam.Landmark(id={}, coords={})").format(l.id, l.coords); });

  nb::class_<ImuMeasurement>(m, "ImuMeasurement")
      .def(nb::init<>())
      .def(nb::init<int64_t, Array<3>, Array<3>>(), nb::kw_only(), nb::arg("timestamp_ns"),
           nb::arg("linear_accelerations"), nb::arg("angular_velocities"))
      .def_rw("timestamp_ns", &ImuMeasurement::timestamp_ns, "Timestamp of the IMU measurement in nanoseconds")
      .def_rw("linear_accelerations", &ImuMeasurement::linear_accelerations, "Linear accelerations in :math:`m/s^2`")
      .def_rw("angular_velocities", &ImuMeasurement::angular_velocities, "Angular velocities in :math:`rad/s`")
      .def("__repr__", [](const ImuMeasurement& imu) {
        return nb::str("cuvslam.ImuMeasurement(timestamp_ns={}, linear_accelerations={}, angular_velocities={})")
            .format(imu.timestamp_ns, imu.linear_accelerations, imu.angular_velocities);
      });

  // Data structures from Odometry class

  // Odometry class must be defined before its nested enums/classes are bound to it.
  auto odom_cls = nb::class_<Odometry>(
      m, "Odometry",
      "Estimates the rig pose from synchronized camera images and optional depth/IMU data.\n\n"
      "Use directly for odometry-only workflows, or access Tracker's instance through its `odometry` property.");

  nb::enum_<Odometry::MulticameraMode>(odom_cls, "MulticameraMode", "Multicamera tracking modes")
      .value("Performance", Odometry::MulticameraMode::Performance, "Optimized for speed")
      .value("Precision", Odometry::MulticameraMode::Precision, "Optimized for accuracy")
      .value("Moderate", Odometry::MulticameraMode::Moderate, "Balance between speed and accuracy");

  nb::enum_<Odometry::OdometryMode>(odom_cls, "OdometryMode", "Sensor configurations supported by odometry")
      .value("Multicamera", Odometry::OdometryMode::Multicamera,
             "Uses multiple synchronized cameras, all cameras need to have frustum overlap with at least one another. "
             "Simplest case: stereo camera pair.")
      .value("Inertial", Odometry::OdometryMode::Inertial,
             "Uses stereo camera and IMU measurements. A single stereo-camera with a single IMU is supported.")
      .value("RGBD", Odometry::OdometryMode::RGBD,
             "Uses RGB-D camera for tracking. A single RGB-D camera is supported. RGB & Depth images must be aligned.")
      .value("Mono", Odometry::OdometryMode::Mono,
             "Uses a single camera, tracking is accurate up to scale. Camera 0 is tracked as the rig, so its "
             "rig_from_camera must be identity.")
      .value("Multisensor", Odometry::OdometryMode::Multisensor,
             "Unified multi-sensor mode. Tracks any number of cameras, grayscale or RGB, each with or without an "
             "aligned depth image, plus an optional single IMU. Metric scale must come from at least one depth camera "
             "or from at least one camera pair whose fields of view overlap according to the rig calibration. IMU "
             "fusion turns on automatically when the rig contains an IMU.\n\n"
             "Requirements (constructor raises ValueError otherwise):\n"
             " - Build must have cuNLS enabled (-DUSE_CUNLS=ON).\n"
             " - The rig must contain at least one depth camera listed in MultisensorSettings.depth_camera_ids, or at "
             "least one camera pair with overlapping fields of view, computed from the camera intrinsics and "
             "extrinsics. A single depth camera is valid, with or without an IMU. A single camera without depth, or "
             "cameras without depth that do not overlap, are rejected.\n"
             " - Cameras listed in MultisensorSettings.depth_camera_ids must use the pinhole model; other models emit "
             "a warning and their depth is misaligned. Cameras without depth support every distortion model.\n"
             " - Depth images passed to track() must be 2D uint16 ndarrays (cuVSLAM's C++ contract also accepts "
             "FLOAT32, but the current PyCuVSLAM binding only exposes uint16); each depth image's camera_index must "
             "appear in MultisensorSettings.depth_camera_ids.");

  // Multisensor Settings class — describes available sensors at construction time for OdometryMode::Multisensor.
  nb::class_<Odometry::MultisensorSettings>(
      odom_cls, "MultisensorSettings",
      "Settings for the unified Multisensor odometry mode.\n\n"
      "Multisensor tracks cameras (grayscale or RGB) with or without depth, plus an optional single IMU. The rig needs "
      "at least one depth camera or one camera pair with overlapping fields of view; see OdometryMode.Multisensor. "
      "The fields here describe depth handling; IMU presence is auto-detected from `Rig.imus`.")
      .def(nb::init<std::vector<int32_t>, float, bool>(), nb::kw_only(),
           nb::arg("depth_camera_ids") = Odometry::MultisensorSettings{}.depth_camera_ids,
           nb::arg("depth_scale_factor") = Odometry::MultisensorSettings{}.depth_scale_factor,
           nb::arg("enable_depth_stereo_tracking") = Odometry::MultisensorSettings{}.enable_depth_stereo_tracking)
      .def_rw("depth_camera_ids", &Odometry::MultisensorSettings::depth_camera_ids,
              "Camera indices that supply depth images. Empty list = no depth; the rig then needs a camera pair with "
              "overlapping fields of view.")
      .def_rw("depth_scale_factor", &Odometry::MultisensorSettings::depth_scale_factor,
              "Scale factor for depth measurements (applied uniformly to every depth camera).")
      .def_rw("enable_depth_stereo_tracking", &Odometry::MultisensorSettings::enable_depth_stereo_tracking,
              "Allow stereo 2D tracking between depth-aligned cameras and other cameras. "
              "Default: True (multisensor mode benefits from cross-camera 2D tracks).")
      .def("__repr__", [](const Odometry::MultisensorSettings& s) {
        return nb::str(
                   "cuvslam.Odometry.MultisensorSettings(depth_camera_ids={}, depth_scale_factor={}, "
                   "enable_depth_stereo_tracking={})")
            .format(s.depth_camera_ids, s.depth_scale_factor, s.enable_depth_stereo_tracking);
      });

  // RGBD Settings class
  nb::class_<Odometry::RGBDSettings>(odom_cls, "RGBDSettings", "Settings for RGB-D odometry mode")
      .def(nb::init<float, int, bool>(), nb::kw_only(),
           nb::arg("depth_scale_factor") = Odometry::RGBDSettings{}.depth_scale_factor,
           nb::arg("depth_camera_id") = Odometry::RGBDSettings{}.depth_camera_id,
           nb::arg("enable_depth_stereo_tracking") = Odometry::RGBDSettings{}.enable_depth_stereo_tracking)
      .def_rw("depth_scale_factor", &Odometry::RGBDSettings::depth_scale_factor, "Scale factor for depth measurements")
      .def_rw("depth_camera_id", &Odometry::RGBDSettings::depth_camera_id,
              "ID of the camera that the depth image is aligned with")
      .def_rw("enable_depth_stereo_tracking", &Odometry::RGBDSettings::enable_depth_stereo_tracking,
              "Whether to enable stereo tracking between depth-aligned camera and other cameras")
      .def("__repr__", [](const Odometry::RGBDSettings& settings) {
        return nb::str(
                   "cuvslam.Odometry.RGBDSettings(depth_scale_factor={}, depth_camera_id={}, "
                   "enable_depth_stereo_tracking={})")
            .format(settings.depth_scale_factor, settings.depth_camera_id, settings.enable_depth_stereo_tracking);
      });

  nb::class_<Odometry::BoundingBox>(odom_cls, "BoundingBox",
                                    "Axis-aligned box in the odometry world frame (the rig frame at the first tracked "
                                    "frame), in meters. Both corners are inclusive.")
      .def(nb::init<Vector3f, Vector3f>(), nb::arg("min"), nb::arg("max"))
      .def_rw("min", &Odometry::BoundingBox::min, "Minimum corner (x, y, z)")
      .def_rw("max", &Odometry::BoundingBox::max, "Maximum corner (x, y, z)")
      .def("__repr__", [](const Odometry::BoundingBox& box) {
        return nb::str("cuvslam.Odometry.BoundingBox(min={}, max={})").format(box.min, box.max);
      });

  nb::class_<Odometry::Config>(odom_cls, "Config", "Odometry configuration parameters")
      // WARNING: the order of init arguments in this definition must coincide with the order in the structure
      .def(nb::init<Odometry::MulticameraMode, Odometry::OdometryMode, bool, bool, bool, bool, bool, bool, bool, bool,
                    float, std::string, bool, const Odometry::RGBDSettings&, const Odometry::MultisensorSettings&,
                    float, float, std::vector<Odometry::BoundingBox>, int32_t>(),
           nb::kw_only(), nb::arg("multicam_mode") = Odometry::Config{}.multicam_mode,
           nb::arg("odometry_mode") = Odometry::Config{}.odometry_mode, nb::arg("use_gpu") = Odometry::Config{}.use_gpu,
           nb::arg("async_sba") = Odometry::Config{}.async_sba,
           nb::arg("use_motion_model") = Odometry::Config{}.use_motion_model,
           nb::arg("use_denoising") = Odometry::Config{}.use_denoising,
           nb::arg("rectified_stereo_camera") = Odometry::Config{}.rectified_stereo_camera,
           nb::arg("enable_observations_export") = kPyDefaultEnableObservationsExport,
           nb::arg("enable_landmarks_export") = kPyDefaultEnableLandmarksExport,
           nb::arg("enable_final_landmarks_export") = Odometry::Config{}.enable_final_landmarks_export,
           nb::arg("max_frame_delta_s") = Odometry::Config{}.max_frame_delta_s,
           nb::arg("debug_dump_directory") = Odometry::Config{}.debug_dump_directory,
           nb::arg("debug_imu_mode") = Odometry::Config{}.debug_imu_mode,
           nb::arg("rgbd_settings") = Odometry::Config{}.rgbd_settings,
           nb::arg("multisensor_settings") = Odometry::Config{}.multisensor_settings,
           nb::arg("min_depth") = Odometry::Config{}.min_depth, nb::arg("max_depth") = Odometry::Config{}.max_depth,
           nb::arg("landmark_bounds") = Odometry::Config{}.landmark_bounds,
           nb::arg("min_pnp_landmarks") = Odometry::Config{}.min_pnp_landmarks)
      .def_rw("multicam_mode", &Odometry::Config::multicam_mode, "See :class:`Odometry.MulticameraMode`")
      .def_rw("odometry_mode", &Odometry::Config::odometry_mode, "See :class:`Odometry.OdometryMode`")
      .def_rw("use_gpu", &Odometry::Config::use_gpu, "Enable to use GPU acceleration")
      .def_rw("async_sba", &Odometry::Config::async_sba, "Enable to run bundle adjustment asynchronously")
      .def_rw("use_motion_model", &Odometry::Config::use_motion_model, "Enable to use motion model for pose prediction")
      .def_rw("use_denoising", &Odometry::Config::use_denoising, "Enable to apply denoising to input images")
      .def_rw("rectified_stereo_camera", &Odometry::Config::rectified_stereo_camera,
              "Enable if stereo cameras are rectified and horizontally aligned")
      .def_rw("enable_observations_export", &Odometry::Config::enable_observations_export,
              "Enable to export landmark observations in images during tracking")
      .def_rw("enable_landmarks_export", &Odometry::Config::enable_landmarks_export,
              "Enable to export landmarks during tracking")
      .def_rw("enable_final_landmarks_export", &Odometry::Config::enable_final_landmarks_export,
              "Enable to export final landmarks. Also sets enable_landmarks_export and enable_observations_export.")
      .def_rw("max_frame_delta_s", &Odometry::Config::max_frame_delta_s,
              "Maximum time difference between frames in seconds")
      .def_rw("debug_dump_directory", &Odometry::Config::debug_dump_directory,
              "Directory for debug data dumps. If empty, no debug data will be dumped")
      .def_rw("debug_imu_mode", &Odometry::Config::debug_imu_mode, "Enable IMU debug mode")
      .def_rw("rgbd_settings", &Odometry::Config::rgbd_settings,
              "Settings for RGB-D odometry mode. See :class:`Odometry.RGBDSettings`")
      .def_rw("multisensor_settings", &Odometry::Config::multisensor_settings,
              "Settings for Multisensor odometry mode. See :class:`Odometry.MultisensorSettings`")
      .def_rw("min_depth", &Odometry::Config::min_depth,
              "Minimum scene depth (meters) sampled along the epipolar curve for L2R tracking. "
              "Used in every odometry mode that tracks between overlapping camera pairs (Multicamera, Inertial, "
              "RGBD, Multisensor); ignored in Mono. Any negative value (e.g. -1) auto-detects from baseline.")
      .def_rw("max_depth", &Odometry::Config::max_depth,
              "Maximum scene depth (meters) sampled along the epipolar curve for L2R tracking. "
              "Used in the same modes as min_depth. Any negative value (e.g. -1) auto-detects from baseline.")
      .def_rw("landmark_bounds", &Odometry::Config::landmark_bounds,
              "List of :class:`Odometry.BoundingBox` in the odometry world frame. A new landmark is dropped right "
              "after stereo triangulation when it is outside every box (the track is retried on the next keyframe). "
              "Empty (default) keeps all landmarks. Used in Multicamera, Inertial and RGBD modes. Assign a whole "
              "list: the attribute returns a copy, so appending to it does not change the config.")
      .def_rw("min_pnp_landmarks", &Odometry::Config::min_pnp_landmarks,
              "Minimum number of distinct 3D landmarks the visual PnP must match in a frame; with fewer, tracking is "
              "reported lost for that frame (track() returns no pose). 0 (default) disables. Multicamera mode only.");

  // Odometry::State binding
  nb::class_<Odometry::State>(odom_cls, "State",
                              "Odometry state snapshot. Contains pose, observations, landmarks, etc.\n"
                              "Consumed by :meth:`Slam.track`.")
      .def(nb::init<>())
      .def_rw("frame_id", &Odometry::State::frame_id, "Frame id of the state")
      .def_rw("timestamp_ns", &Odometry::State::timestamp_ns, "Timestamp in nanoseconds")
      .def_rw("delta", &Odometry::State::delta, "Delta pose (Pose)")
      .def_rw("keyframe", &Odometry::State::keyframe, "Whether this frame is a keyframe")
      .def_rw("warming_up", &Odometry::State::warming_up, "Whether tracker is in warming up phase")
      .def_rw("gravity", &Odometry::State::gravity, "Optional gravity vector (if available)")
      .def_rw("observations", &Odometry::State::observations, "List of 2D landmark observations (Observation)")
      .def_rw("landmarks", &Odometry::State::landmarks, "List of 3D landmarks (Landmark)")
      .def_rw("context", &Odometry::State::context, "Context of the state")
      .def("__repr__", [](const Odometry::State& s) {
        return nb::str(
                   "Odometry.State(frame_id={}, timestamp_ns={}, delta={}, keyframe={}, warming_up={}, gravity={}, "
                   "observations=[...], landmarks=[...])")
            .format(s.frame_id, s.timestamp_ns, s.delta, s.keyframe ? "True" : "False", s.warming_up ? "True" : "False",
                    s.gravity.has_value() ? s.gravity.value() : Odometry::Gravity{});
      });

  // Internals binding - per-frame parameter overrides (stateless)
  nb::class_<cuvslam::internal::Internals>(
      odom_cls, "Internals",
      "Per-frame tracking options (stateless).\n\n"
      "These options apply only to the current track() call and do not affect subsequent frames.\n"
      "Instantiate with Internals() and override only the fields you need.")
      .def(nb::init<>())
      // Feature Selection Settings
      .def_rw("num_desired_tracks", &cuvslam::internal::Internals::num_desired_tracks,
              "Number of desired feature tracks for this frame")
      .def_rw("border_top", &cuvslam::internal::Internals::border_top, "Top border to ignore in pixels")
      .def_rw("border_bottom", &cuvslam::internal::Internals::border_bottom, "Bottom border to ignore in pixels")
      .def_rw("border_left", &cuvslam::internal::Internals::border_left, "Left border to ignore in pixels")
      .def_rw("border_right", &cuvslam::internal::Internals::border_right, "Right border to ignore in pixels")
      .def_rw("box3_prefilter", &cuvslam::internal::Internals::box3_prefilter, "Enable box filter preprocessing")
      .def_rw("ransac_filter", &cuvslam::internal::Internals::ransac_filter, "Enable RANSAC filtering")
      // Keyframe Settings
      .def_rw("kf_survivor_from_last", &cuvslam::internal::Internals::kf_survivor_from_last,
              "Keyframe selection threshold: survivor tracks percentage (0-100)")
      .def_rw("kf_max_timedelta_between_kfs_s", &cuvslam::internal::Internals::kf_max_timedelta_between_kfs_s,
              "Maximum time delta between consecutive keyframes (seconds)")
      .def_rw("kf_override_frame_selection", &cuvslam::internal::Internals::kf_override_frame_selection,
              "Optional per-frame keyframe decision. None uses automatic keyframe selection, True forces keyframe, "
              "False forces non-keyframe.")
      // PNP Settings
      .def_rw("vo_pnp_lambda", &cuvslam::internal::Internals::vo_pnp_lambda,
              "Visual PNP Levenberg-Marquardt damping factor")
      .def_rw("vo_pnp_huber", &cuvslam::internal::Internals::vo_pnp_huber, "Visual PNP Huber robustifier scale")
      .def_rw("vo_pnp_max_iteration", &cuvslam::internal::Internals::vo_pnp_max_iteration,
              "Maximum visual PNP solver iterations")
      .def_rw("vo_pnp_recalculate_cov", &cuvslam::internal::Internals::vo_pnp_recalculate_cov,
              "Whether visual PNP recomputes covariance after a successful solve")
      .def_rw("vo_pnp_filter_new_observations", &cuvslam::internal::Internals::vo_pnp_filter_new_observations,
              "Whether visual PNP filters observations per camera")
      .def_rw("vo_pnp_max_obs_per_camera", &cuvslam::internal::Internals::vo_pnp_max_obs_per_camera,
              "Maximum visual PNP observations per camera")
      .def_rw("vo_pnp_point_z_thresh", &cuvslam::internal::Internals::vo_pnp_point_z_thresh,
              "Minimum visual PNP landmark z-depth")
      .def_rw("vo_pnp_min_observations", &cuvslam::internal::Internals::vo_pnp_min_observations,
              "Minimum observations required for visual PNP")
      .def_rw("vo_pnp_cost_thresh", &cuvslam::internal::Internals::vo_pnp_cost_thresh,
              "Visual PNP convergence threshold")
      .def_rw("inertial_stereo_pnp_lambda", &cuvslam::internal::Internals::inertial_stereo_pnp_lambda,
              "Inertial-mode stereo fallback PNP Levenberg-Marquardt damping factor")
      .def_rw("inertial_stereo_pnp_huber", &cuvslam::internal::Internals::inertial_stereo_pnp_huber,
              "Inertial-mode stereo fallback PNP Huber robustifier scale")
      .def_rw("inertial_stereo_pnp_max_iteration", &cuvslam::internal::Internals::inertial_stereo_pnp_max_iteration,
              "Maximum inertial-mode stereo fallback PNP solver iterations")
      .def_rw("inertial_stereo_pnp_recalculate_cov", &cuvslam::internal::Internals::inertial_stereo_pnp_recalculate_cov,
              "Whether inertial-mode stereo fallback PNP recomputes covariance after a successful solve")
      .def_rw("inertial_stereo_pnp_filter_new_observations",
              &cuvslam::internal::Internals::inertial_stereo_pnp_filter_new_observations,
              "Whether inertial-mode stereo fallback PNP filters observations per camera")
      .def_rw("inertial_stereo_pnp_max_obs_per_camera",
              &cuvslam::internal::Internals::inertial_stereo_pnp_max_obs_per_camera,
              "Maximum inertial-mode stereo fallback PNP observations per camera")
      .def_rw("inertial_stereo_pnp_point_z_thresh", &cuvslam::internal::Internals::inertial_stereo_pnp_point_z_thresh,
              "Minimum inertial-mode stereo fallback PNP landmark z-depth")
      .def_rw("inertial_stereo_pnp_min_observations",
              &cuvslam::internal::Internals::inertial_stereo_pnp_min_observations,
              "Minimum observations required for inertial-mode stereo fallback PNP")
      .def_rw("inertial_stereo_pnp_cost_thresh", &cuvslam::internal::Internals::inertial_stereo_pnp_cost_thresh,
              "Inertial-mode stereo fallback PNP convergence threshold")
      // Inertial PNP Settings
      .def_rw("imu_pnp_robustifier_scale", &cuvslam::internal::Internals::imu_pnp_robustifier_scale,
              "Inertial PNP robustifier scale")
      .def_rw("imu_pnp_max_iteration", &cuvslam::internal::Internals::imu_pnp_max_iteration,
              "Maximum inertial PNP solver iterations")
      .def_rw("imu_pnp_min_observations", &cuvslam::internal::Internals::imu_pnp_min_observations,
              "Minimum observations required for inertial PNP")
      // ICP Settings
      .def_rw("icp_lambda", &cuvslam::internal::Internals::icp_lambda, "ICP Levenberg-Marquardt damping factor")
      .def_rw("icp_huber_vis", &cuvslam::internal::Internals::icp_huber_vis,
              "ICP visual reprojection Huber robustifier scale")
      .def_rw("icp_huber_depth", &cuvslam::internal::Internals::icp_huber_depth, "ICP depth Huber robustifier scale")
      .def_rw("icp_max_iteration", &cuvslam::internal::Internals::icp_max_iteration,
              "Maximum ICP solver iterations without depth pyramid")
      .def_rw("icp_cost_thresh", &cuvslam::internal::Internals::icp_cost_thresh, "ICP convergence threshold")
      .def_rw("icp_min_scale_level", &cuvslam::internal::Internals::icp_min_scale_level,
              "Finest ICP pyramid level to process")
      .def_rw("icp_max_scale_level", &cuvslam::internal::Internals::icp_max_scale_level,
              "Coarsest ICP pyramid level to start from")
      .def_rw("icp_num_iters_per_scale", &cuvslam::internal::Internals::icp_num_iters_per_scale,
              "ICP iterations per pyramid level")
      .def_rw("icp_blending_alpha", &cuvslam::internal::Internals::icp_blending_alpha,
              "Blending weight between visual and depth ICP residuals")
      .def("__repr__", [](const cuvslam::internal::Internals& o) {
        return nb::str("Internals(num_desired_tracks={}, kf_survivor_from_last={}, ...)")
            .format(o.num_desired_tracks, o.kf_survivor_from_last);
      });

  // Odometry class methods
  odom_cls.def(nb::init<const Rig&, const Odometry::Config&>(), nb::arg("rig"), nb::arg("cfg") = Odometry::Config{})
      .def(
          "track",
          [](Odometry& self, int64_t timestamp, const std::vector<nb::ndarray<nb::ro>>& images,
             const std::optional<std::vector<nb::ndarray<nb::ro>>>& masks = std::nullopt,
             const std::optional<std::vector<nb::ndarray<nb::ro>>>& depths = std::nullopt,
             const std::optional<cuvslam::internal::Internals>& internals = std::nullopt) -> PoseEstimate {
            if (masks.has_value()) {
              THROW_INVALID_ARG_IF(masks->size() != images.size() && !masks->empty(),
                                   "If the masks vector is not empty, its size must match the images vector size. "
                                   "Got masks size: " +
                                       std::to_string(masks->size()) +
                                       ", images size: " + std::to_string(images.size()));
            }

            auto image_set = ImageSetFromNDArrays(images, timestamp, ArrayType::Image);
            auto mask_set = masks.has_value() ? ImageSetFromNDArrays(masks.value(), timestamp, ArrayType::Mask)
                                              : Odometry::ImageSet();
            auto depth_set = depths.has_value() ? ImageSetFromNDArrays(depths.value(), timestamp, ArrayType::Depth)
                                                : Odometry::ImageSet();
            return self.Track(image_set, mask_set, depth_set, internals.has_value() ? &*internals : nullptr);
          },
          nb::arg("timestamp"), nb::arg("images"), nb::arg("masks") = nb::none(), nb::arg("depths") = nb::none(),
          nb::arg("internals") = nb::none(),
          "Track a rig pose using current image frame.\n\n"
          "Synchronously tracks current image frame and returns a PoseEstimate.\n\n"
          "By default, this function uses visual odometry to compute a pose.\n"
          "In Inertial mode (or Multisensor mode with an IMU configured in the rig), if visual odometry "
          "tracker fails to compute a pose, the function returns the position calculated from a user-provided "
          "IMU data.\n"
          "If after several calls of :meth:`track` visual odometry is not able to recover, "
          "then invalid pose will be returned.\n"
          "The track will output poses in the same coordinate system until a loss of tracking.\n\n"
          "All cameras must be synchronized. If a camera rig provides 'almost synchronized' frames, the timestamps "
          "should be within 1 millisecond.\n\n"
          "Images (masks, depth images, etc.) can be numpy arrays or tensors, both GPU (CUDA) and CPU.\n"
          "All data must be of the same type (either GPU or CPU).\n"
          "This is not the same as `odom_config.use_gpu` - if odometry uses GPU for computations,\n"
          "images etc. can still be either CPU or GPU arrays/tensors. The reverse does not hold:\n"
          "odometry with `use_gpu` disabled only accepts CPU arrays/tensors.\n\n"
          "The images etc. must be in the same order as cameras in the rig.\n"
          "If data for a camera is not available, pass empty array or tensor for that camera image.\n"
          "Cycling through cameras or camera groups across calls is not supported.\n\n"
          "Parameters:\n"
          "    timestamp: Image timestamp in nanoseconds\n"
          "    images: List of numpy arrays containing the camera images\n"
          "    masks: Optional list of 2D uint8 numpy arrays containing masks for the images. Non-zero pixels are\n"
          "        excluded from feature tracking and, in RGBD and Multisensor modes, from depth. A mask may have a\n"
          "        different resolution than its image; it is resized with nearest-neighbor interpolation.\n"
          "    depths: Optional list of numpy arrays containing depth images\n"
          "    options: Optional per-frame options that override default settings for this call only\n\n"
          "Returns:\n"
          "    :class:`PoseEstimate` object with the computed pose. If tracking fails, `world_from_rig` is `None`.")
      .def(
          "register_imu_measurement",
          [](Odometry& self, uint32_t sensor_index, const ImuMeasurement& imu_measurement) {
            self.RegisterImuMeasurement(sensor_index, imu_measurement);
          },
          nb::arg("sensor_index"), nb::arg("imu_measurement"),
          "Register an IMU measurement.\n\n"
          "Requires Inertial mode, or Multisensor mode with an IMU configured in the rig.\n"
          "If visual odometry loses camera position, it briefly continues execution using user-provided\n"
          "IMU measurements while trying to recover the position.\n"
          "IMU sensors and cameras clocks must be synchronized, :meth:`track` and "
          ":meth:`register_imu_measurement` must be called in non-decreasing timestamp order and externally "
          "serialized on the same tracker. Do not call them concurrently from different threads. If IMU samples "
          "are captured on a separate thread, buffer them and submit them in timestamp order from the same "
          "sequence that calls :meth:`track`, or protect all calls with caller-owned synchronization.")
      .def(
          "get_last_observations",
          [](const Odometry& self, uint32_t camera_index) -> std::vector<Observation> {
            return self.GetLastObservations(camera_index);
          },
          nb::arg("camera_index"),
          "Get an array of observations from the last VO frame.\n\n"
          "Requires `enable_observations_export=True` in :class:`Odometry.Config`.")
      .def(
          "get_last_landmarks", [](Odometry& self) -> std::vector<Landmark> { return self.GetLastLandmarks(); },
          "Get an array of landmarks from the last VO frame.\n\n"
          "Landmarks are 3D points in the rig frame of the last VO frame.\n"
          "Requires `enable_landmarks_export=True` in :class:`Odometry.Config`.")
      .def(
          "get_last_gravity",
          [](const Odometry& self) -> nb::object {
            auto gravity = self.GetLastGravity();
            if (gravity.has_value()) {
              return nb::cast(gravity.value());
            } else {
              return nb::none();
            }
          },
          "Get gravity vector in the last VO frame.\n\n"
          "Returns `None` if gravity is not yet available.\n"
          "Requires Inertial mode, or Multisensor mode with an IMU configured in the rig.")
      .def(
          "get_final_landmarks",
          [](const Odometry& self) -> std::unordered_map<uint64_t, Vector3f> { return self.GetFinalLandmarks(); },
          "Get all final landmarks from all frames.\n\n"
          "Landmarks are 3D points in the odometry start frame.\n"
          "Requires `enable_final_landmarks_export=True` in :class:`Odometry.Config`.")
      .def(
          "get_state",
          [](const Odometry& self) -> Odometry::State {
            Odometry::State state;
            self.GetState(state);
            return state;
          },
          "Get the current tracker state (pose, observations, landmarks, etc) as a State object.\n\n"
          "Returns:\n    Odometry.State: The current tracker state snapshot.")
      .def(
          "get_primary_cameras", [](const Odometry& self) -> std::vector<uint8_t> { return self.GetPrimaryCameras(); },
          "Returns a list of primary cameras.\n\n"
          "Primary cameras are the ones where observations are always present.\n"
          "The list is required to initialize Slam.")
      .def(
          "apply_expert_parameters",
          [](Odometry& self, const nb::dict& parameters) {
            std::vector<cuvslam::internal::InternalParameter> params;
            params.reserve(parameters.size());
            // Materialise strings so string_views remain valid for the duration of the call.
            std::vector<std::string> keys, values;
            keys.reserve(parameters.size());
            values.reserve(parameters.size());
            for (auto [k, v] : parameters) {
              keys.push_back(nb::cast<std::string>(k));
              values.push_back(nb::cast<std::string>(v));
              params.push_back({keys.back(), values.back()});
            }
            self.ApplyPersistentInternalParameters(params);
          },
          nb::arg("parameters"),
          "Apply expert parameters by string key/value pairs.\n\n"
          "Allows tuning internal runtime settings after tracker creation. Unknown keys log a\n"
          "warning and are ignored. Invalid values raise RuntimeError.\n\n"
          "Supported keys:\n\n"
          "  SBA (all modes):\n"
          "    ``sba.num_sba_frames``, ``sba.num_inertial_sba_frames``, ``sba.num_fixed_sba_frames``,\n"
          "    ``sba.num_sba_iterations``, ``sba.robustifier_scale``, ``sba.use_sba_winsorizer``\n\n"
          "  StateMachine / IMU gravity (Inertial mode only):\n"
          "    ``sm.gravity_update_period_ns``, ``sm.max_integration_time_ns``,\n"
          "    ``sm.min_num_kf_for_gravity``, ``sm.min_time_period_ns``, ``sm.max_time_period_ns``\n\n"
          "Note: ``sba.async`` and ``sba.mode`` are construction-time only; set them in\n"
          ":class:`Odometry.Config` before creating the tracker.\n\n"
          "Example::\n\n"
          "    odometry.apply_expert_parameters({\n"
          "        'sba.num_sba_frames': '5',\n"
          "        'sba.robustifier_scale': '0.3',\n"
          "    })\n\n"
          "Args:\n"
          "    parameters (dict[str, str]): Map of key/value string pairs to apply.");

  // Slam class must be defined before its nested enums/classes are bound to it.
  auto slam_cls = nb::class_<Slam>(
      m, "Slam",
      "Builds and optimizes a reusable map from odometry results, including loop closure, map persistence, and "
      "relocalization.\n\n"
      "Use directly for manual orchestration, or access Tracker's instance through its `slam` property.\n\n"
      "`save_map`, `flush_map`, `localize_in_map` and `recognize_place_by_frame` return a request, which tells when "
      "SLAM has run it and what came of it. Unless `Slam.Config.sync_mode` is set, SLAM runs it on its own thread, "
      "and the request is done some time after the call returns.");

  nb::enum_<Slam::DataLayer>(slam_cls, "DataLayer", "Data layer for SLAM")
      .value("Landmarks", Slam::DataLayer::Landmarks, "Landmarks that are visible in the current frame")
      .value("Map", Slam::DataLayer::Map, "Landmarks of the map")
      .value("LoopClosure", Slam::DataLayer::LoopClosure,
             "Map's landmarks that are visible in the last loop closure event");
  // currently we don't expose EnableReadingData()/DisableReadingData() to python,
  // so we only need layer names for ReadLandmarks() binding
  // .value("PoseGraph", Slam::DataLayer::PoseGraph, "Pose Graph");

  nb::enum_<Slam::LoopClosureMode>(slam_cls, "LoopClosureMode", "Where loop closure looks for revisited places")
      .value("LSI", Slam::LoopClosureMode::LSI, "Landmark spatial index search around the current pose estimate")
      .value("VPR", Slam::LoopClosureMode::VPR, "At places proposed by visual place recognition; needs `use_vpr`");

  nb::class_<Slam::VprSettings>(slam_cls, "VprSettings",
                                "Visual place recognition settings, for `Slam.Config.use_vpr` and "
                                "`VprVocabularyBuilder`")
      .def(nb::init<std::string, float, std::string, uint32_t, uint32_t>(), nb::kw_only(),
           nb::arg("model_path") = Slam::VprSettings{}.model_path,
           nb::arg("score_threshold") = Slam::VprSettings{}.score_threshold,
           nb::arg("vocabulary_path") = Slam::VprSettings{}.vocabulary_path,
           nb::arg("vocabulary_min_keyframes") = Slam::VprSettings{}.vocabulary_min_keyframes,
           nb::arg("vocabulary_max_keyframes") = Slam::VprSettings{}.vocabulary_max_keyframes)
      .def_rw("model_path", &Slam::VprSettings::model_path,
              "AnyLoc TensorRT engine, built by `cuvslam.build_anyloc_engine` or the `anyloc_engine` target. The "
              "engine runs only on the GPU and TensorRT version that built it; otherwise constructing Slam or the "
              "builder raises.")
      .def_rw("score_threshold", &Slam::VprSettings::score_threshold,
              "Minimum similarity in [0, 1] for place recognition to report a match.")
      .def_rw("vocabulary_path", &Slam::VprSettings::vocabulary_path,
              "Vocabulary file `VprVocabularyBuilder` wrote, shared by the sessions of one domain; empty fits one "
              "per session. Needs `vocabulary_min_keyframes` and `vocabulary_max_keyframes` at their defaults. A "
              "loaded map of another vocabulary keeps its VPR map unused.")
      .def_rw("vocabulary_min_keyframes", &Slam::VprSettings::vocabulary_min_keyframes,
              "Keyframes a session maps before fitting its own vocabulary; nothing is recognized before. At least 1.")
      .def_rw("vocabulary_max_keyframes", &Slam::VprSettings::vocabulary_max_keyframes,
              "Most keyframes a session fits its own vocabulary to, fitting early once it maps more. At least "
              "`vocabulary_min_keyframes`.")
      .def("__repr__", [](const Slam::VprSettings& settings) {
        return nb::str(
                   "cuvslam.Slam.VprSettings(model_path={}, score_threshold={}, vocabulary_path={}, "
                   "vocabulary_min_keyframes={}, vocabulary_max_keyframes={})")
            .format(settings.model_path, settings.score_threshold, settings.vocabulary_path,
                    settings.vocabulary_min_keyframes, settings.vocabulary_max_keyframes);
      });

  nb::class_<Slam::Config>(slam_cls, "Config", "SLAM configuration parameters")
      .def(nb::init<std::string, bool, bool, bool, bool, bool, float, float, uint32_t, uint32_t, uint32_t, uint32_t,
                    bool, const Slam::VprSettings&, Slam::LoopClosureMode>(),
           nb::kw_only(), nb::arg("map_path") = Slam::Config{}.map_path, nb::arg("use_gpu") = Slam::Config{}.use_gpu,
           nb::arg("sync_mode") = Slam::Config{}.sync_mode,
           nb::arg("enable_reading_internals") = true,  // enable by default; in Python convenience is a priority
           nb::arg("planar_constraints") = Slam::Config{}.planar_constraints,
           nb::arg("gt_align_mode") = Slam::Config{}.gt_align_mode,
           nb::arg("map_cell_size") = Slam::Config{}.map_cell_size,
           nb::arg("max_landmarks_distance") = Slam::Config{}.max_landmarks_distance,
           nb::arg("max_map_size") = Slam::Config{}.max_map_size,
           nb::arg("throttling_time_ms") = Slam::Config{}.throttling_time_ms,
           nb::arg("retention_time_ms") = Slam::Config{}.retention_time_ms,
           nb::arg("delay_warning_queue_size") = Slam::Config{}.delay_warning_queue_size,
           nb::arg("use_vpr") = Slam::Config{}.use_vpr, nb::arg("vpr_settings") = Slam::Config{}.vpr_settings,
           nb::arg("loop_closure_mode") = Slam::Config{}.loop_closure_mode)
      .def_rw("map_path", &Slam::Config::map_path,
              "If empty, map is kept in memory only. Else, map is synced to disk (LMDB) at this path, allowing "
              "large-scale maps; if the path already exists it will be overwritten. `flush_map` saves the map there, "
              "and `save_map` fails. To load an existing map, use `localize_in_map`; once it succeeds, the session "
              "writes the loaded folder if `attach` is set, and no map file otherwise.")
      .def_rw("use_gpu", &Slam::Config::use_gpu, "Whether to use GPU acceleration")
      .def_rw("sync_mode", &Slam::Config::sync_mode,
              "If true, localization and mapping run in the same thread as visual odometry")
      .def_rw("enable_reading_internals", &Slam::Config::enable_reading_internals,
              "Enable reading internal data from SLAM")
      .def_rw("planar_constraints", &Slam::Config::planar_constraints,
              "Modify poses so camera moves on a horizontal plane")
      .def_rw("gt_align_mode", &Slam::Config::gt_align_mode, "Special mode for visual map building with ground truth")
      .def_rw("map_cell_size", &Slam::Config::map_cell_size,
              "Size of map cell (0 to auto-calculate from camera baseline)")
      .def_rw("max_landmarks_distance", &Slam::Config::max_landmarks_distance,
              "Maximum distance from camera to landmark for inclusion in map")
      .def_rw("max_map_size", &Slam::Config::max_map_size,
              "Maximum number of poses in SLAM pose graph (0 for unlimited)")
      .def_rw("throttling_time_ms", &Slam::Config::throttling_time_ms,
              "Minimum time between loop closure events in milliseconds")
      .def_rw("retention_time_ms", &Slam::Config::retention_time_ms,
              "How long the past is preserved. Maximum time to keep odometries delta history to be able "
              "to process LocalizeInMap within timestamps from past.")
      .def_rw("delay_warning_queue_size", &Slam::Config::delay_warning_queue_size,
              "Length of the SLAM input queue at which cuVSLAM warns that SLAM is falling behind odometry. "
              "Diagnostic only: exceeding it does not change tracking behavior, it only prints a warning (requires "
              "verbosity Warning or higher, see set_verbosity). Default: 10 queued commands.")
      .def_rw("use_vpr", &Slam::Config::use_vpr,
              "Enable visual place recognition (AnyLoc); needs a USE_TENSORRT build, `use_gpu` and "
              "`vpr_settings.model_path`. Its map is part of the SLAM map: `track` adds one frame per pose graph node, "
              "bounded by `max_map_size`.")
      .def_rw("vpr_settings", &Slam::Config::vpr_settings,
              "Place recognition settings, see `Slam.VprSettings`; non-default vocabulary ones need `use_vpr`.")
      .def_rw("loop_closure_mode", &Slam::Config::loop_closure_mode,
              "Where loop closure looks for revisited places, see `Slam.LoopClosureMode`. `VPR` needs `use_vpr` and "
              "`gt_align_mode` off, else constructing Slam raises ValueError.")
      .def("__repr__", [](const Slam::Config& cfg) {
        return nb::str(
                   "cuvslam.Slam.Config(map_path={}, use_gpu={}, sync_mode={}, enable_reading_internals={}, "
                   "planar_constraints={}, gt_align_mode={}, map_cell_size={}, max_landmarks_distance={}, "
                   "max_map_size={}, throttling_time_ms={}, retention_time_ms={}, delay_warning_queue_size={}, "
                   "use_vpr={}, vpr_settings={}, loop_closure_mode={})")
            .format(cfg.map_path, cfg.use_gpu, cfg.sync_mode, cfg.enable_reading_internals, cfg.planar_constraints,
                    cfg.gt_align_mode, cfg.map_cell_size, cfg.max_landmarks_distance, cfg.max_map_size,
                    cfg.throttling_time_ms, cfg.retention_time_ms, cfg.delay_warning_queue_size, cfg.use_vpr,
                    cfg.vpr_settings, cfg.loop_closure_mode);
      });

  nb::class_<Slam::LocalizationSettings>(slam_cls, "LocalizationSettings", "Localization settings")
      // .def(nb::init<>())
      .def(
          "__init__",
          [](Slam::LocalizationSettings* self, float horizontal_search_radius, float vertical_search_radius,
             float horizontal_step, float vertical_step, float angular_step_rads, uint32_t vpr_candidates) {
            new (self) Slam::LocalizationSettings{};
            self->horizontal_search_radius = horizontal_search_radius;
            self->vertical_search_radius = vertical_search_radius;
            self->horizontal_step = horizontal_step;
            self->vertical_step = vertical_step;
            self->angular_step_rads = angular_step_rads;
            self->vpr_candidates = vpr_candidates;
          },
          nb::kw_only(), nb::arg("horizontal_search_radius"), nb::arg("vertical_search_radius"),
          nb::arg("horizontal_step"), nb::arg("vertical_step"), nb::arg("angular_step_rads"),
          nb::arg("vpr_candidates") = Slam::LocalizationSettings{}.vpr_candidates)
      .def_rw("horizontal_search_radius", &Slam::LocalizationSettings::horizontal_search_radius,
              "Horizontal search radius in meters")
      .def_rw("vertical_search_radius", &Slam::LocalizationSettings::vertical_search_radius,
              "Vertical search radius in meters")
      .def_rw("horizontal_step", &Slam::LocalizationSettings::horizontal_step, "Horizontal step in meters")
      .def_rw("vertical_step", &Slam::LocalizationSettings::vertical_step, "Vertical step in meters")
      .def_rw("angular_step_rads", &Slam::LocalizationSettings::angular_step_rads,
              "Angular step around vertical axis in radians")
      .def_rw("vpr_candidates", &Slam::LocalizationSettings::vpr_candidates,
              "Max places `localize_in_map` tries without a guess pose, best first.")
      .def("__repr__", [](const Slam::LocalizationSettings& settings) {
        return nb::str(
                   "cuvslam.Slam.LocalizationSettings(horizontal_search_radius={}, "
                   "vertical_search_radius={}, horizontal_step={}, vertical_step={}, "
                   "angular_step_rads={}, vpr_candidates={})")
            .format(settings.horizontal_search_radius, settings.vertical_search_radius, settings.horizontal_step,
                    settings.vertical_step, settings.angular_step_rads, settings.vpr_candidates);
      });

  nb::class_<Slam::Metrics>(slam_cls, "Metrics", "SLAM metrics")
      .def(nb::init<>())
      .def_rw("timestamp_ns", &Slam::Metrics::timestamp_ns, "Timestamp of measurements in nanoseconds")
      .def_rw("lc_status", &Slam::Metrics::lc_status, "Loop closure status")
      .def_rw("pgo_status", &Slam::Metrics::pgo_status, "Pose graph optimization status")
      .def_rw("lc_selected_landmarks_count", &Slam::Metrics::lc_selected_landmarks_count,
              "Count of landmarks selected for loop closure")
      .def_rw("lc_tracked_landmarks_count", &Slam::Metrics::lc_tracked_landmarks_count,
              "Count of landmarks tracked in loop closure")
      .def_rw("lc_pnp_landmarks_count", &Slam::Metrics::lc_pnp_landmarks_count,
              "Count of landmarks in PnP for loop closure")
      .def_rw("lc_good_landmarks_count", &Slam::Metrics::lc_good_landmarks_count, "Count of landmarks in loop closure")
      .def("__repr__", [](const Slam::Metrics& metrics) {
        return nb::str(
                   "cuvslam.Slam.Metrics(timestamp_ns={}, lc_status={}, pgo_status={}, "
                   "lc_selected_landmarks_count={}, lc_tracked_landmarks_count={}, "
                   "lc_pnp_landmarks_count={}, lc_good_landmarks_count={})")
            .format(metrics.timestamp_ns, metrics.lc_status, metrics.pgo_status, metrics.lc_selected_landmarks_count,
                    metrics.lc_tracked_landmarks_count, metrics.lc_pnp_landmarks_count,
                    metrics.lc_good_landmarks_count);
      });

  // Slam pose graph data structures
  nb::class_<Slam::PoseGraphNode>(slam_cls, "PoseGraphNode", "Node in a pose graph")
      .def(nb::init<>())
      .def_rw("id", &Slam::PoseGraphNode::id, "Node identifier")
      .def_rw("node_pose", &Slam::PoseGraphNode::node_pose, "Node pose")
      .def("__repr__", [](const Slam::PoseGraphNode& node) {
        return nb::str("cuvslam.PoseGraphNode(id={}, node_pose={})").format(node.id, node.node_pose);
      });

  auto pg_edge_cls =
      nb::class_<Slam::PoseGraphEdge>(slam_cls, "PoseGraphEdge", "Edge in a pose graph")
          .def(nb::init<>())
          .def_rw("node_from", &Slam::PoseGraphEdge::node_from, "Source node ID")
          .def_rw("node_to", &Slam::PoseGraphEdge::node_to, "Target node ID")
          .def_rw("transform", &Slam::PoseGraphEdge::transform, "Transformation from source to target node")
          .def("__repr__", [](const Slam::PoseGraphEdge& edge) {
            return nb::str("cuvslam.PoseGraphEdge(node_from={}, node_to={}, transform={})")
                .format(edge.node_from, edge.node_to, edge.transform);
          });
  bind_array_accessors(pg_edge_cls, "covariance", &Slam::PoseGraphEdge::covariance,
                       "Covariance matrix of the transformation");

  nb::class_<Slam::PoseGraph>(slam_cls, "PoseGraph", "Pose graph structure")
      .def(nb::init<>())
      .def_rw("nodes", &Slam::PoseGraph::nodes, "List of nodes in the graph")
      .def_rw("edges", &Slam::PoseGraph::edges, "List of edges in the graph")
      .def("__repr__", [](const Slam::PoseGraph& pg) {
        return nb::str("cuvslam.PoseGraph(nodes={}, edges={})").format(pg.nodes, pg.edges);
      });

  // Slam landmarks data structures
  nb::class_<Slam::Landmark>(slam_cls, "Landmark",
                             "Landmark with additional information.\n\n"
                             "Contains unique identifier, weight, and 3D coordinates in the world frame.")
      .def(nb::init<>())
      .def_rw("id", &Slam::Landmark::id, "Unique ID of the landmark")
      .def_rw("weight", &Slam::Landmark::weight, "Landmark weight (selection/reliability metric)")
      .def_rw("coords", &Slam::Landmark::coords, "3D coordinates of the landmark in the world coordinate frame")
      .def("__repr__", [](const Slam::Landmark& l) {
        return nb::str("cuvslam.Slam.Landmark(id={}, weight={}, coords={})").format(l.id, l.weight, l.coords);
      });

  nb::class_<Slam::Landmarks>(slam_cls, "Landmarks", "Collection of landmarks with a capture timestamp.")
      .def(nb::init<>())
      .def_rw("timestamp_ns", &Slam::Landmarks::timestamp_ns, "Timestamp of landmarks in nanoseconds")
      .def_rw("landmarks", &Slam::Landmarks::landmarks, "List of landmarks, see :class:`Slam.Landmark`")
      .def("__repr__", [](const Slam::Landmarks& ls) {
        return nb::str("cuvslam.Slam.Landmarks(timestamp_ns={}, landmarks=[{} items])")
            .format(ls.timestamp_ns, ls.landmarks.size());
      });

  nb::class_<Slam::PlaceRecognition>(slam_cls, "PlaceRecognition", "Result of :meth:`Slam.recognize_place_by_frame`")
      .def(nb::init<>())
      .def_rw("node_id", &Slam::PlaceRecognition::node_id, "Pose graph node of the matched frame")
      .def_rw("pose", &Slam::PlaceRecognition::pose, "Current world pose of that node")
      .def_rw("score", &Slam::PlaceRecognition::score, "Similarity in [0, 1]")
      .def_rw("timestamp_ns", &Slam::PlaceRecognition::timestamp_ns, "Timestamp of the matched frame in nanoseconds")
      .def("__repr__", [](const Slam::PlaceRecognition& p) {
        return nb::str("cuvslam.Slam.PlaceRecognition(node_id={}, pose={}, score={}, timestamp_ns={})")
            .format(p.node_id, p.pose, p.score, p.timestamp_ns);
      });

#define CUVSLAM_REQUEST_DOC                                                                                       \
  "SLAM runs it on its own thread unless `Slam.Config.sync_mode` is set, in which case it is done when the call " \
  "that made it returns. The request does not keep its Slam alive: destroying the Slam first may drop it unrun."
  BindSlamRequest<bool>(slam_cls, "MapWriteRequest",
                        "Request made by :meth:`Slam.save_map` or :meth:`Slam.flush_map`.\n\n" CUVSLAM_REQUEST_DOC)
      .def(
          "result",
          [](const SlamRequest<bool>& self, std::optional<double> timeout) { return WaitForOutcome(self, timeout); },
          nb::arg("timeout") = nb::none(),
          "Wait for the request, without holding the GIL, and tell whether the map was written.\n\n"
          "Parameters:\n"
          "    timeout: Most seconds to wait, or None to wait until it is done\n"
          "Raises TimeoutError if it is not done within `timeout`, and RuntimeError if it was dropped.");

  auto localization_request_cls = BindSlamRequest<Result<Pose>>(
      slam_cls, "LocalizationRequest", "Request made by :meth:`Slam.localize_in_map`.\n\n" CUVSLAM_REQUEST_DOC);
  localization_request_cls.def("started", &SlamRequest<Result<Pose>>::Started,
                               "True once SLAM has begun localizing, which may be long after the request was made.");
  BindResultOutcome(localization_request_cls,
                    "Wait for the request, without holding the GIL, and return the localized rig pose, or None if "
                    "localization failed; `error_message` then tells why.\n\n"
                    "Parameters:\n"
                    "    timeout: Most seconds to wait, or None to wait until it is done\n"
                    "Raises TimeoutError if it is not done within `timeout`, and RuntimeError if it was dropped.");

  auto place_request_cls = BindSlamRequest<Result<Slam::PlaceRecognition>>(
      slam_cls, "PlaceRecognitionRequest",
      "Request made by :meth:`Slam.recognize_place_by_frame`.\n\n" CUVSLAM_REQUEST_DOC);
#undef CUVSLAM_REQUEST_DOC
  BindResultOutcome(place_request_cls,
                    "Wait for the request, without holding the GIL, and return the matched place, or None if no "
                    "mapped place matched or recognition is off; `error_message` then tells which.\n\n"
                    "Parameters:\n"
                    "    timeout: Most seconds to wait, or None to wait until it is done\n"
                    "Raises TimeoutError if it is not done within `timeout`, and RuntimeError if it was dropped.");

  nb::class_<VprVocabularyBuilder>(
      m, "VprVocabularyBuilder",
      "Fits the place recognition vocabulary of one operating domain, for `Slam.VprSettings.vocabulary_path`, as a "
      "session fits its own, to images spread over recordings of the domain. Needs what `Slam.Config.use_vpr` "
      "needs.")
      .def(nb::init<const Slam::VprSettings&>(), nb::arg("settings"),
           "Load the engine of `settings.model_path`; sessions need an engine of the same network. "
           "`vocabulary_min_keyframes` and `vocabulary_max_keyframes` are counted in images; the rest of `settings` "
           "is ignored. Raises ValueError if `vocabulary_min_keyframes` is 0 or above `vocabulary_max_keyframes`, "
           "and RuntimeError if the engine cannot be loaded.")
      .def_prop_ro("capacity", &VprVocabularyBuilder::GetCapacity,
                   "Most images fitted to, `Slam.VprSettings.vocabulary_max_keyframes`; spread them out")
      .def(
          "add_image",
          [](VprVocabularyBuilder& self, const nb::ndarray<nb::ro>& image) {
            THROW_INVALID_ARG_IF(!image.data() || image.size() == 0, GetArrayErrorMsg(ArrayType::Image));
            self.AddImage(ImageFromNDArray(image, 0, 0, ArrayType::Image));
          },
          nb::arg("image"),
          "Describe an image of the camera SLAM maps, its first primary camera.\n\n"
          "Parameters:\n"
          "    image: uint8 array of shape (height, width) or (height, width, 3), in CPU or GPU memory\n\n"
          "Raises ValueError if `image` is unusable, past `capacity` or after `save`, and RuntimeError if the engine "
          "fails on it.")
      .def("save", &VprVocabularyBuilder::Save, nb::arg("path"), nb::call_guard<nb::gil_scoped_release>(),
           "Fit the vocabulary to the images added (first call only), then write it to `path`.\n\n"
           "Raises ValueError with fewer than `vocabulary_min_keyframes` images, and RuntimeError if `path` cannot "
           "be written.");

  // Slam class methods
  slam_cls
      .def(nb::init<const Rig&, const std::vector<uint8_t>&, const Slam::Config&>(), nb::arg("rig"),
           nb::arg("primary_cameras"), nb::arg("config") = Slam::Config{},
           "Construct SLAM for a camera rig.\n\n"
           "Parameters:\n"
           "    rig: Camera rig configuration\n"
           "    primary_cameras: Distinct, non-empty list of indices of rig cameras, each in 0..255\n"
           "    config: SLAM configuration\n"
           "Raises TypeError if an index is not an integer in 0..255, and ValueError if the rig,\n"
           "primary_cameras or config are invalid.")
      .def("track", &Slam::Track, nb::arg("state"), nb::arg("gt_pose") = nullptr,
           "Update SLAM pose based on Odometry state and past SLAM loop closures.\n\n"
           "This method should be called after each successful Odometry.track() call.\n"
           "Parameters:\n"
           "    state: Odometry state containing all tracking data\n"
           "    gt_pose: Optional ground truth pose. Should be provided if `gt_align_mode` is enabled, otherwise "
           "should be None.")
      .def("get_pose", &Slam::GetPose,
           "Get the current SLAM rig pose in the world frame.\n\n"
           "Returns the most recent pose computed by SLAM. Before the first keyframe is processed the pose is the\n"
           "identity transform.\n"
           "Returns:\n"
           "    Current rig pose in world frame")
      .def(
          "get_all_slam_poses",
          [](const Slam& self, uint32_t max_poses_count) -> std::vector<PoseStamped> {
            std::vector<PoseStamped> poses;
            self.GetAllSlamPoses(poses, max_poses_count);
            return poses;
          },
          nb::arg("max_poses_count") = 0,
          "Get all SLAM poses for each frame.\n\n"
          "Parameters:\n"
          "    max_poses_count: Maximum number of poses to return (0 for all)\n"
          "Returns:\n"
          "    List of poses with timestamps\n"
          "This call could be blocked by slam thread.")
      .def(
          "save_map",
          [](Slam& self, std::string_view folder_name) {
            auto request = std::make_shared<SlamRequest<bool>>();
            self.SaveMap(folder_name, [settler = MakeSettler(request)](bool success) { settler->Finish(success); });
            return request;
          },
          nb::arg("folder_name"),
          "Save SLAM database (map) to a folder.\n\n"
          "This folder will be created if it does not exist.\n"
          "**WARNING**: *Contents of the folder will be overwritten.*\n"
          "It fails while the session writes its map in place (`map_path`, or `localize_in_map` with `attach`): "
          "`flush_map` saves it there. It also fails for the folder of a map that `localize_in_map` loaded and the "
          "folders that contain it.\n"
          "Unless `Slam.Config.sync_mode` is set, the map is saved on the SLAM thread after this call returns.\n\n"
          "Parameters:\n"
          "    folder_name: Folder name where SLAM database will be saved\n"
          "Returns:\n"
          "    A :class:`Slam.MapWriteRequest`, whose `result()` tells whether the map was saved")
      .def(
          "flush_map",
          [](Slam& self) {
            auto request = std::make_shared<SlamRequest<bool>>();
            self.FlushMap([settler = MakeSettler(request)](bool success) { settler->Finish(success); });
            return request;
          },
          "Write all unsaved data of the map to its map file: `map_path`, or the folder that `localize_in_map` "
          "attached.\n\n"
          "The file then holds the whole map, and mapping goes on as before. It fails without one.\n"
          "Unless `Slam.Config.sync_mode` is set, the map is written on the SLAM thread after this call returns.\n\n"
          "Returns:\n"
          "    A :class:`Slam.MapWriteRequest`, whose `result()` tells whether the map was flushed")
      .def(
          "localize_in_map",
          [](Slam& self, std::string_view folder_name, int64_t timestamp_ns, const Pose* guess_pose,
             const std::vector<nb::ndarray<nb::ro>>& images, const Slam::LocalizationSettings& settings, bool attach) {
            auto image_set = ImageSetFromNDArrays(images, timestamp_ns, ArrayType::Image);
            auto request = std::make_shared<SlamRequest<Result<Pose>>>();
            self.LocalizeInMap(
                folder_name, timestamp_ns, guess_pose, image_set, settings, [request] { request->Start(); },
                [settler = MakeSettler(request)](const Result<Pose>& result) { settler->Finish(result); }, attach);
            return request;
          },
          nb::arg("folder_name"), nb::arg("timestamp_ns"), nb::arg("guess_pose").none(), nb::arg("images"),
          nb::arg("settings"), nb::arg("attach") = false,
          "Localize in the existing database (map).\n\n"
          "If ``Slam.Config.sync_mode`` is false, work is queued for the background slam thread, and the request "
          "is done when localization finishes. If ``Slam.Config.sync_mode`` is true, localization runs immediately "
          "before this call returns.\n"
          "Finds the rig pose in the saved map. If successful, replace current map with saved one.\n"
          "With guess_pose=None, it needs `Slam.Config.use_vpr` and a map saved with it.\n"
          "It fails if the map has more nodes than `Slam.Config.max_map_size` (0: no limit), and for the folder of "
          "the map file this session writes; `flush_map` saves that one.\n"
          "Parameters:\n"
          "    folder_name: Folder containing the saved SLAM map\n"
          "    timestamp_ns: Timestamp for the image frame in nanoseconds\n"
          "    guess_pose: Initial guess for rig pose at the image timestamp, or None to use place recognition\n"
          "    images: List of numpy arrays containing the camera images\n"
          "    settings: Localization settings\n"
          "    attach: On success, the session writes its map into folder_name from then on, as with `map_path`: "
          "`flush_map` saves it there, `save_map` fails, and destroying Slam writes it there. The folder holds a "
          "whole map only after that. Nothing else may open the folder while it is attached.\n"
          "Returns:\n"
          "    A :class:`Slam.LocalizationRequest`, whose `result()` is the localized pose, or None with an "
          "`error_message`")
      .def(
          "get_landmarks",
          [](Slam& self, Slam::DataLayer layer) -> Slam::Landmarks {
            self.EnableReadingData(layer, 100000);
            auto landmarks = self.ReadLandmarks(layer);
            return landmarks ? *landmarks : Slam::Landmarks{};
          },
          nb::arg("layer"),
          "Get landmarks for a given data layer of SLAM.\n\n"
          "Parameters:\n"
          "    layer: Data layer to read (see `Slam.DataLayer`)\n"
          "Returns:\n"
          "    Landmarks for a given data layer")
      .def(
          "get_pose_graph",
          [](Slam& self) -> Slam::PoseGraph {
            self.EnableReadingData(Slam::DataLayer::PoseGraph, 1000);
            auto pose_graph = self.ReadPoseGraph();
            return pose_graph ? *pose_graph : Slam::PoseGraph{};
          },
          "Get pose graph consisting of all keyframes and their connections including loop closures.\n\n"
          "Returns:\n"
          "    Pose graph with nodes and edges")
      .def(
          "recognize_place_by_frame",
          [](Slam& self, const std::vector<nb::ndarray<nb::ro>>& images, int64_t timestamp_ns) {
            auto image_set = ImageSetFromNDArrays(images, timestamp_ns, ArrayType::Image);
            auto request = std::make_shared<SlamRequest<Result<Slam::PlaceRecognition>>>();
            self.RecognizePlaceByFrame(image_set,
                                       [settler = MakeSettler(request)](const Result<Slam::PlaceRecognition>& result) {
                                         settler->Finish(result);
                                       });
            return request;
          },
          nb::arg("images"), nb::arg("timestamp_ns"),
          "Find the pose graph node whose mapped frame looks most like `images`, without geometric verification.\n\n"
          "Parameters:\n"
          "    images: List of numpy arrays containing the camera images\n"
          "    timestamp_ns: Timestamp of the frame in nanoseconds\n"
          "Returns:\n"
          "    A :class:`Slam.PlaceRecognitionRequest`, whose `result()` is the matched place, or None with an "
          "`error_message`, which tells whether no mapped place matched")
      .def(
          "get_slam_metrics",
          [](const Slam& self) -> Slam::Metrics {
            Slam::Metrics metrics;
            self.GetSlamMetrics(metrics);
            return metrics;
          },
          "Get SLAM metrics.\n\n"
          "Returns:\n"
          "    SLAM metrics")
      .def(
          "get_loop_closure_poses",
          [](const Slam& self) -> std::vector<PoseStamped> {
            std::vector<PoseStamped> poses;
            self.GetLoopClosurePoses(poses);
            return poses;
          },
          "Get list of last 10 loop closure poses with timestamps.\n\n"
          "Returns:\n"
          "    List of poses with timestamps");

  auto tracker_cls = nb::class_<Tracker>(m, "Tracker",
                                         "Coordinates cuVSLAM Odometry and optional SLAM.\n\n"
                                         "Submit frames and IMU measurements through this class. Use the `odometry` "
                                         "and `slam` properties for module-specific queries and operations.");

  nb::enum_<Tracker::Mode>(tracker_cls, "Mode", "What the tracker runs, and in which thread")
      .value("OdometryOnlyRealtime", Tracker::Mode::OdometryOnlyRealtime,
             "Odometry only, bundle adjustment on a background thread.")
      .value("OdometryOnlyOffline", Tracker::Mode::OdometryOnlyOffline,
             "Odometry only, bundle adjustment in the calling thread, so every `track()` result is final.")
      .value("OdometryWithSlamRealtime", Tracker::Mode::OdometryWithSlamRealtime,
             "Odometry in the calling thread, bundle adjustment and SLAM on background threads.")
      .value("OdometryWithSlamOffline", Tracker::Mode::OdometryWithSlamOffline,
             "Odometry and SLAM, both in the calling thread, which makes a run reproducible.");

  tracker_cls
      .def(
          "__init__",
          [](Tracker* self, const Rig& rig, Tracker::Mode mode, const std::optional<Odometry::Config>& odom_config,
             const std::optional<Slam::Config>& slam_config) {
            // An omitted config means the Python default, which is not the C++ default.
            const Odometry::Config odometry_config = odom_config.value_or(PyDefaultOdometryConfig());
            new (self) Tracker(rig, mode, odometry_config, slam_config.has_value() ? &*slam_config : nullptr);
          },
          nb::arg("rig"), nb::arg("mode"), nb::arg("odom_config") = nb::none(), nb::arg("slam_config") = nb::none(),
          "Initialize the cuVSLAM system. Each `Odometry.OdometryMode` has specific `rig` requirements.\n\n"
          "`mode` picks whether SLAM runs and whether the bundle adjuster and SLAM get threads of their own. It has "
          "to agree with the configurations: a realtime mode needs `odom_config.async_sba == True` and "
          "`slam_config.sync_mode == False`, an offline mode needs the opposite. The tracker checks these rather than "
          "changing them, so what you configure is what runs. Both fields default to the realtime values, so the "
          "offline modes need configurations that say so.\n\n"
          "Parameters:\n"
          "    rig: Camera rig configuration\n"
          "    mode: What to run, and whether to run it in the background, see :class:`cuvslam.Tracker.Mode`\n"
          "    odom_config: Optional odometry configuration (uses defaults if omitted)\n"
          "    slam_config: SLAM configuration, used only in the SLAM modes; None uses the SLAM defaults, which suit "
          "`Mode.OdometryWithSlamRealtime`. Must be None in the odometry-only modes. `gt_align_mode` requires "
          "standalone Odometry and Slam instances.\n\n"
          "Raises:\n"
          "    ValueError: If the rig is invalid, if a configuration disagrees with `mode`, or if `slam_config` is "
          "given in an odometry-only mode.")
      .def(
          "track",
          [](Tracker& self, int64_t timestamp, const std::vector<nb::ndarray<nb::ro>>& images,
             const std::optional<std::vector<nb::ndarray<nb::ro>>>& masks,
             const std::optional<std::vector<nb::ndarray<nb::ro>>>& depths)
              -> std::tuple<PoseEstimate, std::optional<Pose>> {
            if (masks.has_value()) {
              THROW_INVALID_ARG_IF(masks->size() != images.size() && !masks->empty(),
                                   "If the masks vector is not empty, its size must match the images vector size. "
                                   "Got masks size: " +
                                       std::to_string(masks->size()) +
                                       ", images size: " + std::to_string(images.size()));
            }

            const auto image_set = ImageSetFromNDArrays(images, timestamp, ArrayType::Image);
            const auto mask_set =
                masks.has_value() ? ImageSetFromNDArrays(*masks, timestamp, ArrayType::Mask) : Odometry::ImageSet();
            const auto depth_set =
                depths.has_value() ? ImageSetFromNDArrays(*depths, timestamp, ArrayType::Depth) : Odometry::ImageSet();
            auto result = self.Track(image_set, mask_set, depth_set);
            return {result.odometry, result.slam};
          },
          nb::arg("timestamp"), nb::arg("images"), nb::arg("masks") = nb::none(), nb::arg("depths") = nb::none(),
          "Track a rig pose using current image frame.\n\n"
          "This method combines odometry and SLAM processing in a single call.\n\n"
          "In inertial mode, if visual odometry tracker fails to compute a pose, the function returns the position "
          "calculated from a user-provided IMU data.\n"
          "If after several calls of Track() visual odometry is not able to recover, then invalid pose will be "
          "returned.\n"
          "Odometry will output poses in the same coordinate frame until a loss of tracking.\n\n"
          "To get SLAM poses, the tracker must be constructed with one of the `Mode.OdometryWithSlam*` modes.\n"
          "SLAM poses may have loop closure (LC) jumps when LC is detected and pose graph is optimized.\n"
          "SLAM poses cannot be adjusted retroactively, so use `slam.get_all_slam_poses()` to get a smooth "
          "trajectory up to the latest frame.\n"
          "Also, in a realtime mode, LC is done in a separate work thread to keep `track` call fast, so SLAM poses "
          "are not updated immediately.\n\n"
          "All cameras must be synchronized. If a camera rig provides 'almost synchronized' frames, the timestamps "
          "should be within 1 millisecond.\n\n"
          "Images (masks, depth images, etc.) can be numpy arrays or tensors, both GPU (CUDA) and CPU.\n"
          "All data must be of the same type (either GPU or CPU).\n"
          "This is not the same as `odom_config.use_gpu` - if odometry uses GPU for computations,\n"
          "images etc. can still be either CPU or GPU arrays/tensors. The reverse does not hold:\n"
          "odometry with `use_gpu` disabled only accepts CPU arrays/tensors.\n\n"
          "The images etc. must be in the same order as cameras in the rig.\n"
          "If data for a camera is not available, pass empty array or tensor for that camera image.\n"
          "Cycling through cameras or camera groups across calls is not supported.\n\n"
          "Parameters:\n"
          "    timestamp: Images timestamp in nanoseconds\n"
          "    images: List of numpy arrays or tensors containing the camera images\n"
          "    masks: Optional list of 2D uint8 numpy arrays or tensors containing masks for the images. Non-zero\n"
          "        pixels are excluded, see :meth:`Odometry.track`.\n"
          "    depths: Optional list of numpy arrays or tensors containing depth images\n\n"
          "Returns:\n"
          "    PoseEstimate: The computed pose estimate from Odometry. On failure `world_from_rig` will be `None`.\n"
          "    Pose: If SLAM is enabled, the computed pose estimate from SLAM, otherwise `None`.\n\n"
          "Raises:\n"
          "    ValueError: If data checks fail (e.g. timestamps are out of order, images sizes are inconsistent, "
          "etc.).")
      .def(
          "register_imu_measurement",
          [](Tracker& self, uint32_t sensor_index, const ImuMeasurement& imu_measurement) {
            self.RegisterImuMeasurement(sensor_index, imu_measurement);
          },
          nb::arg("sensor_index"), nb::arg("imu_measurement"),
          "Register an IMU measurement with the tracker.\n\n"
          "Requires Inertial odometry mode, or Multisensor odometry mode with an IMU configured in the rig.\n\n"
          "If visual odometry loses camera position, it briefly continues execution using user-provided IMU "
          "measurements while trying to recover the position. :meth:`register_imu_measurement` should be called in "
          "between image acquisitions however many IMU measurements there are:\n\n"
          "- tracker.track\n"
          "- tracker.register_imu_measurement\n"
          "- ...\n"
          "- tracker.register_imu_measurement\n"
          "- tracker.track\n\n"
          "Higher frequency IMU measurements are recommended.\n\n"
          "IMU sensors and cameras clocks must be synchronized. :meth:`track` and "
          ":meth:`register_imu_measurement` must be called in non-decreasing timestamp order; camera frame "
          "timestamps must be strictly increasing.\n\n"
          "Parameters:\n"
          "    sensor_index: Sensor index; must be 0, as only one sensor is supported now\n"
          "    imu_measurement: IMU measurement to register\n\n"
          "Raises:\n"
          "    ValueError: If IMU fusion is disabled or if called out of the order of timestamps.")
      .def("is_slam_enabled", &Tracker::IsSlamEnabled, "Return whether this tracker owns a SLAM instance.")
      .def_prop_ro(
          "odometry", [](const Tracker& self) -> const Odometry& { return self.GetOdometry(); },
          nb::rv_policy::reference_internal,
          "The underlying odometry instance, see :class:`cuvslam.Odometry`.\n\n"
          "Do not call ``track()`` on an Odometry obtained from Tracker; use ``Tracker.track()`` so SLAM receives "
          "every successful odometry state.")
      .def_prop_ro(
          "slam", [](Tracker& self) -> Slam& { return self.GetSlam(); }, nb::rv_policy::reference_internal,
          "The underlying SLAM instance, see :class:`cuvslam.Slam`.\n\n"
          "Do not call ``track()`` on a Slam obtained from Tracker; use ``Tracker.track()`` so odometry and SLAM "
          "remain synchronized.\n\n"
          "Raises:\n"
          "    RuntimeError: If SLAM is not enabled.");
}

}  // namespace cuvslam
