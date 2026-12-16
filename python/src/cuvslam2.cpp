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
#include <cmath>
#include <condition_variable>
#include <exception>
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

// PyCuVSLAM prioritises convenience over the C++ defaults: observation and landmark export, and reading the SLAM
// internals, are on unless the caller turns them off. Odometry, Slam and Tracker put these first, so the caller's
// params win; each object skips the keys of the other component.
const std::vector<ParamValue> kPyDefaultParams = {{"odometry.enable_observations_export", "true"},
                                                  {"odometry.enable_landmarks_export", "true"},
                                                  {"slam.enable_reading_internals", "true"}};

// Python values to parameters: each value is written as JSON text.
// Converts `params` in order, up to the first item that doesn't convert; `failure` gets that item's exception.
std::vector<ParamValue> ParamsPrefixFromDict(const nb::dict& params, std::exception_ptr* failure) {
  std::vector<ParamValue> result;
  const nb::object dumps = nb::module_::import_("json").attr("dumps");
  result.reserve(params.size());
  for (auto [key, value] : params) {
    try {
      const std::string name = nb::cast<std::string>(key);
      // JSON has no NaN or infinity; json.dumps would write them anyway, and the parser would reject the text.
      if (nb::isinstance<nb::float_>(value) && !std::isfinite(nb::cast<double>(value))) {
        throw std::invalid_argument(name + ": must be a finite number");
      }
      result.push_back(ParamValue{name, nb::cast<std::string>(dumps(value))});
    } catch (...) {
      *failure = std::current_exception();
      break;
    }
  }
  return result;
}

std::vector<ParamValue> ParamsFromDict(const std::optional<nb::dict>& params) {
  if (!params.has_value()) {
    return {};
  }
  std::exception_ptr failure;
  std::vector<ParamValue> result = ParamsPrefixFromDict(*params, &failure);
  if (failure) {
    std::rethrow_exception(failure);
  }
  return result;
}

// SetParams applies the values in order and stops at the first that fails. A value that doesn't convert stops them the
// same way: the values before it apply, and an error among them is reported first.
template <class Object>
void SetParamsFromDict(Object& object, const nb::dict& params) {
  std::exception_ptr failure;
  const std::vector<ParamValue> converted = ParamsPrefixFromDict(params, &failure);
  object.SetParams(converted);
  if (failure) {
    std::rethrow_exception(failure);
  }
}

// Parameters to a dict of Python values, in their order.
nb::dict ParamsToDict(const std::vector<ParamValue>& params) {
  const nb::object loads = nb::module_::import_("json").attr("loads");
  nb::dict result;
  for (const ParamValue& param : params) {
    result[param.key.c_str()] = loads(param.value);
  }
  return result;
}

// The Python defaults, then the caller's params.
std::vector<ParamValue> PyParams(const std::optional<nb::dict>& params) {
  std::vector<ParamValue> result = kPyDefaultParams;
  const std::vector<ParamValue> caller = ParamsFromDict(params);
  result.insert(result.end(), caller.begin(), caller.end());
  return result;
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
      "resolve_params",
      [](const std::optional<std::string>& edex, const std::optional<std::string>& cfg,
         const std::optional<std::vector<std::string>>& profiles,
         const std::optional<std::vector<std::string>>& sets) -> nb::dict {
        ParamSources sources;
        sources.edex = edex.value_or("");
        sources.cfg = cfg.value_or("");
        sources.profiles = profiles.value_or(std::vector<std::string>{});
        sources.sets = sets.value_or(std::vector<std::string>{});
        return ParamsToDict(ResolveParams(sources));
      },
      nb::kw_only(), nb::arg("edex") = nb::none(), nb::arg("cfg") = nb::none(), nb::arg("profiles") = nb::none(),
      nb::arg("sets") = nb::none(),
      "Merge parameter values from files and ``key=value`` strings.\n\n"
      "The sources apply in this order, and a later one wins for the same key: the optional ``\"params\"`` object of "
      "the EDEX header, the optional top-level ``\"params\"`` object of the .cfg file, the profiles (flat or nested "
      "JSON), then ``sets``. Every key is checked against all components, so a misspelled key fails here. The EDEX "
      "and .cfg files describe a dataset, so they cannot set where cuVSLAM writes: ``odometry.debug_dump_directory`` "
      "and ``slam.map_path``.\n\n"
      "Parameters:\n"
      "    edex: Optional EDEX file\n"
      "    cfg: Optional dataset .cfg file\n"
      "    profiles: Optional list of profile files, applied in order\n"
      "    sets: Optional list of ``key=value`` strings, as ``--set`` takes them; strings and enum names unquoted\n\n"
      "Returns:\n"
      "    dict: Keys and values in the order they apply, for the ``params`` argument of :class:`Odometry`, "
      ":class:`Slam` and :class:`Tracker`.\n\n"
      "Raises:\n"
      "    ValueError: If a file can't be read, a key is unknown, a value doesn't parse or a dataset file sets an "
      "output "
      "location.");

  m.def(
      "param_schema", []() -> nb::object { return nb::module_::import_("json").attr("loads")(GetParamSchema()); },
      "Describe every parameter.\n\n"
      "Returns a dict keyed by the full key, such as ``odometry.sof.num_desired_tracks``. Each entry has ``type`` "
      "(``bool``, ``int``, ``uint``, ``float``, ``enum``, ``string`` or ``int_list``), ``default``, ``tier`` "
      "(``public``, ``fine_tunable`` or ``developer``), ``dynamic`` (True if ``set_params`` can change it while the "
      "object runs) and ``doc``, and when they apply ``min``, ``max``, ``recommended``, ``values``, ``unit`` and "
      "``effect``.");

  m.def(
      "param_help", [](const std::string& subtree) { return GetParamHelp(subtree); }, nb::arg("subtree") = "",
      "Describe the parameters whose keys start with ``subtree``, as text for a ``--help-params`` option.");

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

  // Odometry class methods
  odom_cls
      .def(
          "__init__",
          [](Odometry* self, const Rig& rig, const std::optional<nb::dict>& params) {
            new (self) Odometry(rig, PyParams(params));
          },
          nb::arg("rig"), nb::arg("params") = nb::none(),
          "Construct odometry for a camera rig.\n\n"
          "``odometry.odometry_mode`` selects what data odometry expects: ``multicamera`` (default), ``inertial`` "
          "(stereo camera and the rig's IMU), ``rgbd`` (``odometry.rgbd_settings.depth_camera_id`` names the camera "
          "the depth image is aligned with), ``mono`` (camera 0 is tracked as the rig, so its rig_from_camera must "
          "be identity) or ``multisensor`` (needs a cuNLS build).\n\n"
          "Parameters:\n"
          "    rig: Camera rig configuration\n"
          "    params: Optional dict of parameter values, such as ``{'odometry.odometry_mode': 'inertial'}``; the "
          "others keep their defaults, see :func:`cuvslam.param_schema`. Keys of other components, such as "
          "``slam.*``, are checked and skipped. Unlike C++, Python turns ``odometry.enable_observations_export`` and "
          "``odometry.enable_landmarks_export`` on unless ``params`` turns them off.\n\n"
          "Raises:\n"
          "    ValueError: If the rig or a parameter is invalid.")
      .def(
          "track",
          [](Odometry& self, int64_t timestamp, const std::vector<nb::ndarray<nb::ro>>& images,
             const std::optional<std::vector<nb::ndarray<nb::ro>>>& masks = std::nullopt,
             const std::optional<std::vector<nb::ndarray<nb::ro>>>& depths = std::nullopt) -> PoseEstimate {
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
            return self.Track(image_set, mask_set, depth_set);
          },
          nb::arg("timestamp"), nb::arg("images"), nb::arg("masks") = nb::none(), nb::arg("depths") = nb::none(),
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
          "This is not the same as ``odometry.use_gpu`` - if odometry uses GPU for computations,\n"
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
          "    depths: Optional list of numpy arrays containing depth images\n\n"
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
          "Requires ``odometry.enable_observations_export``, on by default in Python.")
      .def(
          "get_last_landmarks", [](Odometry& self) -> std::vector<Landmark> { return self.GetLastLandmarks(); },
          "Get an array of landmarks from the last VO frame.\n\n"
          "Landmarks are 3D points in the rig frame of the last VO frame.\n"
          "Requires ``odometry.enable_landmarks_export``, on by default in Python.")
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
          "Requires ``odometry.enable_final_landmarks_export``.")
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
          "set_params", [](Odometry& self, const nb::dict& params) { SetParamsFromDict(self, params); },
          nb::arg("params"),
          "Change parameters while odometry runs.\n\n"
          "Only dynamic parameters can change, see :func:`cuvslam.param_schema`. Values apply key by key, in order, "
          "and the next unit of work reads them: the next :meth:`track` or bundle adjustment.\n\n"
          "Parameters:\n"
          "    params: Dict of ``odometry.*`` keys and their values\n\n"
          "Raises:\n"
          "    ValueError: At the first key that is unknown, belongs to another component, is set at start or has an "
          "invalid value. The keys before it stay applied, and the message names them.")
      .def(
          "get_params", [](const Odometry& self) { return ParamsToDict(self.GetParams()); },
          "Get the values of all ``odometry.*`` parameters, sorted by key.");

  // Slam class must be defined before its nested enums/classes are bound to it.
  auto slam_cls = nb::class_<Slam>(
      m, "Slam",
      "Builds and optimizes a reusable map from odometry results, including loop closure, map persistence, and "
      "relocalization.\n\n"
      "Use directly for manual orchestration, or access Tracker's instance through its `slam` property.\n\n"
      "`save_map`, `flush_map`, `localize_in_map` and `recognize_place_by_frame` return a request, which tells when "
      "SLAM has run it and what came of it. Unless ``slam.reproduce_mode`` is set, SLAM runs it on its own thread, "
      "and the request is done some time after the call returns.");

  nb::enum_<Slam::DataLayer>(slam_cls, "DataLayer", "Data layer for SLAM")
      .value("Landmarks", Slam::DataLayer::Landmarks, "Landmarks that are visible in the current frame")
      .value("Map", Slam::DataLayer::Map, "Landmarks of the map")
      .value("LoopClosure", Slam::DataLayer::LoopClosure,
             "Map's landmarks that are visible in the last loop closure event");
  // currently we don't expose EnableReadingData()/DisableReadingData() to python,
  // so we only need layer names for ReadLandmarks() binding
  // .value("PoseGraph", Slam::DataLayer::PoseGraph, "Pose Graph");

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
  "SLAM runs it on its own thread unless ``slam.reproduce_mode`` is set, in which case it is done when the call " \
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
      "Fits the place recognition vocabulary of one operating domain, for ``slam.vpr_options.vocabulary_path``, as a "
      "session fits its own, to images spread over recordings of the domain. Needs what ``slam.vpr_options.enabled`` "
      "needs.")
      .def(
          "__init__",
          [](VprVocabularyBuilder* self, const std::optional<nb::dict>& params) {
            new (self) VprVocabularyBuilder(ParamsFromDict(params));
          },
          nb::arg("params") = nb::none(),
          "Load the engine of ``slam.vpr_options.model_path``; sessions need an engine of the same network. "
          "``slam.vpr_options.vocabulary_size`` is the vocabulary's size, and "
          "``slam.vpr_options.min_training_keyframes`` and ``max_training_keyframes`` are counted in images; "
          "the other keys, ``slam.vpr_options.vocabulary_path`` among them, are checked and ignored. Raises ValueError "
          "if a parameter is invalid or the minimum is "
          "above the maximum, and RuntimeError if the engine cannot be loaded.")
      .def_prop_ro("capacity", &VprVocabularyBuilder::GetCapacity,
                   "Most images fitted to, ``slam.vpr_options.max_training_keyframes``; spread them out")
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
           "Raises ValueError with fewer than ``slam.vpr_options.min_training_keyframes`` images, and RuntimeError "
           "if `path` cannot "
           "be written.");

  // Slam class methods
  slam_cls
      .def(
          "__init__",
          [](Slam* self, const Rig& rig, const std::vector<uint8_t>& primary_cameras,
             const std::optional<nb::dict>& params) { new (self) Slam(rig, primary_cameras, PyParams(params)); },
          nb::arg("rig"), nb::arg("primary_cameras"), nb::arg("params") = nb::none(),
          "Construct SLAM for a camera rig.\n\n"
          "Parameters:\n"
          "    rig: Camera rig configuration\n"
          "    primary_cameras: Distinct, non-empty list of indices of rig cameras, each in 0..255\n"
          "    params: Optional dict of parameter values, such as ``{'slam.reproduce_mode': True}``; the others keep "
          "their defaults, see :func:`cuvslam.param_schema`. Keys of other components, such as ``odometry.*``, are "
          "checked and skipped. Unlike C++, Python turns ``slam.enable_reading_internals`` on unless ``params`` "
          "turns it off.\n"
          "Raises TypeError if an index is not an integer in 0..255, and ValueError if the rig,\n"
          "primary_cameras or a parameter are invalid.")
      .def(
          "set_params", [](Slam& self, const nb::dict& params) { SetParamsFromDict(self, params); }, nb::arg("params"),
          "Change parameters while SLAM runs. Only dynamic parameters can change; SLAM has none yet.\n\n"
          "Raises:\n"
          "    ValueError: At the first key that fails; the keys before it stay applied.")
      .def(
          "get_params", [](const Slam& self) { return ParamsToDict(self.GetParams()); },
          "Get the values of all ``slam.*`` parameters, sorted by key.")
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
          "Unless ``slam.reproduce_mode`` is set, the map is saved on the SLAM thread after this call returns.\n\n"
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
          "Unless ``slam.reproduce_mode`` is set, the map is written on the SLAM thread after this call returns.\n\n"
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
          "If ```slam.reproduce_mode``` is false, work is queued for the background slam thread, and the request "
          "is done when localization finishes. If ```slam.reproduce_mode``` is true, localization runs immediately "
          "before this call returns.\n"
          "Finds the rig pose in the saved map. If successful, replace current map with saved one.\n"
          "With guess_pose=None, it needs ``slam.vpr_options.enabled`` and a map saved with it.\n"
          "It fails if the map has more nodes than ``slam.max_pose_graph_nodes`` (0: no limit), and for the folder of "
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
          [](Tracker* self, const Rig& rig, Tracker::Mode mode, const std::optional<nb::dict>& params) {
            new (self) Tracker(rig, mode, PyParams(params));
          },
          nb::arg("rig"), nb::arg("mode"), nb::arg("params") = nb::none(),
          "Initialize the cuVSLAM system. Each ``odometry.odometry_mode`` has specific `rig` requirements, see "
          ":class:`Odometry`.\n\n"
          "`mode` picks whether SLAM runs and whether the bundle adjuster and SLAM get threads of their own: it sets "
          "``odometry.sba.async`` and ``slam.reproduce_mode``, so `params` need not and must not contradict it. In the "
          "SLAM modes the tracker also turns on ``odometry.enable_observations_export`` and "
          "``odometry.enable_landmarks_export``, which SLAM needs. ``slam.gt_align_mode`` requires standalone "
          "Odometry and Slam instances.\n\n"
          "Parameters:\n"
          "    rig: Camera rig configuration\n"
          "    mode: What to run, and whether to run it in the background, see :class:`cuvslam.Tracker.Mode`\n"
          "    params: Optional dict of parameter values for odometry and SLAM, such as "
          "``{'odometry.odometry_mode': 'inertial', 'slam.max_pose_graph_nodes': 500}``; ``slam.*`` keys are checked "
          "and skipped in the odometry-only modes. See :func:`cuvslam.resolve_params` and "
          ":func:`cuvslam.param_schema`. Unlike C++, Python turns ``odometry.enable_observations_export`` and "
          "``odometry.enable_landmarks_export`` on; ``params`` can turn them off only in the odometry-only modes, "
          "because SLAM reads them. Python also turns ``slam.enable_reading_internals`` on unless ``params`` turns it "
          "off."
          "\n\n"
          "Raises:\n"
          "    ValueError: If the rig or a parameter is invalid, or a parameter contradicts `mode`.")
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
          "This is not the same as ``odometry.use_gpu`` - if odometry uses GPU for computations,\n"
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
      .def(
          "set_params", [](Tracker& self, const nb::dict& params) { SetParamsFromDict(self, params); },
          nb::arg("params"),
          "Change parameters while the tracker runs.\n\n"
          "Sends ``odometry.*`` keys to the odometry and ``slam.*`` keys to SLAM, see :meth:`Odometry.set_params`. A "
          "``slam.*`` key is an error in the odometry-only modes.\n\n"
          "Raises:\n"
          "    ValueError: At the first key that fails; the keys before it stay applied.")
      .def(
          "get_params", [](const Tracker& self) { return ParamsToDict(self.GetParams()); },
          "Get the values of all odometry parameters, then those of SLAM when it is enabled.")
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
