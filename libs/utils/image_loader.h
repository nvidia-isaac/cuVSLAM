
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

#include <memory>

#include "common/image_matrix.h"
#include "params/field.h"

namespace cuvslam::utils {

// How the loaders read images. Process-wide: a tool sets them once, before it loads any image.
struct ImageLoadOptions {
  bool cache_uncompressed = false;   // cache decoded PNG images next to them
  double depth_scale_factor = 1000;  // a 16-bit PNG depth value divided by this is meters
};

inline constexpr params::FieldInfo kImageLoadOptionsFields[] = {
    params::Field<&ImageLoadOptions::cache_uncompressed>("cache_uncompressed")
        .Doc("Cache decoded PNG images next to them."),
    params::Field<&ImageLoadOptions::depth_scale_factor>("depth_scale_factor")
        .Range(1e-6, 1e12)
        .Doc("A 16-bit PNG depth value divided by this is meters."),
};
static_assert(params::FieldCount<ImageLoadOptions>() == std::size(kImageLoadOptionsFields));

void SetImageLoadOptions(const ImageLoadOptions& options);

class ImageLoaderT {
public:
  ImageLoaderT();
  ~ImageLoaderT();

  bool load(const std::string& filename);

  const ImageMatrix<uint8_t>& getImage() const;

private:
  struct Impl;
  const std::unique_ptr<Impl> impl_;
};

class DepthLoader {
public:
  DepthLoader();
  DepthLoader(const char* filePath);
  ~DepthLoader();

  void load(const char* filePath);

  const ImageMatrix<float>& getImage() const;

private:
  struct Impl;
  const std::unique_ptr<Impl> impl_;
};

}  // namespace cuvslam::utils
