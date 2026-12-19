# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA software released under the NVIDIA Community License is intended to be used to enable
# the further development of AI and robotics technologies. Such software has been designed, tested,
# and optimized for use with NVIDIA hardware, and this License grants permission to use the software
# solely with such hardware.
# Subject to the terms of this License, NVIDIA confirms that you are free to commercially use,
# modify, and distribute the software with NVIDIA hardware. NVIDIA does not claim ownership of any
# outputs generated using the software or derivative works thereof. Any code contributions that you
# share with NVIDIA are licensed to NVIDIA as feedback under this License and may be incorporated
# in future releases without notice or attribution.
# By using, reproducing, modifying, distributing, performing, or displaying any portion or element
# of the software or derivative works thereof, you agree to be bound by this License.

set(FETCHCONTENT_FULLY_DISCONNECTED ON CACHE BOOL "" FORCE)

set(FETCHCONTENT_SOURCE_DIR_EIGEN ${CMAKE_SOURCE_DIR}/ext_src/eigen CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_GOOGLETEST ${CMAKE_SOURCE_DIR}/ext_src/googletest CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_LIBJPEG ${CMAKE_SOURCE_DIR}/ext_src/libjpeg CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_JSONCPP ${CMAKE_SOURCE_DIR}/ext_src/jsoncpp CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_SPDLOG ${CMAKE_SOURCE_DIR}/ext_src/spdlog CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_ZLIB ${CMAKE_SOURCE_DIR}/ext_src/zlib CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_LIBPNG ${CMAKE_SOURCE_DIR}/ext_src/libpng CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_CNPY ${CMAKE_SOURCE_DIR}/ext_src/cnpy CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_CIRCULARBUFFER ${CMAKE_SOURCE_DIR}/ext_src/circularbuffer CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_DENSE_HASH_MAP ${CMAKE_SOURCE_DIR}/ext_src/dense_hash_map CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_YAML-CPP ${CMAKE_SOURCE_DIR}/ext_src/yaml-cpp CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_LMDB ${CMAKE_SOURCE_DIR}/ext_src/lmdb CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_NVTX ${CMAKE_SOURCE_DIR}/ext_src/nvtx CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_RERUN_SDK ${CMAKE_SOURCE_DIR}/ext_src/rerun_sdk CACHE PATH "" FORCE)
