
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

set(HEADERS
    )

# Source files
set(SOURCES
    async_slam_concurrency_test.cpp
    attached_map_test.cpp
    lcs_vpr_test.cpp
    localize_in_map_test.cpp
    lsi_grid_test.cpp
    map_append_test.cpp
    pgo_test.cpp
    p3p_test.cpp
    pnp_ransac_test.cpp
    rigid_transform_3d_test.cpp
    slam_test.cpp
    tail_test.cpp
    thread_safe_queue_test.cpp
    vpr_test.cpp
    )

set(LIBS
    slam
    sof
    pnp
    camera
    cuvslam_math
    profiler
    )

if(USE_CUDA)
    set(LIBS ${LIBS} cuda_modules)
endif()

if(USE_RERUN)
    set(LIBS ${LIBS} visualizer)
endif()

if(USE_TENSORRT)
    set(LIBS ${LIBS} TensorRT::nvinfer cnpy::cnpy)
endif()

setup_test_project(
    MODULE_NAME ${MODULE_NAME}
    HEADERS ${HEADERS}
    SOURCES ${SOURCES}
    LIBRARIES ${LIBS}
    )

if(CUVSLAM_ANYLOC_ENGINE)
    # AnyLoc tests check the built engine against its reference arrays
    target_compile_definitions(${MODULE_NAME}_test PRIVATE
        CUVSLAM_ANYLOC_ENGINE_PATH="${CUVSLAM_ANYLOC_ENGINE}"
        CUVSLAM_ANYLOC_REFERENCE_INPUT="${CUVSLAM_ANYLOC_REFERENCE_INPUT}"
        CUVSLAM_ANYLOC_REFERENCE_OUTPUT="${CUVSLAM_ANYLOC_REFERENCE_OUTPUT}"
        )
    add_dependencies(${MODULE_NAME}_test anyloc_engine)
endif()

if(USE_TENSORRT)
    # Links no TensorRT, so LoadTensorRt() has to find it; an empty libnvinfer stands in for a missing one
    setup_test_project(
        MODULE_NAME tensorrt_loader
        SOURCES tensorrt_loader_test.cpp
        LIBRARIES slam
        )
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/no_tensorrt/libnvinfer.so.${TensorRT_VERSION_MAJOR} "")
    target_compile_definitions(tensorrt_loader_test PRIVATE
        CUVSLAM_NO_TENSORRT_DIR="${CMAKE_CURRENT_BINARY_DIR}/no_tensorrt"
        )
endif()
