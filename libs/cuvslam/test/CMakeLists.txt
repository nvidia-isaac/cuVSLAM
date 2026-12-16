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

# Tests of the public cuVSLAM API. They link the library the same way a user application would.

set(SOURCES
    image_format_test.cpp
    mask_test.cpp
    pose_test.cpp
    settings_test.cpp
    tracker_test.cpp
    )

set(LIBS
    cuvslam
    )

setup_test_project(
    MODULE_NAME "cuvslam"
    SOURCES ${SOURCES}
    LIBRARIES ${LIBS}
    )

if(USE_TENSORRT AND CUVSLAM_BUILD_SHARED_LIB)
    # Only VPR AnyLoc needs TensorRT, which it loads at run time
    add_test(NAME cuvslam_does_not_link_tensorrt
        COMMAND ${CMAKE_COMMAND} -DOBJDUMP=${CMAKE_OBJDUMP} -DLIBRARY=$<TARGET_FILE:cuvslam>
                -DTENSORRT_LIBRARY_DIR=${_tensorrt_library_dir}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_tensorrt_link.cmake)
endif()
