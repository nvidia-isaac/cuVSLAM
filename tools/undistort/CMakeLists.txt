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

set(MODULE_NAME "undistort")

find_package(OpenCV REQUIRED)

set(INC_DIRS
    ${OpenCV_INCLUDE_DIRS}
)

set(LIBS
    camera
    edex
    common
    log
    jsoncpp::jsoncpp
    params
    ${OpenCV_LIBS}
)

set(SRCS
    main.cpp
)

setup_app(MODULE_NAME ${MODULE_NAME}
          INCLUDE_DIRS ${INC_DIRS}
          LIBRARIES ${LIBS}
          HEADERS ${HEADERS}
          SOURCES ${SRCS})
