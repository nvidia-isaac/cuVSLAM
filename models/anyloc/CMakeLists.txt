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

# anyloc_engine_builder, and the engine build_anyloc_engine.sh makes with it, see README.md; paths come from
# cmake/AnyLocModel.cmake.

get_filename_component(_tensorrt_library_dir "${TensorRT_nvinfer_LIBRARY}" DIRECTORY)
setup_app(MODULE_NAME anyloc_engine_builder
          SOURCES build_engine.cpp
          LIBRARIES TensorRT::nvonnxparser TensorRT::nvinfer CUDA::cudart_static cnpy::cnpy gflags::gflags)
# DT_RPATH, unlike DT_RUNPATH, also covers the cuBLAS and cuDNN that libnvinfer_plugin loads.
set_target_properties(anyloc_engine_builder PROPERTIES
    BUILD_RPATH "${_tensorrt_library_dir};${CUDAToolkit_LIBRARY_DIR}")
target_link_options(anyloc_engine_builder PRIVATE LINKER:--disable-new-dtags)

if(CUVSLAM_ANYLOC_ENGINE)
    set(_reference_image ${CMAKE_SOURCE_DIR}/test_data/sof/left.png)
    # anyloc/ is the script's work folder: a rerun reuses its downloads and venv.
    add_custom_command(
        OUTPUT ${CUVSLAM_ANYLOC_ENGINE} ${CUVSLAM_ANYLOC_ONNX} ${CUVSLAM_ANYLOC_REFERENCE_INPUT}
               ${CUVSLAM_ANYLOC_REFERENCE_OUTPUT}
        COMMAND ${CMAKE_COMMAND} -E env ANYLOC_LAYER=${CUVSLAM_ANYLOC_LAYER}
                ANYLOC_INPUT_SIZE=${CUVSLAM_ANYLOC_INPUT_SIZE} ANYLOC_REFERENCE_IMAGE=${_reference_image}
                ${CMAKE_CURRENT_SOURCE_DIR}/build_anyloc_engine.sh $<TARGET_FILE:anyloc_engine_builder>
                ${CUVSLAM_ANYLOC_ENGINE} ${CMAKE_BINARY_DIR}/anyloc
        DEPENDS build_anyloc_engine.sh requirements.txt anyloc_export/__init__.py anyloc_export/export_dinov2_onnx.py
                anyloc_export/dinov2_value_facet.py anyloc_engine_builder ${_reference_image}
        COMMENT "AnyLoc: exporting the model and building the TensorRT engine ${CUVSLAM_ANYLOC_ENGINE}"
        VERBATIM
    )
    add_custom_target(anyloc_engine ALL DEPENDS ${CUVSLAM_ANYLOC_ENGINE})

    # Required here: only the script's venv has torch and onnx, and its work folder the DINOv2 source.
    add_test(NAME anyloc_export_python_test
        COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}:${CMAKE_BINARY_DIR}/anyloc/dinov2
                PYTHONDONTWRITEBYTECODE=1 XFORMERS_DISABLED=1 CUVSLAM_ANYLOC_EXPORT_TESTS=required
                ${CMAKE_BINARY_DIR}/anyloc/venv/bin/python -m unittest discover -v -s ${CMAKE_CURRENT_SOURCE_DIR}/test
    )
endif()
