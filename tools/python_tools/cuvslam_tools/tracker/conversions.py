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

"""Utility functions for converting between different data formats and types."""

from typing import Any, List, Mapping, Sequence, Union
import numpy as np
import argparse
from scipy.spatial.transform import Rotation
import cuvslam as vslam

# Values of odometry.sof.multicam_mode, odometry.odometry_mode and --loop_closure_mode the tools take.
MULTICAM_MODES = ('performance', 'precision', 'moderate')
ODOMETRY_MODES = ('mono', 'multicamera', 'inertial', 'rgbd', 'multisensor')
LOOP_CLOSURE_MODES = ('lsi', 'vpr')


def params_to_str(params: Mapping[str, Any], prefix: str = "  ") -> str:
    """Format parameter values one per line, as ``key: value``.

    Args:
        params: Parameter values, such as Tracker.get_params() returns
        prefix: String prefix for each line

    Returns:
        Formatted string of the parameter values
    """
    return "\n".join(f"{prefix}{key}: {value}" for key, value in params.items())


def str2bool(value: Union[str, bool]) -> bool:
    """Convert string to boolean.

    Args:
        value: String or boolean value to convert

    Returns:
        Boolean value

    Raises:
        ArgumentTypeError: If value cannot be converted to boolean
    """
    if isinstance(value, bool):
        return value
    if value.lower() in {"true", "1", "yes", "y"}:
        return True
    if value.lower() in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(
        "Boolean value expected (true/false, 1/0, yes/no, y/n)."
    )


def _parameter_value(value: str, values: Sequence[str], key: str) -> str:
    """Return the value of an enum parameter for a spelling in any case, such as RGBD for rgbd."""
    normalized = str(value).lower()
    if normalized not in values:
        raise ValueError(f"{key}: unknown value {value!r}; expected one of {', '.join(values)}")
    return normalized


def str2multicam_mode(value: str) -> str:
    """Convert a multicamera mode spelling to its odometry.sof.multicam_mode value."""
    return _parameter_value(value, MULTICAM_MODES, 'odometry.sof.multicam_mode')


def str2odometry_mode(value: str) -> str:
    """Convert an odometry mode spelling to its odometry.odometry_mode value."""
    return _parameter_value(value, ODOMETRY_MODES, 'odometry.odometry_mode')


def str2loop_closure_mode(value: str) -> str:
    """Convert a loop closure mode spelling to its --loop_closure_mode value."""
    return _parameter_value(value, LOOP_CLOSURE_MODES, '--loop_closure_mode')


def to_distortion_model(distortion: str) -> vslam.Distortion.Model:
    """Convert string to distortion model enum."""
    distortion = distortion.lower()
    if distortion == 'pinhole':
        return vslam.Distortion.Model.Pinhole
    if distortion == 'fisheye':
        return vslam.Distortion.Model.Fisheye
    if distortion == 'brown':
        return vslam.Distortion.Model.Brown
    if distortion == 'brown5k':
        return vslam.Distortion.Model.Brown
    if distortion == 'polynomial':
        return vslam.Distortion.Model.Polynomial
    raise ValueError(f"Unknown distortion model: {distortion}")


def rotation_matrix_to_quat(rotation: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to quaternion."""
    return Rotation.from_matrix(rotation).as_quat()


def rotation_quat_to_matrix(rotation: np.ndarray) -> np.ndarray:
    """Convert quaternion to rotation matrix."""
    return Rotation.from_quat(rotation).as_matrix()


def pose_to_transform(pose: vslam.Pose) -> np.ndarray:
    """Convert pose to transformation matrix."""
    rotation = rotation_quat_to_matrix(pose.rotation)
    translation = pose.translation.reshape(3, 1)
    transform = np.vstack((np.column_stack((rotation, translation)), [0, 0, 0, 1]))
    return transform

def transform_to_pose(
    transform_3x4: List[List[float]],
    opengl_to_opencv: bool = True
) -> vslam.Pose:
    """Convert transformation matrix to pose."""
    transform = np.array(transform_3x4)
    if transform.shape != (3, 4) and transform.shape != (4, 4):
        raise ValueError(f"Transform should be 3x4 or 4x4, got {transform.shape}")

    if opengl_to_opencv:
        transform = opengl_to_opencv_transform(transform)

    return vslam.Pose(
        rotation=rotation_matrix_to_quat(transform[:3, :3]),
        translation=transform[:3, 3]
    )


# Coordinate system conversions
def opengl_to_opencv_transform(transform_matrix: np.ndarray) -> np.ndarray:
    """Convert transformation matrix from OpenGL to OpenCV coordinates.

    Args:
        transform_matrix: 3x4 or 4x4 transformation matrix in OpenGL coordinates

    Returns:
        Transformed matrix in OpenCV coordinates
    """
    conversion = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ])

    transform_4x4 = (
        np.vstack([transform_matrix, [0, 0, 0, 1]])
        if transform_matrix.shape == (3, 4)
        else transform_matrix
    )

    result = conversion @ transform_4x4 @ np.linalg.inv(conversion)
    return result[:3, :] if transform_matrix.shape == (3, 4) else result


def opencv_to_opengl_transform(transform_matrix: np.ndarray) -> np.ndarray:
    """Convert transformation matrix from OpenCV to OpenGL coordinates."""
    # The conversion is symmetric, so we can reuse the same function
    return opengl_to_opencv_transform(transform_matrix)


def pose_opengl_to_opencv(pose: vslam.Pose) -> vslam.Pose:
    """Convert pose from OpenGL to OpenCV coordinates."""
    rotation_matrix = rotation_quat_to_matrix(pose.rotation)
    transform_3x4 = np.hstack([rotation_matrix, pose.translation.reshape(3, 1)])
    result_3x4 = opengl_to_opencv_transform(transform_3x4)

    return vslam.Pose(
        rotation=rotation_matrix_to_quat(result_3x4[:3, :3]),
        translation=result_3x4[:3, 3]
    )


def pose_opencv_to_opengl(pose: vslam.Pose) -> vslam.Pose:
    """Convert pose from OpenCV to OpenGL coordinates."""
    rotation_matrix = rotation_quat_to_matrix(pose.rotation)
    transform_3x4 = np.hstack([rotation_matrix, pose.translation.reshape(3, 1)])
    result_3x4 = opencv_to_opengl_transform(transform_3x4)

    return vslam.Pose(
        rotation=rotation_matrix_to_quat(result_3x4[:3, :3]),
        translation=result_3x4[:3, 3]
    )
