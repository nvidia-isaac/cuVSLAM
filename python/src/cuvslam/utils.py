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

"""
Python helpers for cuVSLAM tools and scripts.

``add_param_arguments`` and ``params_from_args`` give a tool the parameter options every cuVSLAM tool shares:
``--profile FILE``, ``--set key=value`` and ``--help-params``. Their result is the ``params`` argument of
:class:`cuvslam.Odometry`, :class:`cuvslam.Slam` and :class:`cuvslam.Tracker`.
"""

import argparse
import sys
from typing import Optional

from ._cuvslam import param_help, resolve_params


def add_param_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the parameter options of cuVSLAM tools to ``parser``.

    The options are ``--profile FILE`` (repeatable, applied in order), ``--set key=value`` (repeatable, applied after
    the profiles) and ``--help-params [SUBTREE]``, which lists the parameters. Read them with :func:`params_from_args`.
    """
    group = parser.add_argument_group("cuVSLAM parameters")
    group.add_argument("--profile", action="append", default=[], metavar="FILE",
                       help="JSON profile of parameter values, flat or nested; repeatable, applied in order")
    group.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="Parameter value, such as odometry.sof.num_desired_tracks=600; repeatable, applied after "
                       "the profiles")
    group.add_argument("--help-params", nargs="?", const="", default=None, metavar="SUBTREE",
                       help="List the parameters, or those whose keys start with SUBTREE, and exit")


def params_from_args(args: argparse.Namespace, edex: Optional[str] = None, cfg: Optional[str] = None) -> dict:
    """Resolve the parameter values of the options :func:`add_param_arguments` added.

    For ``--help-params`` it prints the parameters and exits.

    Parameters:
        args: The parsed arguments
        edex: Optional EDEX file, whose header's ``"params"`` object applies first
        cfg: Optional dataset .cfg file, whose top-level ``"params"`` object applies next

    Returns:
        dict: Keys and values for the ``params`` argument of :class:`cuvslam.Odometry`, :class:`cuvslam.Slam` and
        :class:`cuvslam.Tracker`.

    Raises:
        ValueError: If a file can't be read, a key is unknown or a value doesn't parse.
    """
    if args.help_params is not None:
        print(param_help(args.help_params))
        sys.exit(0)
    return resolve_params(edex=edex, cfg=cfg, profiles=args.profile, sets=args.set)
