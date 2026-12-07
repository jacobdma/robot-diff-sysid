"""Articulated robot model specifications and benchmark presets."""

from .presets import corrupt_parameters, make_three_link_spatial_arm, make_two_link_arm
from .robot_spec import ArticulatedRobotSpec, LinkSpec, MjcfIntegrator, RobotPhysicalParams

__all__ = [
    "ArticulatedRobotSpec",
    "LinkSpec",
    "MjcfIntegrator",
    "RobotPhysicalParams",
    "corrupt_parameters",
    "make_three_link_spatial_arm",
    "make_two_link_arm",
]
