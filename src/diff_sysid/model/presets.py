"""Canonical benchmark robot specifications and parameter perturbation utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal
import numpy as np

from .robot_spec import ArticulatedRobotSpec, LinkSpec, RobotPhysicalParams


def _cylinder_inertia(
    mass: float, length: float, radius: float, axis: Literal["x", "y", "z"] = "x"
) -> np.ndarray:
    """Principal 3x3 inertia tensor about CoM for a uniform cylinder aligned along the given axis."""
    if (
        any(isinstance(v, (bool, np.bool_)) for v in (mass, length, radius))
        or not (np.isfinite(mass) and np.isfinite(length) and np.isfinite(radius))
        or mass <= 0.0
        or length < 0.0
        or radius <= 0.0
    ):
        raise ValueError("Cylinder inertia requires finite mass > 0, length >= 0, and radius > 0")
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")
    m, l, r = float(mass), float(length), float(radius)
    i_axial = 0.5 * m * (r * r)
    i_trans = (1.0 / 12.0) * m * (3.0 * (r * r) + (l * l))
    if not (np.isfinite(i_axial) and np.isfinite(i_trans)) or i_axial <= 0.0 or i_trans <= 0.0:
        raise ValueError("Cylinder inertia overflowed or underflowed to non-finite or non-positive values")
    if axis == "x":
        diag = [i_axial, i_trans, i_trans]
    elif axis == "y":
        diag = [i_trans, i_axial, i_trans]
    else:
        diag = [i_trans, i_trans, i_axial]
    return np.diag(diag).astype(np.float64)


def make_two_link_arm() -> ArticulatedRobotSpec:
    """Create canonical 2-DOF vertical-plane robotic arm (shoulder + elbow pitch around +Y).

    Moves in the X-Z vertical plane under gravity g = (0, 0, -9.81) m/s^2 so link masses,
    in-plane rotational inertias, viscous damping, and Coulomb friction are observable.
    """
    l1, r1, m1 = 0.45, 0.04, 2.40
    l2, r2, m2 = 0.38, 0.032, 1.55

    links = (
        LinkSpec(
            name="upper_arm",
            parent=-1,
            parent_offset=(0.0, 0.0, 1.05),
            joint_axis=(0.0, 1.0, 0.0),
            length=l1,
            radius=r1,
            tip_offset=(l1, 0.0, 0.0),
        ),
        LinkSpec(
            name="forearm",
            parent=0,
            parent_offset=(l1, 0.0, 0.0),
            joint_axis=(0.0, 1.0, 0.0),
            length=l2,
            radius=r2,
            tip_offset=(l2, 0.0, 0.0),
        ),
    )
    params = RobotPhysicalParams(
        mass=np.array([m1, m2], dtype=np.float64),
        com=np.array([[0.52 * l1, 0.0, 0.0], [0.48 * l2, 0.0, 0.0]], dtype=np.float64),
        inertia_com=np.stack(
            [_cylinder_inertia(m1, l1, r1, axis="x") * 1.12, _cylinder_inertia(m2, l2, r2, axis="x") * 1.08],
            axis=0,
        ),
        damping=np.array([0.38, 0.22], dtype=np.float64),
        friction=np.array([0.18, 0.11], dtype=np.float64),
        armature=np.array([0.015, 0.008], dtype=np.float64),
    )
    return ArticulatedRobotSpec(
        name="two_link_vertical_arm",
        links=links,
        true_params=params,
        gravity=(0.0, 0.0, -9.81),
        friction_vel_eps=0.008,
    )


def make_three_link_spatial_arm() -> ArticulatedRobotSpec:
    """Create 3-DOF 3D spatial manipulator (shoulder X-roll + upper-arm Y-pitch + forearm Y-pitch)."""
    l1, r1, m1 = 0.28, 0.045, 1.95
    l2, r2, m2 = 0.42, 0.038, 2.10
    l3, r3, m3 = 0.35, 0.030, 1.25

    links = (
        LinkSpec(
            name="shoulder_roll",
            parent=-1,
            parent_offset=(0.0, 0.0, 1.15),
            joint_axis=(1.0, 0.0, 0.0),
            length=l1,
            radius=r1,
            tip_offset=(0.0, 0.0, -l1),
        ),
        LinkSpec(
            name="upper_arm_pitch",
            parent=0,
            parent_offset=(0.0, 0.0, -l1),
            joint_axis=(0.0, 1.0, 0.0),
            length=l2,
            radius=r2,
            tip_offset=(l2, 0.0, 0.0),
        ),
        LinkSpec(
            name="forearm_pitch",
            parent=1,
            parent_offset=(l2, 0.0, 0.0),
            joint_axis=(0.0, 1.0, 0.0),
            length=l3,
            radius=r3,
            tip_offset=(l3, 0.0, 0.0),
        ),
    )
    i1_z = _cylinder_inertia(m1, l1, r1, axis="z") + np.diag([0.008, 0.008, 0.004])
    params = RobotPhysicalParams(
        mass=np.array([m1, m2, m3], dtype=np.float64),
        com=np.array([[0.0, 0.0, -0.52 * l1], [0.50 * l2, 0.0, 0.0], [0.47 * l3, 0.0, 0.0]], dtype=np.float64),
        inertia_com=np.stack(
            [i1_z, _cylinder_inertia(m2, l2, r2, axis="x") * 1.15, _cylinder_inertia(m3, l3, r3, axis="x") * 1.10],
            axis=0,
        ),
        damping=np.array([0.32, 0.42, 0.19], dtype=np.float64),
        friction=np.array([0.15, 0.20, 0.09], dtype=np.float64),
        armature=np.array([0.020, 0.014, 0.007], dtype=np.float64),
    )
    return ArticulatedRobotSpec(
        name="three_link_spatial_arm",
        links=links,
        true_params=params,
        gravity=(0.0, 0.0, -9.81),
        friction_vel_eps=0.008,
    )


def _coerce_scales(
    scales: Sequence[float] | np.ndarray | None,
    defaults_cycle: tuple[float, ...],
    n: int,
    name: str,
    strictly_positive: bool,
) -> np.ndarray:
    if scales is None:
        return np.array([defaults_cycle[i % len(defaults_cycle)] for i in range(n)], dtype=np.float64)
    if isinstance(scales, (str, bytes)):
        raise ValueError(f"{name} must contain real numeric entries, got {type(scales).__name__}")
    if not isinstance(scales, np.ndarray) and isinstance(scales, Sequence):
        if any(isinstance(x, (bool, np.bool_)) for x in scales):
            raise ValueError(f"{name} must contain real numeric entries, not booleans")
    raw = np.asarray(scales)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must contain real numeric entries, got dtype {raw.dtype}")
    arr = raw.astype(np.float64, copy=False)
    if arr.shape != (n,):
        raise ValueError(f"{name} must be a 1D sequence of length {n}, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} entries must be finite")
    if strictly_positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} entries must be strictly positive (> 0)")
    if not strictly_positive and np.any(arr < 0.0):
        raise ValueError(f"{name} entries must be non-negative (>= 0)")
    return arr


def corrupt_parameters(
    true_params: RobotPhysicalParams,
    mass_scales: Sequence[float] | np.ndarray | None = None,
    inertia_scales: Sequence[float] | np.ndarray | None = None,
    damping_scales: Sequence[float] | np.ndarray | None = None,
    friction_scales: Sequence[float] | np.ndarray | None = None,
    seed: int | np.random.Generator | None = 42,
) -> RobotPhysicalParams:
    """Produce a validated, miscalibrated initial parameter guess for system identification."""
    p = true_params.copy()
    rng = np.random.default_rng(seed)
    n = p.dof

    m_sc = _coerce_scales(mass_scales, (1.65, 0.55, 1.45, 0.65), n, "mass_scales", strictly_positive=True)
    if inertia_scales is None:
        i_sc = m_sc * rng.uniform(0.85, 1.15, size=n)
    else:
        i_sc = _coerce_scales(inertia_scales, (1.0,), n, "inertia_scales", strictly_positive=True)
    b_sc = _coerce_scales(damping_scales, (0.35, 2.10, 0.45, 1.85), n, "damping_scales", strictly_positive=False)
    f_sc = _coerce_scales(friction_scales, (2.25, 0.30, 1.90, 0.40), n, "friction_scales", strictly_positive=False)

    p.mass = p.mass * m_sc
    p.inertia_com = p.inertia_com * i_sc[:, None, None]
    p.damping = p.damping * b_sc
    p.friction = p.friction * f_sc
    p.validate(check_triangle_inequality=p.enforce_triangle_inequality)
    return p
