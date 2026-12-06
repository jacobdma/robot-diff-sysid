"""Core articulated rigid-body robot specifications and MuJoCo MJCF XML exporter."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Literal
import xml.etree.ElementTree as ET
import numpy as np

MjcfIntegrator = Literal["Euler", "RK4", "implicit", "implicitfast"]
_VALID_MJCF_INTEGRATORS: frozenset[str] = frozenset({"Euler", "RK4", "implicit", "implicitfast"})
_SAFE_IDENT_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_-]*\Z")


def _validate_identifier(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not _SAFE_IDENT_RE.match(value):
        raise ValueError(f"{field_name} must match {_SAFE_IDENT_RE.pattern!r}, got {value!r}")


def _readonly_array(data: object, dtype: type) -> np.ndarray:
    out = np.array(data, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out


def _fmt_vec(v: np.ndarray | tuple[float, ...]) -> str:
    return " ".join(f"{float(x):.16g}" for x in v)


@dataclass(frozen=True)
class LinkSpec:
    """Kinematic and geometric definition of a single revolute-jointed rigid link."""

    name: str
    parent: int
    parent_offset: tuple[float, float, float]
    joint_axis: tuple[float, float, float]
    length: float
    radius: float = 0.035
    parent_rot: tuple[tuple[float, float, float], ...] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    tip_offset: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        _validate_identifier(self.name, "LinkSpec.name")
        if isinstance(self.parent, bool) or not isinstance(self.parent, (int, np.integer)) or int(self.parent) < -1:
            raise ValueError(f"LinkSpec.parent must be an integer >= -1, got {self.parent!r}")

        off = np.asarray(self.parent_offset, dtype=np.float64)
        if off.shape != (3,) or not np.all(np.isfinite(off)):
            raise ValueError("LinkSpec.parent_offset must be a finite 3-vector")

        axis = np.asarray(self.joint_axis, dtype=np.float64)
        if axis.shape != (3,) or not np.all(np.isfinite(axis)) or np.linalg.norm(axis) <= 1e-12:
            raise ValueError("LinkSpec.joint_axis must be a finite non-zero 3-vector")

        if isinstance(self.length, bool) or not np.isfinite(self.length) or self.length < 0.0:
            raise ValueError(f"LinkSpec.length must be finite and >= 0, got {self.length!r}")
        if isinstance(self.radius, bool) or not np.isfinite(self.radius) or self.radius <= 0.0:
            raise ValueError(f"LinkSpec.radius must be finite and > 0, got {self.radius!r}")

        R = np.asarray(self.parent_rot, dtype=np.float64)
        if (
            R.shape != (3, 3)
            or not np.all(np.isfinite(R))
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(R), 1.0, atol=1e-6)
        ):
            raise ValueError("LinkSpec.parent_rot must be a valid 3x3 proper rotation in SO(3)")

        object.__setattr__(self, "parent", int(self.parent))
        object.__setattr__(self, "parent_offset", (float(off[0]), float(off[1]), float(off[2])))
        object.__setattr__(self, "joint_axis", (float(axis[0]), float(axis[1]), float(axis[2])))
        object.__setattr__(self, "length", float(self.length))
        object.__setattr__(self, "radius", float(self.radius))
        object.__setattr__(
            self, "parent_rot", tuple(tuple(float(R[r, c]) for c in range(3)) for r in range(3))
        )
        if self.tip_offset is not None:
            tip = np.asarray(self.tip_offset, dtype=np.float64)
            if tip.shape != (3,) or not np.all(np.isfinite(tip)):
                raise ValueError("LinkSpec.tip_offset must be a finite 3-vector when provided")
            object.__setattr__(self, "tip_offset", (float(tip[0]), float(tip[1]), float(tip[2])))


@dataclass(eq=False)
class RobotPhysicalParams:
    """Physical parameters theta of an N-DOF articulated robot (masses, CoMs, SPD inertias, dissipation)."""

    mass: np.ndarray
    com: np.ndarray
    inertia_com: np.ndarray
    damping: np.ndarray
    friction: np.ndarray
    armature: np.ndarray
    enforce_triangle_inequality: bool = True

    def __post_init__(self) -> None:
        self.mass = np.array(self.mass, dtype=np.float64, copy=True)
        self.com = np.array(self.com, dtype=np.float64, copy=True)
        self.inertia_com = np.array(self.inertia_com, dtype=np.float64, copy=True)
        self.damping = np.array(self.damping, dtype=np.float64, copy=True)
        self.friction = np.array(self.friction, dtype=np.float64, copy=True)
        self.armature = np.array(self.armature, dtype=np.float64, copy=True)
        self.validate(check_triangle_inequality=self.enforce_triangle_inequality)

    def validate(self, check_triangle_inequality: bool = True) -> None:
        """Validate parameter shapes, finiteness, positivity, symmetry, and inertia realizability."""
        if self.mass.ndim != 1 or self.mass.shape[0] < 1:
            raise ValueError(f"mass must have shape (N,) with N >= 1, got {self.mass.shape}")
        n = self.mass.shape[0]
        expected = [
            ("com", self.com, (n, 3)),
            ("inertia_com", self.inertia_com, (n, 3, 3)),
            ("damping", self.damping, (n,)),
            ("friction", self.friction, (n,)),
            ("armature", self.armature, (n,)),
        ]
        for name, arr, shp in expected:
            if arr.shape != shp or not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must be finite with shape {shp}, got {arr.shape}")
        if not np.all(np.isfinite(self.mass)) or np.any(self.mass <= 0.0):
            raise ValueError("mass must be finite and strictly positive")
        if np.any(self.damping < 0.0) or np.any(self.friction < 0.0) or np.any(self.armature < 0.0):
            raise ValueError("damping, friction, and armature must be >= 0")

        I_t = np.swapaxes(self.inertia_com, -1, -2)
        if not np.allclose(self.inertia_com, I_t, atol=1e-8, rtol=1e-6):
            raise ValueError("inertia_com must be symmetric for every link")
        self.inertia_com = 0.5 * (self.inertia_com + I_t)

        eigs = np.linalg.eigvalsh(self.inertia_com)
        if np.any(eigs <= 0.0):
            raise ValueError("inertia_com must be strictly positive-definite")
        if check_triangle_inequality and np.any(eigs[:, 0] + eigs[:, 1] < eigs[:, 2] - 1e-12):
            raise ValueError("inertia_com violates rigid-body triangle inequality (I_1 + I_2 >= I_3)")

    @property
    def dof(self) -> int:
        return int(self.mass.shape[0])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RobotPhysicalParams):
            return NotImplemented
        return (
            self.enforce_triangle_inequality == other.enforce_triangle_inequality
            and np.array_equal(self.mass, other.mass)
            and np.array_equal(self.com, other.com)
            and np.array_equal(self.inertia_com, other.inertia_com)
            and np.array_equal(self.damping, other.damping)
            and np.array_equal(self.friction, other.friction)
            and np.array_equal(self.armature, other.armature)
        )

    def copy(self) -> RobotPhysicalParams:
        return RobotPhysicalParams(
            mass=self.mass.copy(),
            com=self.com.copy(),
            inertia_com=self.inertia_com.copy(),
            damping=self.damping.copy(),
            friction=self.friction.copy(),
            armature=self.armature.copy(),
            enforce_triangle_inequality=self.enforce_triangle_inequality,
        )

    def flat_identifiable_vector(
        self, include_com: bool = False, include_armature: bool = False
    ) -> np.ndarray:
        parts = [
            self.mass.reshape(-1),
            np.diagonal(self.inertia_com, axis1=1, axis2=2).reshape(-1),
            self.damping.reshape(-1),
            self.friction.reshape(-1),
        ]
        if include_com:
            parts.append(self.com.reshape(-1))
        if include_armature:
            parts.append(self.armature.reshape(-1))
        return np.concatenate(parts, axis=0)

    def named_parameters(self, link_names: list[str] | tuple[str, ...] | None = None) -> dict[str, float]:
        n = self.dof
        if link_names is None:
            names: tuple[str, ...] = tuple(f"link{i}" for i in range(n))
        elif len(link_names) != n or len(set(link_names)) != n:
            raise ValueError(f"link_names must contain {n} unique names, got {link_names!r}")
        else:
            names = tuple(link_names)

        out: dict[str, float] = {}
        for i, nm in enumerate(names):
            _validate_identifier(nm, "link_names entry")
            out[f"{nm}.mass"] = float(self.mass[i])
            out[f"{nm}.Ixx"] = float(self.inertia_com[i, 0, 0])
            out[f"{nm}.Iyy"] = float(self.inertia_com[i, 1, 1])
            out[f"{nm}.Izz"] = float(self.inertia_com[i, 2, 2])
            out[f"{nm}.damping"] = float(self.damping[i])
            out[f"{nm}.friction"] = float(self.friction[i])
        return out


@dataclass(eq=False)
class ArticulatedRobotSpec:
    """Complete kinematic tree + reference ground-truth physical parameters."""

    name: str
    links: tuple[LinkSpec, ...] | list[LinkSpec]
    true_params: RobotPhysicalParams
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    friction_vel_eps: float = 0.008

    _parent_indices: np.ndarray = field(init=False, repr=False)
    _parent_offsets: np.ndarray = field(init=False, repr=False)
    _parent_rots: np.ndarray = field(init=False, repr=False)
    _joint_axes: np.ndarray = field(init=False, repr=False)
    _tip_offsets: np.ndarray = field(init=False, repr=False)
    _leaf_indices: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _validate_identifier(self.name, "ArticulatedRobotSpec.name")
        self.links = tuple(self.links)
        n = len(self.links)
        if n < 1:
            raise ValueError("ArticulatedRobotSpec.links must contain at least one link")
        if self.true_params.dof != n:
            raise ValueError(f"true_params has dof={self.true_params.dof}, expected {n}")

        names_seen: set[str] = set()
        parents_set: set[int] = set()
        for i, lnk in enumerate(self.links):
            if lnk.name in names_seen:
                raise ValueError(f"Duplicate link name: {lnk.name!r}")
            if not (-1 <= lnk.parent < i):
                raise ValueError(f"Link {i} ({lnk.name!r}) parent={lnk.parent} violates topological order (-1 <= parent < {i})")
            names_seen.add(lnk.name)
            if lnk.parent >= 0:
                parents_set.add(lnk.parent)

        g = np.asarray(self.gravity, dtype=np.float64)
        if g.shape != (3,) or not np.all(np.isfinite(g)):
            raise ValueError("gravity must be a finite 3-vector")
        self.gravity = (float(g[0]), float(g[1]), float(g[2]))
        if isinstance(self.friction_vel_eps, bool) or not np.isfinite(self.friction_vel_eps) or self.friction_vel_eps <= 0.0:
            raise ValueError(f"friction_vel_eps must be finite and > 0, got {self.friction_vel_eps!r}")
        self.friction_vel_eps = float(self.friction_vel_eps)

        self._parent_indices = _readonly_array([lnk.parent for lnk in self.links], np.int32)
        self._parent_offsets = _readonly_array([lnk.parent_offset for lnk in self.links], np.float64)
        self._parent_rots = _readonly_array([lnk.parent_rot for lnk in self.links], np.float64)
        raw_axes = np.array([lnk.joint_axis for lnk in self.links], dtype=np.float64)
        self._joint_axes = _readonly_array(raw_axes / np.linalg.norm(raw_axes, axis=1, keepdims=True), np.float64)
        tips = [lnk.tip_offset if lnk.tip_offset is not None else (lnk.length, 0.0, 0.0) for lnk in self.links]
        self._tip_offsets = _readonly_array(tips, np.float64)
        self._leaf_indices = _readonly_array([i for i in range(n) if i not in parents_set], np.int32)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ArticulatedRobotSpec):
            return NotImplemented
        return (
            self.name == other.name
            and self.links == other.links
            and self.true_params == other.true_params
            and self.gravity == other.gravity
            and self.friction_vel_eps == other.friction_vel_eps
        )

    @property
    def dof(self) -> int:
        return len(self.links)

    @property
    def parent_indices(self) -> np.ndarray:
        return self._parent_indices

    @property
    def parent_offsets(self) -> np.ndarray:
        return self._parent_offsets

    @property
    def parent_rots(self) -> np.ndarray:
        return self._parent_rots

    @property
    def joint_axes(self) -> np.ndarray:
        return self._joint_axes

    @property
    def tip_offsets(self) -> np.ndarray:
        return self._tip_offsets

    @property
    def leaf_indices(self) -> np.ndarray:
        return self._leaf_indices

    @property
    def tip_offset_last(self) -> np.ndarray:
        if self._leaf_indices.shape[0] != 1:
            raise ValueError("tip_offset_last requires a single-branch chain; use tip_offsets / leaf_indices")
        return self._tip_offsets[int(self._leaf_indices[0])]

    def to_mjcf(
        self,
        params: RobotPhysicalParams | None = None,
        dt: float = 0.002,
        integrator: MjcfIntegrator = "RK4",
        include_frictionloss: bool = True,
        balanceinertia: bool = False,
    ) -> str:
        """Export exact matching MuJoCo XML (MJCF) with full IEEE-754 float64 precision."""
        if isinstance(dt, bool) or not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be finite and > 0, got {dt!r}")
        if integrator not in _VALID_MJCF_INTEGRATORS:
            raise ValueError(f"integrator must be one of {sorted(_VALID_MJCF_INTEGRATORS)}, got {integrator!r}")
        p = params if params is not None else self.true_params
        if p.dof != self.dof:
            raise ValueError(f"params has dof={p.dof}, expected {self.dof}")
        p.validate(check_triangle_inequality=not balanceinertia)

        mujoco_el = ET.Element("mujoco", model=self.name)
        ET.SubElement(
            mujoco_el, "compiler", angle="radian", coordinate="local",
            inertiafromgeom="false", balanceinertia="true" if balanceinertia else "false",
        )
        ET.SubElement(mujoco_el, "option", timestep=f"{dt:.16g}", gravity=_fmt_vec(self.gravity), integrator=integrator)
        ET.SubElement(ET.SubElement(mujoco_el, "default"), "geom", contype="0", conaffinity="0", rgba="0.25 0.55 0.85 1")

        worldbody = ET.SubElement(mujoco_el, "worldbody")
        body_elements: dict[int, ET.Element] = {-1: worldbody}
        leaf_set = set(int(idx) for idx in self._leaf_indices)
        multi_leaf = len(leaf_set) > 1

        for i, lnk in enumerate(self.links):
            R = self._parent_rots[i]
            xyaxes = _fmt_vec([R[0, 0], R[1, 0], R[2, 0], R[0, 1], R[1, 1], R[2, 1]])
            body_el = ET.SubElement(body_elements[lnk.parent], "body", name=lnk.name, pos=_fmt_vec(self._parent_offsets[i]), xyaxes=xyaxes)

            I = p.inertia_com[i]
            fullinertia = _fmt_vec([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])
            ET.SubElement(body_el, "inertial", pos=_fmt_vec(p.com[i]), mass=f"{p.mass[i]:.16g}", fullinertia=fullinertia)

            fric_val = float(p.friction[i]) if include_frictionloss else 0.0
            ET.SubElement(
                body_el, "joint", name=f"joint_{lnk.name}", type="hinge", pos="0 0 0",
                axis=_fmt_vec(self._joint_axes[i]), damping=f"{p.damping[i]:.16g}",
                frictionloss=f"{fric_val:.16g}", armature=f"{p.armature[i]:.16g}",
            )

            tip = self._tip_offsets[i]
            if float(np.linalg.norm(tip)) > 1e-6:
                ET.SubElement(body_el, "geom", name=f"geom_{lnk.name}", type="capsule", fromto=f"0 0 0 {_fmt_vec(tip)}", size=f"{lnk.radius:.16g}")
            else:
                ET.SubElement(body_el, "geom", name=f"geom_{lnk.name}", type="sphere", pos="0 0 0", size=f"{lnk.radius:.16g}")

            if i in leaf_set:
                site_name = f"ee_site_{lnk.name}" if multi_leaf else "ee_site"
                ET.SubElement(body_el, "site", name=site_name, pos=_fmt_vec(tip), size="0.02")
            body_elements[i] = body_el

        actuator_el = ET.SubElement(mujoco_el, "actuator")
        for lnk in self.links:
            ET.SubElement(actuator_el, "motor", name=f"act_{lnk.name}", joint=f"joint_{lnk.name}", gear="1")

        ET.indent(mujoco_el, space="  ")
        return ET.tostring(mujoco_el, encoding="unicode") + "\n"
