"""Unit tests for core robot kinematic/dynamic specification dataclasses and MJCF export."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from diff_sysid.model import ArticulatedRobotSpec, LinkSpec, MjcfIntegrator, RobotPhysicalParams


def _wxyz_to_matrix(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _make_sample_two_link_spec() -> ArticulatedRobotSpec:
    # Include non-identity SO(3) parent_rot and rotated full inertia tensor with off-diagonals
    r0 = Rotation.from_euler("xyz", [0.35, -0.25, 0.50]).as_matrix()
    r_iner = Rotation.from_euler("xyz", [0.4, 0.2, -0.6]).as_matrix()
    I0 = r_iner @ np.diag([0.03, 0.05, 0.06]) @ r_iner.T
    I1 = r_iner.T @ np.diag([1e-11, 1.5e-11, 2e-11]) @ r_iner  # sub-1e-10 wrist scale

    links = [
        LinkSpec(
            name="link0",
            parent=-1,
            parent_offset=(0.0, 0.0, 1.0),
            joint_axis=(0.0, 2.0, 0.0),
            length=0.5,
            radius=0.00125,
            parent_rot=tuple(tuple(float(v) for v in row) for row in r0),
        ),
        LinkSpec(
            name="wrist_spherical",
            parent=0,
            parent_offset=(0.5, 0.0, 0.0),
            joint_axis=(0.0, 0.0, 3.0),
            length=0.0,  # Zero-length spherical wrist joint
            radius=1e-5,
        ),
    ]
    params = RobotPhysicalParams(
        mass=[2.2, 1e-6],  # Python list coercion + tiny mass
        com=[[0.25, 0.0, 0.0], [0.0, 0.0, 0.0]],
        inertia_com=np.stack([I0, I1], axis=0),
        damping=[0.35, 0.18],
        friction=[0.12, 0.07],
        armature=[0.015, 0.006],
    )
    return ArticulatedRobotSpec(name="sample_arm", links=links, true_params=params)


def test_kinematic_properties_caching_and_parameter_helpers() -> None:
    spec = _make_sample_two_link_spec()
    assert spec.dof == 2
    assert isinstance(spec.links, tuple)
    assert spec.parent_indices is spec.parent_indices  # cached O(1) read-only array
    assert not spec.joint_axes.flags.writeable
    assert np.array_equal(spec.parent_indices, np.array([-1, 0], dtype=np.int32))
    assert np.allclose(spec.joint_axes, np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    assert np.allclose(spec.tip_offset_last, np.array([0.0, 0.0, 0.0]))

    p_copy = spec.true_params.copy()
    assert p_copy == spec.true_params
    assert spec == ArticulatedRobotSpec(spec.name, spec.links, p_copy, spec.gravity, spec.friction_vel_eps)
    p_copy.mass[0] = 99.0
    assert p_copy != spec.true_params
    assert spec.true_params.mass[0] == 2.2
    assert spec.true_params.flat_identifiable_vector().shape == (12,)
    assert spec.true_params.flat_identifiable_vector(include_com=True, include_armature=True).shape == (20,)
    named = spec.true_params.named_parameters(["link0", "wrist"])
    assert named["link0.mass"] == 2.2
    assert named["wrist.damping"] == 0.18


def test_mjcf_export_preserves_so3_full_inertia_small_scales_and_zero_length() -> None:
    spec = _make_sample_two_link_spec()
    integrator: MjcfIntegrator = "RK4"
    xml = spec.to_mjcf(dt=1e-6, integrator=integrator, include_frictionloss=True)
    mjm = mujoco.MjModel.from_xml_string(xml)

    assert mjm.nq == 2 and mjm.nv == 2 and mjm.nu == 2
    assert np.isclose(mjm.opt.timestep, 1e-6, rtol=1e-12)
    assert np.allclose(mjm.body_mass[1:3], spec.true_params.mass, rtol=1e-12, atol=1e-18)
    assert np.allclose(mjm.body_ipos[1:3], spec.true_params.com, atol=1e-15)
    assert np.allclose(mjm.dof_damping, spec.true_params.damping, rtol=1e-12)
    assert np.allclose(mjm.dof_frictionloss, spec.true_params.friction, rtol=1e-12)
    assert np.allclose(mjm.dof_armature, spec.true_params.armature, rtol=1e-12)
    assert np.isclose(mjm.geom_size[0, 0], 0.00125, rtol=1e-12)
    assert np.isclose(mjm.geom_size[1, 0], 1e-5, rtol=1e-12)

    # Verify non-identity SO(3) body orientation and full 3x3 inertia with off-diagonals
    for i in range(2):
        R_mj = _wxyz_to_matrix(mjm.body_quat[i + 1])
        assert np.allclose(R_mj, spec.parent_rots[i], atol=1e-12)
        R_iq = _wxyz_to_matrix(mjm.body_iquat[i + 1])
        I_reconstructed = R_iq @ np.diag(mjm.body_inertia[i + 1]) @ R_iq.T
        assert np.allclose(I_reconstructed, spec.true_params.inertia_com[i], rtol=1e-11, atol=1e-22)

    # Verify include_frictionloss=False and balanceinertia=True when triangle inequality disabled
    xml_no_fric = spec.to_mjcf(include_frictionloss=False)
    mjm_nf = mujoco.MjModel.from_xml_string(xml_no_fric)
    assert np.all(mjm_nf.dof_frictionloss == 0.0)

    p_unbal = RobotPhysicalParams(
        mass=[1.0, 1.0],
        com=np.zeros((2, 3)),
        inertia_com=np.stack([np.diag([0.01, 0.01, 0.10]), np.diag([0.02, 0.02, 0.02])]),
        damping=[0.1, 0.1],
        friction=[0.0, 0.0],
        armature=[0.0, 0.0],
        enforce_triangle_inequality=False,
    )
    mjm_bal = mujoco.MjModel.from_xml_string(spec.to_mjcf(params=p_unbal, balanceinertia=True))
    assert mjm_bal.nq == 2

    # Sub-micrometer non-zero link length (1e-7 m) falls back to sphere without MuJoCo fromto failure
    tiny_spec = ArticulatedRobotSpec(
        "tiny_link_arm",
        [LinkSpec("l0", -1, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), length=1e-7)],
        RobotPhysicalParams([1.0], np.zeros((1, 3)), np.eye(3)[None] * 0.01, [0.0], [0.0], [0.0]),
    )
    assert mujoco.MjModel.from_xml_string(tiny_spec.to_mjcf()).nq == 1


def test_branching_tree_sites_and_input_validation_errors() -> None:
    # Branching Y-tree: root link0 -> children link1 and link2 (both parent=0)
    links_branch = [
        LinkSpec("base", -1, (0.0, 0.0, 0.5), (0.0, 0.0, 1.0), 0.2),
        LinkSpec("left_finger", 0, (0.2, 0.05, 0.0), (0.0, 1.0, 0.0), 0.15),
        LinkSpec("right_finger", 0, (0.2, -0.05, 0.0), (0.0, 1.0, 0.0), 0.15),
    ]
    p3 = RobotPhysicalParams(
        mass=[1.0, 0.3, 0.3],
        com=np.zeros((3, 3)),
        inertia_com=np.broadcast_to(np.eye(3) * 0.01, (3, 3, 3)),
        damping=[0.1, 0.05, 0.05],
        friction=[0.0, 0.0, 0.0],
        armature=[0.0, 0.0, 0.0],
    )
    branch_spec = ArticulatedRobotSpec("gripper_tree", links_branch, p3)
    assert np.array_equal(branch_spec.leaf_indices, np.array([1, 2], dtype=np.int32))
    with pytest.raises(ValueError, match="single-branch"):
        _ = branch_spec.tip_offset_last
    mjm_tree = mujoco.MjModel.from_xml_string(branch_spec.to_mjcf())
    assert mjm_tree.nsite == 2

    # Validation rejections across LinkSpec, RobotPhysicalParams, and ArticulatedRobotSpec
    with pytest.raises(ValueError, match="joint_axis"):
        LinkSpec("bad", -1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.5)
    with pytest.raises(ValueError, match="radius"):
        LinkSpec("bad", -1, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.5, radius=0.0)
    with pytest.raises(ValueError, match="SO\\(3\\)"):
        LinkSpec("bad", -1, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.5, parent_rot=((1, 0, 0), (0, 1, 0), (0, 0, -1)))
    with pytest.raises(ValueError, match="triangle inequality"):
        RobotPhysicalParams([1.0], np.zeros((1, 3)), np.diag([0.01, 0.01, 0.10])[None], [0.0], [0.0], [0.0])
    with pytest.raises(ValueError, match="symmetric"):
        bad_I = np.array([[[0.02, 0.005, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 0.02]]])
        RobotPhysicalParams([1.0], np.zeros((1, 3)), bad_I, [0.0], [0.0], [0.0])
    with pytest.raises(ValueError, match="unique names"):
        p3.named_parameters([])
    with pytest.raises(ValueError, match="unique names"):
        p3.named_parameters(["dup", "dup", "ok"])
    with pytest.raises(ValueError, match="at least one link"):
        ArticulatedRobotSpec("empty", [], p3)
    with pytest.raises(ValueError, match="topological"):
        ArticulatedRobotSpec(
            "bad_order",
            [LinkSpec("l0", 1, (0, 0, 0), (1, 0, 0), 0.2), LinkSpec("l1", -1, (0, 0, 0), (1, 0, 0), 0.2)],
            _make_sample_two_link_spec().true_params,
        )
    with pytest.raises(ValueError, match="must match"):
        ArticulatedRobotSpec("bad\x00name", _make_sample_two_link_spec().links, _make_sample_two_link_spec().true_params)
    with pytest.raises(ValueError, match="must match"):
        LinkSpec("trailing_newline\n", -1, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.5)
    with pytest.raises(ValueError, match="parent"):
        LinkSpec("bool_parent", False, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integrator"):
        _make_sample_two_link_spec().to_mjcf(integrator="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dt"):
        _make_sample_two_link_spec().to_mjcf(dt=0.0)
