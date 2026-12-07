"""Unit tests for canonical 2-DOF & 3-DOF robot presets and parameter corruption."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from diff_sysid.model import (
    RobotPhysicalParams,
    corrupt_parameters,
    make_three_link_spatial_arm,
    make_two_link_arm,
)
from diff_sysid.model.presets import _cylinder_inertia


@pytest.mark.parametrize("factory,expected_dof", [(make_two_link_arm, 2), (make_three_link_spatial_arm, 3)])
def test_presets_compile_and_step_in_mujoco(factory, expected_dof: int) -> None:
    spec = factory()
    assert spec.dof == expected_dof
    assert np.array_equal(spec.parent_indices, np.arange(-1, expected_dof - 1, dtype=np.int32))

    mjm = mujoco.MjModel.from_xml_string(spec.to_mjcf())
    mjd = mujoco.MjData(mjm)
    mujoco.mj_step(mjm, mjd)
    assert mjm.nq == expected_dof and np.all(np.isfinite(mjd.qacc))
    assert np.allclose(mjm.body_mass[1:], spec.true_params.mass, rtol=1e-12)


@pytest.mark.parametrize("factory", [make_two_link_arm, make_three_link_spatial_arm])
def test_corrupt_parameters_determinism_immutability_and_validation(factory) -> None:
    spec = factory()
    n = spec.dof
    orig = spec.true_params.copy()
    orig_inertia_ref = spec.true_params.inertia_com

    p1 = corrupt_parameters(spec.true_params, seed=7)
    p2 = corrupt_parameters(spec.true_params, seed=7)
    p3 = corrupt_parameters(spec.true_params, seed=8)
    p_gen = corrupt_parameters(spec.true_params, seed=np.random.default_rng(7))
    p_none = corrupt_parameters(spec.true_params, seed=None)

    # Full input immutability, including preserving inertia_com array identity
    assert spec.true_params == orig
    assert spec.true_params.inertia_com is orig_inertia_ref

    # Determinism across all fields and Generator parity
    assert p1 == p2
    assert p1 == p_gen
    assert not np.allclose(p1.inertia_com, p3.inertia_com)
    assert not np.allclose(p1.mass, orig.mass)
    assert p_none.dof == n

    # Custom scales including explicit inertia_scales and zero dissipation scales
    p_custom = corrupt_parameters(
        spec.true_params,
        mass_scales=np.full(n, 1.25),
        inertia_scales=np.full(n, 0.80),
        damping_scales=np.zeros(n),
        friction_scales=np.zeros(n),
    )
    assert np.allclose(p_custom.mass, orig.mass * 1.25)
    assert np.allclose(p_custom.inertia_com, orig.inertia_com * 0.80)
    assert np.all(p_custom.damping == 0.0) and np.all(p_custom.friction == 0.0)

    # Reject wrong lengths, 2D arrays, non-finite values, booleans/strings, and invalid signs
    with pytest.raises(ValueError, match="mass_scales"):
        corrupt_parameters(spec.true_params, mass_scales=[1.2])
    with pytest.raises(ValueError, match="mass_scales"):
        corrupt_parameters(spec.true_params, mass_scales=np.ones((1, n)))
    with pytest.raises(ValueError, match="finite"):
        corrupt_parameters(spec.true_params, mass_scales=[float("nan")] * n)
    with pytest.raises(ValueError, match="finite"):
        corrupt_parameters(spec.true_params, damping_scales=[float("inf")] * n)
    with pytest.raises(ValueError, match="numeric"):
        corrupt_parameters(spec.true_params, mass_scales=[True] * n)
    with pytest.raises(ValueError, match="numeric"):
        corrupt_parameters(spec.true_params, mass_scales=[True, *([1.0] * (n - 1))])
    with pytest.raises(ValueError, match="numeric"):
        corrupt_parameters(spec.true_params, mass_scales=["1.0"] * n)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strictly positive"):
        corrupt_parameters(spec.true_params, mass_scales=[0.0] * n)
    with pytest.raises(ValueError, match="strictly positive"):
        corrupt_parameters(spec.true_params, inertia_scales=[-1.0] * n)
    with pytest.raises(ValueError, match="non-negative"):
        corrupt_parameters(spec.true_params, damping_scales=[-0.1] * n)
    with pytest.raises(ValueError, match="non-negative"):
        corrupt_parameters(spec.true_params, friction_scales=[-0.1] * n)


def test_corrupt_parameters_unbalanced_inertia_and_cycle_wraparound() -> None:
    # Respects enforce_triangle_inequality=False without raising or mutating input
    p_unbal = RobotPhysicalParams(
        mass=np.ones(5),
        com=np.zeros((5, 3)),
        inertia_com=np.broadcast_to(np.diag([0.01, 0.01, 0.10]), (5, 3, 3)).copy(),
        damping=np.full(5, 0.2),
        friction=np.full(5, 0.1),
        armature=np.zeros(5),
        enforce_triangle_inequality=False,
    )
    orig_ref = p_unbal.inertia_com
    p_corrupt = corrupt_parameters(p_unbal, seed=11)
    assert p_unbal.inertia_com is orig_ref
    assert p_corrupt.enforce_triangle_inequality is False
    # Verify defaults_cycle wrap-around at index 4 (matches index 0)
    assert np.isclose(p_corrupt.mass[4], p_unbal.mass[4] * 1.65)
    assert np.isclose(p_corrupt.damping[4], p_unbal.damping[4] * 0.35)
    assert np.isclose(p_corrupt.friction[4], p_unbal.friction[4] * 2.25)


def test_cylinder_inertia_axes_and_validation() -> None:
    ix = _cylinder_inertia(2.0, 0.5, 0.04, axis="x")
    iy = _cylinder_inertia(2.0, 0.5, 0.04, axis="y")
    iz = _cylinder_inertia(2.0, 0.5, 0.04, axis="z")
    assert np.isclose(ix[0, 0], iy[1, 1]) and np.isclose(ix[0, 0], iz[2, 2])
    assert np.isclose(ix[1, 1], iz[0, 0]) and np.isclose(iz[0, 0], iz[1, 1])

    with pytest.raises(ValueError, match="finite"):
        _cylinder_inertia(float("nan"), 0.4, 0.03)
    with pytest.raises(ValueError, match="finite"):
        _cylinder_inertia(True, 0.4, 0.03)
    with pytest.raises(ValueError, match="overflowed or underflowed"):
        _cylinder_inertia(1.0, 1.0, 1e200)
    with pytest.raises(ValueError, match="overflowed or underflowed"):
        _cylinder_inertia(1e-200, 0.0, 1e-100)
    with pytest.raises(ValueError, match="axis"):
        _cylinder_inertia(1.0, 0.4, 0.03, axis="w")  # type: ignore[arg-type]
