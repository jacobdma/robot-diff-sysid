"""Unit tests for PhysicalParameterMap exact roundtrip, SPD realizability, and autograd."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch

from diff_sysid.model import (
    ParameterMaskConfig,
    PhysicalParameterMap,
    make_three_link_spatial_arm,
    make_two_link_arm,
)


@pytest.mark.parametrize("diag_only", [True, False])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_parameter_map_exact_init_roundtrip_and_extreme_spd_invariants(
    diag_only: bool, dtype: torch.dtype
) -> None:
    spec = make_three_link_spatial_arm()
    init_p = spec.true_params.copy()
    if not diag_only:
        R = Rotation.from_euler("xyz", [0.3, -0.4, 0.5]).as_matrix()
        init_p.inertia_com[0] = R @ init_p.inertia_com[0] @ R.T
        init_p.validate()

    cfg = ParameterMaskConfig(diagonal_inertia_only=diag_only, learn_com=True, learn_armature=True)
    pmap = PhysicalParameterMap(init_p, config=cfg, dtype=dtype)

    rtol = 1e-12 if dtype == torch.float64 else 1e-5
    p0 = pmap.to_numpy_params()
    assert np.allclose(p0.mass, init_p.mass, rtol=rtol)
    assert np.allclose(p0.com, init_p.com, rtol=rtol, atol=1e-7)
    assert np.allclose(p0.inertia_com, init_p.inertia_com, rtol=rtol, atol=1e-7)
    assert np.allclose(p0.damping, init_p.damping, rtol=rtol)
    assert np.allclose(p0.friction, init_p.friction, rtol=rtol)
    assert np.allclose(p0.armature, init_p.armature, rtol=rtol)

    rng = np.random.default_rng(88)
    n_free = pmap.num_trainable_scalars
    for _ in range(40):
        vec = rng.normal(0.0, 12.0, size=n_free)
        pmap.set_flat_unconstrained(vec)
        assert np.allclose(pmap.get_flat_unconstrained(), vec, rtol=1e-6 if dtype == torch.float32 else 1e-14)
        p = pmap.to_numpy_params()  # validates positivity, symmetry, SPD, and triangle inequality
        eigs = np.linalg.eigvalsh(p.inertia_com)
        assert np.all(p.mass > 0.0) and np.all(eigs > 0.0)
        assert np.all(eigs[:, 0] + eigs[:, 1] >= eigs[:, 2] - 1e-12)

    # Verify clamp_unconstrained_ bounds all trainable softplus parameters and leaves linear ones untouched
    com_before = pmap.phi_com.detach().clone()
    off_before = pmap.phi_sigma_offdiag.detach().clone()
    pmap.clamp_unconstrained_(lo=-4.0, hi=4.0)
    for p in (pmap.phi_mass, pmap.phi_damping, pmap.phi_friction, pmap.phi_armature, pmap.phi_sigma_diag):
        assert float(p.detach().abs().max().item()) <= 4.0
    assert torch.equal(pmap.phi_com.detach(), com_before)
    assert torch.equal(pmap.phi_sigma_offdiag.detach(), off_before)


@pytest.mark.parametrize("diag_only", [True, False])
def test_parameter_map_autograd_gradcheck_and_mask_guards(diag_only: bool) -> None:
    spec = make_two_link_arm()
    cfg = ParameterMaskConfig(diagonal_inertia_only=diag_only, learn_com=True, learn_armature=True)
    pmap = PhysicalParameterMap(spec.true_params, config=cfg, dtype=torch.float64)

    def decode_sum(*tensors):
        names = ["phi_mass", "phi_damping", "phi_friction", "phi_armature", "phi_com", "phi_sigma_diag"]
        if not diag_only:
            names.append("phi_sigma_offdiag")
        out = torch.func.functional_call(pmap, dict(zip(names, tensors, strict=True)), ())
        return sum((v**2).sum() for v in out.values())

    rng_t = torch.Generator().manual_seed(19)
    inputs = [
        torch.randn(pmap.phi_mass.shape, dtype=torch.float64, generator=rng_t, requires_grad=True),
        torch.randn(pmap.phi_damping.shape, dtype=torch.float64, generator=rng_t, requires_grad=True),
        torch.randn(pmap.phi_friction.shape, dtype=torch.float64, generator=rng_t, requires_grad=True),
        torch.randn(pmap.phi_armature.shape, dtype=torch.float64, generator=rng_t, requires_grad=True),
        torch.randn(pmap.phi_com.shape, dtype=torch.float64, generator=rng_t, requires_grad=True),
        torch.randn(pmap.phi_sigma_diag.shape, dtype=torch.float64, generator=rng_t, requires_grad=True),
    ]
    if not diag_only:
        inputs.append(
            torch.randn(pmap.phi_sigma_offdiag.shape, dtype=torch.float64, generator=rng_t, requires_grad=True)
        )
    assert torch.autograd.gradcheck(decode_sum, tuple(inputs), eps=1e-6, atol=1e-6)

    # All-frozen configuration + zero damping preservation + dtype conversion safety
    p_zero = spec.true_params.copy()
    p_zero.damping[:] = 0.0
    frozen_cfg = ParameterMaskConfig(
        learn_mass=False, learn_inertia=False, learn_damping=False, learn_friction=False
    )
    pmap_frozen = PhysicalParameterMap(p_zero, config=frozen_cfg)
    assert pmap_frozen.num_trainable_scalars == 0
    assert pmap_frozen.get_flat_unconstrained().shape == (0,)
    pmap_frozen.set_flat_unconstrained([])
    assert np.all(pmap_frozen.to_numpy_params().damping == 0.0)
    p_before_cast = pmap.to_numpy_params()
    p_after_cast = pmap.float().to_numpy_params()
    assert p_after_cast.dof == 2
    assert np.allclose(p_after_cast.mass, p_before_cast.mass, rtol=1e-5, atol=1e-7)
    assert np.allclose(p_after_cast.inertia_com, p_before_cast.inertia_com, rtol=1e-5, atol=1e-7)
    assert np.allclose(p_after_cast.damping, p_before_cast.damping, rtol=1e-5, atol=1e-7)
    with pytest.raises(ValueError, match="only supports"):
        pmap.half()

    # Off-diagonal inertia rejected when diagonal_inertia_only=True & learn_inertia=True, preserved when fixed
    p_off = spec.true_params.copy()
    R = Rotation.from_euler("xyz", [0.4, 0.2, -0.3]).as_matrix()
    p_off.inertia_com[0] = R @ np.diag([0.02, 0.04, 0.05]) @ R.T
    with pytest.raises(ValueError, match="non-zero off-diagonals"):
        PhysicalParameterMap(p_off, config=ParameterMaskConfig(diagonal_inertia_only=True, learn_inertia=True))
    pmap_fixed_I = PhysicalParameterMap(
        p_off, config=ParameterMaskConfig(diagonal_inertia_only=True, learn_inertia=False)
    )
    assert np.allclose(pmap_fixed_I.to_numpy_params().inertia_com, p_off.inertia_com, atol=1e-14)

    # Input validation rejections
    pmap_check = PhysicalParameterMap(spec.true_params)
    n_sc = pmap_check.num_trainable_scalars
    with pytest.raises(ValueError, match="1D of length"):
        pmap_check.set_flat_unconstrained(np.zeros(n_sc + 1))
    with pytest.raises(ValueError, match="booleans"):
        pmap_check.set_flat_unconstrained([True] * n_sc)
    with pytest.raises(ValueError, match="real numbers"):
        pmap_check.set_flat_unconstrained(bytearray(n_sc))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        bad = np.zeros(n_sc)
        bad[0] = np.nan
        pmap_check.set_flat_unconstrained(bad)
    with pytest.raises(ValueError, match="lo < hi"):
        pmap_check.clamp_unconstrained_(lo=2.0, hi=1.0)
    with pytest.raises(ValueError, match="real number"):
        pmap_check.clamp_unconstrained_(lo="a", hi="b")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="real number"):
        pmap_check.clamp_unconstrained_(lo=1 + 0j, hi=2 + 0j)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="real"):
        PhysicalParameterMap(spec.true_params, mass_min=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="real"):
        PhysicalParameterMap(spec.true_params, mass_min=np.complex128(1e-6 + 5j))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ParameterMaskConfig"):
        PhysicalParameterMap(spec.true_params, config="invalid")  # type: ignore[arg-type]


def test_parameter_map_edge_cases_and_atomic_overflow_guards() -> None:
    spec = make_two_link_arm()

    # 1. Planar/thin-body inertia (I_1 + I_2 == I_3) & tiny frozen mass work when frozen, rejected when learned
    p_thin = spec.true_params.copy()
    p_thin.inertia_com[0] = np.diag([0.01, 0.01, 0.02])
    p_thin.mass[0] = 1e-6
    p_thin.validate(check_triangle_inequality=True)
    pmap_frozen = PhysicalParameterMap(
        p_thin, config=ParameterMaskConfig(learn_mass=False, learn_inertia=False)
    )
    out_frozen = pmap_frozen.to_numpy_params()
    assert np.allclose(out_frozen.mass, p_thin.mass, atol=1e-15)
    assert np.allclose(out_frozen.inertia_com, p_thin.inertia_com, atol=1e-15)
    # .float() preserves frozen mass without eps_f32 shift
    out_frozen_f32 = pmap_frozen.float().to_numpy_params()
    assert np.allclose(out_frozen_f32.mass, p_thin.mass, rtol=1e-6)
    with pytest.raises(ValueError, match="covariance margin"):
        PhysicalParameterMap(p_thin, config=ParameterMaskConfig(learn_mass=False, learn_inertia=True))

    # 2. float32 mass rounding to effective mass_min is rejected (no silent dead scale_mass == 0)
    p_tiny_m = spec.true_params.copy()
    eff_m_f32 = float(torch.finfo(torch.float32).eps) * 64.0
    p_tiny_m.mass[0] = eff_m_f32 + 1e-13
    with pytest.raises(ValueError, match="effective mass_min"):
        PhysicalParameterMap(p_tiny_m, dtype=torch.float32)

    # 3. Large diagonal inertia with tiny relative off-diagonal roundoff is accepted for diagonal_inertia_only
    p_big_I = spec.true_params.copy()
    p_big_I.inertia_com[0] = np.diag([100.0, 120.0, 140.0]) + np.array(
        [[0.0, 1e-14, 0.0], [1e-14, 0.0, -1e-14], [0.0, -1e-14, 0.0]]
    )
    pmap_big_I = PhysicalParameterMap(
        p_big_I, config=ParameterMaskConfig(diagonal_inertia_only=True, learn_inertia=True)
    )
    assert np.allclose(pmap_big_I.to_numpy_params().inertia_com, p_big_I.inertia_com, rtol=1e-12, atol=1e-12)

    # 4. phi_sigma_offdiag is scale-preconditioned (invariant to uniform inertia rescaling)
    p_rot_small = spec.true_params.copy()
    R = Rotation.from_euler("xyz", [0.3, -0.4, 0.5]).as_matrix()
    p_rot_small.inertia_com[0] = R @ np.diag([0.02, 0.04, 0.05]) @ R.T
    p_rot_large = p_rot_small.copy()
    p_rot_large.inertia_com *= 1e4
    pmap_s = PhysicalParameterMap(p_rot_small, config=ParameterMaskConfig(diagonal_inertia_only=False))
    pmap_l = PhysicalParameterMap(p_rot_large, config=ParameterMaskConfig(diagonal_inertia_only=False))
    assert np.allclose(
        pmap_s.phi_sigma_offdiag.detach().numpy(),
        pmap_l.phi_sigma_offdiag.detach().numpy(),
        rtol=1e-5,
    )

    # 5. set_flat_unconstrained accepts torch.Tensor(requires_grad=True) and atomically rejects decode overflow
    pmap_f32 = PhysicalParameterMap(
        spec.true_params, config=ParameterMaskConfig(diagonal_inertia_only=False), dtype=torch.float32
    )
    n_f32 = pmap_f32.num_trainable_scalars
    t_in = torch.full((n_f32,), 0.25, dtype=torch.float32, requires_grad=True)
    pmap_f32.set_flat_unconstrained(t_in)
    before_vec = pmap_f32.get_flat_unconstrained().copy()
    assert np.allclose(before_vec, 0.25, atol=1e-6)

    overflow_vec = before_vec.copy()
    overflow_vec[-1] = 1e22  # finite in float32, but (scale_sigma_offdiag * phi)^2 overflows to inf/NaN
    with pytest.raises(ValueError, match="overflows decoded physical parameters"):
        pmap_f32.set_flat_unconstrained(overflow_vec)
    assert np.array_equal(pmap_f32.get_flat_unconstrained(), before_vec)

    # 6. Zero-initialized learnable dissipation starts strictly inside (-8, 0) with non-vanishing gradient
    p_zd = spec.true_params.copy()
    p_zd.damping[:] = 0.0
    pmap_zd = PhysicalParameterMap(p_zd, config=ParameterMaskConfig(learn_damping=True))
    assert float(pmap_zd.phi_damping.detach().min().item()) > -8.0
    loss = pmap_zd()["damping"].sum()
    loss.backward()
    assert pmap_zd.phi_damping.grad is not None
    assert float(pmap_zd.phi_damping.grad.abs().min().item()) > 1e-6
