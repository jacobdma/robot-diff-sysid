"""Scale-preconditioned differentiable parameterizations guaranteeing physical realizability."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .robot_spec import RobotPhysicalParams

_LN2 = float(np.log(2.0))
_ZERO_INIT_PHI = -5.0


def _check_finite_real(val: float, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {type(val).__name__}")
    fval = float(val)
    if not np.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val}")
    return fval


def _check_positive_real(val: float, name: str) -> float:
    fval = _check_finite_real(val, name)
    if fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val}")
    return fval


@dataclass(frozen=True)
class ParameterMaskConfig:
    """Controls which physical parameter groups are optimized vs held fixed at nominal."""

    learn_mass: bool = True
    learn_inertia: bool = True
    learn_damping: bool = True
    learn_friction: bool = True
    learn_com: bool = False
    learn_armature: bool = False
    diagonal_inertia_only: bool = True

    def __post_init__(self) -> None:
        for fname in (
            "learn_mass", "learn_inertia", "learn_damping", "learn_friction",
            "learn_com", "learn_armature", "diagonal_inertia_only",
        ):
            if not isinstance(getattr(self, fname), bool):
                raise TypeError(f"ParameterMaskConfig.{fname} must be bool")


class PhysicalParameterMap(nn.Module):
    """Bijective, scale-preconditioned map from unconstrained `phi` to valid robot parameters.

    Parameterizes strictly positive quantities as `y = y_min + s * softplus(phi)` with
    `s = (y_init - y_min) / ln(2)` so all active positive parameters start at `phi = 0` with
    unit-order relative sensitivity regardless of physical units (zero-initialized learnable
    non-negative parameters start at `phi = -5` with scale `zero_init_scale` so they remain
    strictly inside the default `[-8, 8]` clamp window with non-vanishing gradient). Rotational
    inertias use the second-moment covariance `Sigma = L L^T + eps I_3 > 0`
    (`I_CoM = tr(Sigma) I_3 - Sigma`), guaranteeing symmetry, positive principal moments, and
    rigid-body triangle inequalities (`I_1 + I_2 > I_3`).
    """

    def __init__(
        self,
        init_params: RobotPhysicalParams,
        config: ParameterMaskConfig | None = None,
        mass_min: float = 1e-6,
        inertia_eig_min: float = 1e-9,
        zero_init_scale: float = 1e-3,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if not isinstance(init_params, RobotPhysicalParams):
            raise TypeError(f"init_params must be RobotPhysicalParams, got {type(init_params).__name__}")
        if config is not None and not isinstance(config, ParameterMaskConfig):
            raise TypeError(f"config must be ParameterMaskConfig or None, got {type(config).__name__}")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f"dtype must be torch.float32 or torch.float64, got {dtype}")

        m_min_in = _check_positive_real(mass_min, "mass_min")
        i_min_in = _check_positive_real(inertia_eig_min, "inertia_eig_min")
        z_scale = _check_positive_real(zero_init_scale, "zero_init_scale")

        init_params.validate(check_triangle_inequality=True)
        eps_dtype = float(torch.finfo(dtype).eps)
        self.cfg = config if config is not None else ParameterMaskConfig()
        self.n_links = init_params.dof
        self._mass_min_in = m_min_in
        self._inertia_eig_min_in = i_min_in
        self.mass_min = max(m_min_in, eps_dtype * 64.0)
        self.inertia_eig_min = max(i_min_in, eps_dtype * 64.0)

        self.register_buffer("_eye3", torch.eye(3, dtype=dtype, device=device).unsqueeze(0))

        mass_t = torch.as_tensor(init_params.mass, dtype=dtype, device=device)
        self.register_buffer("_fixed_mass", mass_t.clone())
        self._use_fixed_mass = not self.cfg.learn_mass
        if self.cfg.learn_mass:
            mass_margin = mass_t - self.mass_min
            if bool(torch.any(mass_margin <= 0.0).item()):
                raise ValueError(
                    f"init_params.mass must strictly exceed effective mass_min ({self.mass_min:.3e}) in {dtype}"
                )
            self.register_buffer("scale_mass", mass_margin / _LN2)
        else:
            self.register_buffer("scale_mass", torch.zeros_like(mass_t))
        self.phi_mass = nn.Parameter(torch.zeros_like(mass_t), requires_grad=self.cfg.learn_mass)

        self.phi_damping = self._init_nonneg_param(
            init_params.damping, "scale_damping", self.cfg.learn_damping, z_scale, dtype, device
        )
        self.phi_friction = self._init_nonneg_param(
            init_params.friction, "scale_friction", self.cfg.learn_friction, z_scale, dtype, device
        )
        self.phi_armature = self._init_nonneg_param(
            init_params.armature, "scale_armature", self.cfg.learn_armature, z_scale * 0.1, dtype, device
        )

        com_t = torch.as_tensor(init_params.com, dtype=dtype, device=device)
        self.phi_com = nn.Parameter(com_t.clone(), requires_grad=self.cfg.learn_com)

        # Second-moment covariance Sigma = 0.5 * tr(I) I_3 - I_CoM
        I_np = init_params.inertia_com
        inertia_t = torch.as_tensor(I_np, dtype=dtype, device=device)
        self.register_buffer("_fixed_inertia_com", inertia_t.clone())
        self._use_fixed_inertia = not self.cfg.learn_inertia

        if not self.cfg.learn_inertia:
            self.register_buffer("scale_sigma_diag", torch.zeros((self.n_links, 3), dtype=dtype, device=device))
            self.register_buffer("scale_sigma_offdiag", torch.ones((self.n_links, 1), dtype=dtype, device=device))
            self.phi_sigma_diag = nn.Parameter(
                torch.zeros((self.n_links, 3), dtype=dtype, device=device), requires_grad=False
            )
            if self.cfg.diagonal_inertia_only:
                self.register_buffer(
                    "phi_sigma_offdiag", torch.zeros((self.n_links, 3), dtype=dtype, device=device)
                )
            else:
                self.phi_sigma_offdiag = nn.Parameter(
                    torch.zeros((self.n_links, 3), dtype=dtype, device=device), requires_grad=False
                )
        else:
            diag_only_np = np.stack([np.diag(np.diag(m)) for m in I_np], axis=0)
            off_diag_max = np.max(np.abs(I_np - diag_only_np), axis=(-2, -1))
            diag_scale = np.max(np.abs(diag_only_np), axis=(-2, -1))
            has_off_diag = bool(np.any(off_diag_max > 1e-15 + 1e-7 * diag_scale))
            if self.cfg.diagonal_inertia_only and has_off_diag:
                raise ValueError(
                    "init_params.inertia_com has non-zero off-diagonals; "
                    "use ParameterMaskConfig(diagonal_inertia_only=False) to learn full 3x3 inertias"
                )

            scale_diag, scale_off, phi_off = self._decompose_inertia_covariance(
                inertia_t, self.inertia_eig_min, eps_dtype, self.cfg.diagonal_inertia_only
            )
            self.register_buffer("scale_sigma_diag", scale_diag)
            self.register_buffer("scale_sigma_offdiag", scale_off)
            self.phi_sigma_diag = nn.Parameter(torch.zeros_like(scale_diag), requires_grad=True)
            if self.cfg.diagonal_inertia_only:
                self.register_buffer("phi_sigma_offdiag", phi_off)
            else:
                self.phi_sigma_offdiag = nn.Parameter(phi_off, requires_grad=True)

    @staticmethod
    def _decompose_inertia_covariance(
        inertia_t: torch.Tensor,
        eff_i_min: float,
        eps_dtype: float,
        diagonal_only: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eye3 = torch.eye(3, dtype=inertia_t.dtype, device=inertia_t.device).unsqueeze(0)
        rel_jit = eps_dtype * 32.0
        tr_I = torch.diagonal(inertia_t, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
        sigma_init = 0.5 * tr_I * eye3 - inertia_t
        tr_sig_init = torch.diagonal(sigma_init, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
        jitter_init = (eff_i_min + rel_jit * tr_sig_init) / (1.0 + 3.0 * rel_jit)
        sigma_core = 0.5 * (sigma_init + sigma_init.transpose(-1, -2)) - jitter_init * eye3
        min_core_eig = float(torch.linalg.eigvalsh(sigma_core).min().item())
        if min_core_eig <= 0.0:
            raise ValueError(
                f"init_params.inertia_com covariance margin ({min_core_eig:.3e}) must exceed "
                f"effective inertia_eig_min ({eff_i_min:.3e})"
            )

        n_links = inertia_t.shape[0]
        if diagonal_only:
            sig_diag = torch.diagonal(sigma_core, dim1=-2, dim2=-1)
            if bool(torch.any(sig_diag <= 0.0).item()):
                raise ValueError(
                    f"init_params.inertia_com diagonal covariance margin must be > 0 in {inertia_t.dtype}"
                )
            return (
                sig_diag / _LN2,
                torch.ones((n_links, 1), dtype=inertia_t.dtype, device=inertia_t.device),
                torch.zeros((n_links, 3), dtype=inertia_t.dtype, device=inertia_t.device),
            )

        L_init = torch.linalg.cholesky(sigma_core)
        L_diag = torch.diagonal(L_init, dim1=-2, dim2=-1)
        if bool(torch.any(L_diag <= 0.0).item()):
            raise ValueError(
                f"init_params.inertia_com Cholesky diagonal must be > 0 in {inertia_t.dtype}"
            )
        L_off = torch.stack([L_init[:, 1, 0], L_init[:, 2, 0], L_init[:, 2, 1]], dim=-1)
        L_scale = torch.sqrt((L_diag**2).mean(dim=-1, keepdim=True))
        return L_diag / _LN2, L_scale, L_off / L_scale

    def _apply(self, fn, recurse: bool = True):  # type: ignore[override]
        if "_eye3" not in self._buffers:
            return super()._apply(fn, recurse)

        old_dtype = self._eye3.dtype
        probe = fn(self._eye3)
        if probe.dtype not in (torch.float32, torch.float64):
            raise ValueError(
                f"PhysicalParameterMap only supports torch.float32 and torch.float64, got {probe.dtype}"
            )
        if probe.dtype == old_dtype:
            return super()._apply(fn, recurse)

        new_dtype = probe.dtype
        new_dev = probe.device
        eps_new = float(torch.finfo(new_dtype).eps)
        new_mass_min = max(self._mass_min_in, eps_new * 64.0)
        new_i_min = max(self._inertia_eig_min_in, eps_new * 64.0)

        with torch.no_grad():
            cur_decoded = self.forward()
            new_scale_mass: torch.Tensor | None = None
            if self.cfg.learn_mass:
                m_new = cur_decoded["mass"].detach().to(dtype=new_dtype, device=new_dev)
                m_margin = m_new - new_mass_min
                if bool(torch.any(m_margin <= 0.0).item()):
                    raise ValueError(
                        f"mass must strictly exceed effective mass_min ({new_mass_min:.3e}) in {new_dtype}"
                    )
                new_scale_mass = m_margin / _LN2

            inertia_reanchor: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            if self.cfg.learn_inertia:
                I_new = cur_decoded["inertia_com"].detach().to(dtype=new_dtype, device=new_dev)
                inertia_reanchor = self._decompose_inertia_covariance(
                    I_new, new_i_min, eps_new, self.cfg.diagonal_inertia_only
                )

        res = super()._apply(fn, recurse)
        self.mass_min = new_mass_min
        self.inertia_eig_min = new_i_min
        with torch.no_grad():
            if new_scale_mass is not None:
                self.scale_mass.copy_(new_scale_mass)
                self.phi_mass.zero_()
            if inertia_reanchor is not None:
                scale_diag, scale_off, phi_off = inertia_reanchor
                self.scale_sigma_diag.copy_(scale_diag)
                self.scale_sigma_offdiag.copy_(scale_off)
                self.phi_sigma_diag.zero_()
                if not self.cfg.diagonal_inertia_only:
                    self.phi_sigma_offdiag.copy_(phi_off)
        return res

    def _init_nonneg_param(
        self,
        values: np.ndarray,
        scale_buf_name: str,
        learn: bool,
        zero_scale: float,
        dtype: torch.dtype,
        device: str | torch.device,
    ) -> nn.Parameter:
        val_t = torch.as_tensor(values, dtype=dtype, device=device)
        pos_mask = val_t > 0.0
        fallback_scale = zero_scale if learn else 0.0
        scale = torch.where(pos_mask, val_t / _LN2, torch.full_like(val_t, fallback_scale))
        phi_init = torch.where(
            pos_mask, torch.zeros_like(val_t), torch.full_like(val_t, _ZERO_INIT_PHI if learn else 0.0)
        )
        self.register_buffer(scale_buf_name, scale)
        return nn.Parameter(phi_init, requires_grad=learn)

    def forward(self) -> dict[str, torch.Tensor]:
        """Decode unconstrained parameters into physical PyTorch tensors."""
        cur_dtype = self.phi_mass.dtype
        eps_cur = float(torch.finfo(cur_dtype).eps)
        eff_mass_min = max(self.mass_min, eps_cur * 64.0)
        eff_i_min = max(self.inertia_eig_min, eps_cur * 64.0)
        rel_jit = eps_cur * 32.0

        mass = self._fixed_mass if self._use_fixed_mass else (eff_mass_min + self.scale_mass * F.softplus(self.phi_mass))
        damping = self.scale_damping * F.softplus(self.phi_damping)
        friction = self.scale_friction * F.softplus(self.phi_friction)
        armature = self.scale_armature * F.softplus(self.phi_armature)
        com = self.phi_com

        if self._use_fixed_inertia:
            inertia_com = self._fixed_inertia_com
        else:
            if self.cfg.diagonal_inertia_only:
                sig_core = torch.diag_embed(self.scale_sigma_diag * F.softplus(self.phi_sigma_diag))
            else:
                l_d = self.scale_sigma_diag * F.softplus(self.phi_sigma_diag)
                l_off = self.scale_sigma_offdiag * self.phi_sigma_offdiag
                z = torch.zeros_like(l_d[:, 0])
                row0 = torch.stack([l_d[:, 0], z, z], dim=-1)
                row1 = torch.stack([l_off[:, 0], l_d[:, 1], z], dim=-1)
                row2 = torch.stack([l_off[:, 1], l_off[:, 2], l_d[:, 2]], dim=-1)
                L = torch.stack([row0, row1, row2], dim=-2)
                sig_core = L @ L.transpose(-1, -2)

            tr_core = torch.diagonal(sig_core, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
            sigma = sig_core + (eff_i_min + rel_jit * tr_core) * self._eye3
            tr_sigma = torch.diagonal(sigma, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
            inertia_com = tr_sigma * self._eye3 - sigma

        return {
            "mass": mass,
            "com": com,
            "inertia_com": inertia_com,
            "damping": damping,
            "friction": friction,
            "armature": armature,
        }

    @property
    def num_trainable_scalars(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def clamp_unconstrained_(self, lo: float = -8.0, hi: float = 8.0) -> None:
        """Prevent trainable softplus variables from drifting into flat gradient tails."""
        lo_f = _check_finite_real(lo, "lo")
        hi_f = _check_finite_real(hi, "hi")
        if lo_f >= hi_f:
            raise ValueError(f"Require finite real lo < hi, got lo={lo!r}, hi={hi!r}")
        for p in (self.phi_mass, self.phi_damping, self.phi_friction, self.phi_armature, self.phi_sigma_diag):
            if p.requires_grad:
                p.clamp_(min=lo_f, max=hi_f)

    @torch.no_grad()
    def to_numpy_params(self) -> RobotPhysicalParams:
        decoded = self.forward()
        return RobotPhysicalParams(
            mass=decoded["mass"].detach().cpu().numpy().astype(np.float64),
            com=decoded["com"].detach().cpu().numpy().astype(np.float64),
            inertia_com=decoded["inertia_com"].detach().cpu().numpy().astype(np.float64),
            damping=decoded["damping"].detach().cpu().numpy().astype(np.float64),
            friction=decoded["friction"].detach().cpu().numpy().astype(np.float64),
            armature=decoded["armature"].detach().cpu().numpy().astype(np.float64),
        )

    def get_flat_unconstrained(self) -> np.ndarray:
        """Pack all trainable unconstrained variables into a 1D float64 vector (for SciPy)."""
        vecs = [p.detach().cpu().numpy().astype(np.float64).reshape(-1) for p in self.trainable_parameters()]
        return np.concatenate(vecs, axis=0) if vecs else np.zeros((0,), dtype=np.float64)

    @torch.no_grad()
    def set_flat_unconstrained(self, flat_vec: Sequence[float] | np.ndarray | torch.Tensor) -> None:
        """Unpack validated 1D float64 vector back into trainable unconstrained nn.Parameters."""
        if isinstance(flat_vec, (str, bytes, bytearray, memoryview)):
            raise ValueError(f"flat_vec must contain real numbers, got {type(flat_vec).__name__}")
        if isinstance(flat_vec, torch.Tensor):
            raw = flat_vec.detach().cpu().numpy()
        else:
            if not isinstance(flat_vec, np.ndarray) and isinstance(flat_vec, Sequence):
                if any(isinstance(x, (bool, np.bool_)) for x in flat_vec):
                    raise ValueError("flat_vec must contain real numbers, not booleans")
            raw = np.asarray(flat_vec)
        if raw.dtype == np.bool_ or (
            (raw.size > 0 or isinstance(flat_vec, (np.ndarray, torch.Tensor)))
            and raw.dtype.kind not in ("i", "u", "f")
        ):
            raise ValueError(f"flat_vec must contain real numbers, got dtype {raw.dtype}")
        vec = raw.astype(np.float64, copy=False)
        expected = self.num_trainable_scalars
        if vec.ndim != 1 or vec.size != expected:
            raise ValueError(f"flat_vec must be 1D of length {expected}, got shape {vec.shape}")
        if not np.all(np.isfinite(vec)):
            raise ValueError("flat_vec must contain only finite values")

        params = self.trainable_parameters()
        staged: list[torch.Tensor] = []
        offset = 0
        for p in params:
            numel = p.numel()
            t_chunk = torch.as_tensor(vec[offset : offset + numel].reshape(p.shape), dtype=p.dtype, device=p.device)
            if not bool(torch.all(torch.isfinite(t_chunk)).item()):
                raise ValueError(f"flat_vec overflows target parameter dtype {p.dtype}")
            staged.append(t_chunk)
            offset += numel

        prev = [p.detach().clone() for p in params]
        for p, t_chunk in zip(params, staged, strict=True):
            p.copy_(t_chunk)
        decoded = self.forward()
        if not all(bool(torch.all(torch.isfinite(v)).item()) for v in decoded.values()):
            for p, p_old in zip(params, prev, strict=True):
                p.copy_(p_old)
            raise ValueError(
                f"flat_vec overflows decoded physical parameters to non-finite values in {self._eye3.dtype}"
            )
