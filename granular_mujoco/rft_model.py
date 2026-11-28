"""Vectorized 3D Granular Resistive Force Theory (RFT) & soil mechanics model."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .media import GranularMedium


class GranularRFTModel:
    """3D continuum Granular RFT + Coulomb wall friction stress model.

    Implements depth-dependent granular intrusion physics inspired by Goldman Lab
    / Li et al. (Science 2013) empirical RFT extended to arbitrary 3D surface
    elements:

    1. **Submergence & Zero-Tension:** Patches above ``surface_z`` or moving away
       from the granular bed (``v . n <= 0``) experience strictly zero stress.
    2. **Depth & Cohesion Scaling:** Base stress scales linearly with depth
       ``z = surface_z - z_world`` via Rankine passive pressure ``alpha_0 * z``
       plus an optional ramped cohesive term.
    3. **Free-Surface Vertical Asymmetry:** Downward-facing elements experience
       higher bearing resistance (``downward_asymmetry``) while upward-facing
       elements experience overburden relief (``upward_asymmetry``).
    4. **Maladen/Li Angular Intrusion Curve:** Normal stress follows the smooth
       empirical RFT factor ``c_n / sqrt((c_n * cos(gamma_0))^2 + sin(gamma_0)^2)``
       where ``c_n = v_hat . n_hat``.
    5. **Tangential Wall Friction & Free-Surface Slip-Wedge Deflection:** Opposes
       tangential slip with Coulomb coefficient ``mu_w = tan(delta)`` and adds
       an upward slip-wedge shear component on horizontally pushing faces, while
       strictly preserving passivity (``f_i . v_i <= 0``).
    6. **Velocity Regularization:** Smooth ``tanh(|v| / v_reg)`` factor prevents
       stiff discontinuities near rest for stable MuJoCo integration.
    """

    def compute_patch_forces(
        self,
        pos_world: np.ndarray,
        normal_world: np.ndarray,
        vel_world: np.ndarray,
        area: np.ndarray,
        medium: GranularMedium,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Evaluate world-frame granular forces on ``N`` surface patches.

        Args:
            pos_world: ``(N, 3)`` world coordinates of patch centers.
            normal_world: ``(N, 3)`` outward unit normals in world frame.
            vel_world: ``(N, 3)`` world linear velocities at patch centers.
            area: ``(N,)`` surface patch areas in m^2.
            medium: ``GranularMedium`` parameter specification.

        Returns:
            Tuple ``(forces, details)`` where ``forces`` is ``(N, 3)`` in Newtons
            and ``details`` contains diagnostic masks and counts.
        """
        n_patches = pos_world.shape[0]
        forces = np.zeros((n_patches, 3), dtype=np.float64)
        if n_patches == 0:
            return forces, {
                "submerged_mask": np.zeros((0,), dtype=bool),
                "active_mask": np.zeros((0,), dtype=bool),
                "num_submerged": 0,
                "num_active": 0,
                "depth": np.zeros((0,), dtype=np.float64),
            }

        depth = medium.surface_z - pos_world[:, 2]
        submerged = depth > 0.0
        v_n = np.einsum("ij,ij->i", vel_world, normal_world)
        speed = np.linalg.norm(vel_world, axis=1)

        active = submerged & (v_n > 0.0) & (speed > 1e-15)
        if not np.any(active):
            return forces, {
                "submerged_mask": submerged,
                "active_mask": active,
                "num_submerged": int(np.count_nonzero(submerged)),
                "num_active": 0,
                "depth": np.maximum(depth, 0.0),
            }

        d_act = depth[active]
        n_act = normal_world[active]
        v_act = vel_world[active]
        vn_act = v_n[active]
        spd_act = speed[active]
        area_act = area[active]

        v_hat = v_act / spd_act[:, None]
        c_n = np.clip(vn_act / spd_act, 0.0, 1.0)
        s_v = np.tanh(spd_act / medium.v_reg)

        # Base depth + cohesion stress
        sigma_base = medium.stress_gradient * d_act
        coh_scale = medium.cohesive_stress_scale
        if coh_scale > 0.0:
            sigma_base = sigma_base + coh_scale * np.minimum(
                1.0, d_act / medium.cohesion_ramp_depth
            )

        # C1-smooth vertical asymmetry around n_z = 0:
        #   n_z <= 0: interpolates 1.0 -> a_down (bearing, boosted when plunging)
        #   n_z >  0: interpolates 1.0 -> a_up   (overburden relief)
        n_z = n_act[:, 2]
        v_down = np.maximum(0.0, -v_hat[:, 2])
        a_down_horiz = min(medium.downward_asymmetry, 1.10)
        a_down = a_down_horiz + (medium.downward_asymmetry - a_down_horiz) * v_down
        a_up = medium.upward_asymmetry
        nz_sq = n_z * n_z
        f_asym = np.where(
            n_z <= 0.0,
            1.0 + (a_down - 1.0) * nz_sq,
            1.0 - (1.0 - a_up) * nz_sq,
        )

        # Maladen / Li RFT angular intrusion factor: 0 at grazing (c_n=0), 1 at head-on (c_n=1)
        gamma0 = medium.gamma0_rad
        cos_g0 = math.cos(gamma0)
        sin_g0 = math.sin(gamma0)
        g_rft = c_n / np.sqrt((c_n * cos_g0) ** 2 + sin_g0**2)

        sigma_n = s_v * sigma_base * f_asym * g_rft
        if medium.max_stress is not None:
            sigma_n = np.minimum(sigma_n, medium.max_stress)

        # Tangential slip velocity and Coulomb wall friction stress
        v_t = v_act - vn_act[:, None] * n_act
        mu_w = medium.wall_friction_coeff
        tau_fric = -mu_w * sigma_n[:, None] * (v_t / spd_act[:, None])

        # Upward slip-wedge shear deflection near a free surface (passive-bounded)
        c_up_eff = min(medium.free_surface_lift_coeff, 0.8 * mu_w, 0.9)
        if c_up_eff > 0.0:
            z_t = -n_z[:, None] * n_act
            z_t[:, 2] += 1.0
            horiz_drive = 1.0 - v_hat[:, 2] ** 2
            tau_up = (c_up_eff * sigma_n * horiz_drive)[:, None] * z_t
        else:
            tau_up = 0.0

        stress_vec = -sigma_n[:, None] * n_act + tau_fric + tau_up
        f_act = area_act[:, None] * stress_vec

        # Safeguard strict passivity (f . v <= 0) against numerical edge cases
        power_act = np.einsum("ij,ij->i", f_act, v_act)
        if np.any(power_act > 0.0):
            bad = power_act > 0.0
            v_sq = np.einsum("ij,ij->i", v_act[bad], v_act[bad])
            f_act[bad] -= (power_act[bad] / np.maximum(v_sq, 1e-24))[:, None] * v_act[bad]

        forces[active] = f_act
        return forces, {
            "submerged_mask": submerged,
            "active_mask": active,
            "num_submerged": int(np.count_nonzero(submerged)),
            "num_active": int(np.count_nonzero(active)),
            "depth": np.maximum(depth, 0.0),
        }
