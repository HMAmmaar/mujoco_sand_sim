"""Core MuJoCo Granular Physics Engine coupling surface patches to MjData."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional, Sequence

import mujoco
import numpy as np

from .discretizer import PatchSet, SurfaceDiscretizer
from .media import GranularMedium
from .rft_model import GranularRFTModel


ControlCallback = Callable[[mujoco.MjModel, mujoco.MjData], None]


class GranularEngine:
    """General-purpose 3D granular physics plugin for any MuJoCo model.

    Automatically discretizes selected (or all non-world) geoms in ``model``,
    tracks each surface element's world position, outward normal, and world
    velocity (including angular velocity ``omega x p_i``), evaluates 3D RFT
    stresses, and applies accumulated net forces and torques cleanly via
    ``data.xfrc_applied[body_id]``.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        medium: Optional[GranularMedium] = None,
        discretizer: Optional[SurfaceDiscretizer] = None,
        rft_model: Optional[GranularRFTModel] = None,
        include_bodies: Optional[Sequence[int | str]] = None,
        exclude_bodies: Optional[Sequence[int | str]] = None,
        include_geoms: Optional[Sequence[int | str]] = None,
        exclude_geoms: Optional[Sequence[int | str]] = None,
        target_patch_size: float = 0.015,
        auto_gravity: bool = True,
        ignore_noncolliding: bool = False,
        cache_patch_vis: bool = False,
        implicit_damping: bool = True,
    ) -> None:
        self.model = model
        self.implicit_damping = bool(implicit_damping)
        base_medium = medium if medium is not None else GranularMedium()
        if auto_gravity and base_medium.gravity is None:
            gz = abs(float(model.opt.gravity[2]))
            base_medium = base_medium.with_updates(gravity=gz if gz > 0.0 else 9.81)
        self.medium = base_medium

        if discretizer is not None:
            self.discretizer = discretizer
        else:
            self.discretizer = SurfaceDiscretizer(
                target_patch_size=target_patch_size,
                include_bodies=include_bodies,
                exclude_bodies=exclude_bodies,
                include_geoms=include_geoms,
                exclude_geoms=exclude_geoms,
                ignore_noncolliding=ignore_noncolliding,
            )

        self.rft_model = rft_model if rft_model is not None else GranularRFTModel()
        self.cache_patch_vis = bool(cache_patch_vis)
        self.patches: PatchSet = self.discretizer.discretize(model)

        self._body_ids = self.patches.body_id
        self._geom_ids = self.patches.geom_id
        self._body_rootids = (
            model.body_rootid[self._body_ids]
            if self.patches.num_patches > 0
            else np.zeros((0,), dtype=np.int32)
        )
        self._managed_bodies = (
            np.unique(self._body_ids)
            if self.patches.num_patches > 0
            else np.zeros((0,), dtype=np.int32)
        )
        self._user_control_callback: Optional[ControlCallback] = None
        self.last_body_wrenches = np.zeros((model.nbody, 6), dtype=np.float64)
        self.last_active_patch_pos = np.zeros((0, 3), dtype=np.float64)
        self.last_stats: dict[str, Any] = {
            "num_patches": self.patches.num_patches,
            "num_submerged": 0,
            "num_active": 0,
            "net_force": np.zeros(3, dtype=np.float64),
            "net_torque": np.zeros(3, dtype=np.float64),
            "dissipated_power": 0.0,
        }

    def compute_patch_kinematics(
        self, data: mujoco.MjData
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute world positions, normals, COM offsets ``p_i``, and velocities.

        Note on MuJoCo's ``cvel`` convention: ``data.cvel[b]`` holds
        ``[wx, wy, wz, vx, vy, vz]`` evaluated at ``data.subtree_com[rootid[b]]``.
        We shift to ``data.xipos[b]`` (body COM) and then to each patch ``pos_world``
        so ``v_i = v_body + omega_body x p_i`` is exact for multi-body trees.
        """
        n = self.patches.num_patches
        if n == 0:
            empty3 = np.zeros((0, 3), dtype=np.float64)
            return empty3, empty3, empty3, empty3

        g_xpos = data.geom_xpos[self._geom_ids]
        g_xmat = data.geom_xmat[self._geom_ids].reshape(n, 3, 3)

        pos_world = g_xpos + np.einsum("nij,nj->ni", g_xmat, self.patches.local_pos)
        normal_world = np.einsum("nij,nj->ni", g_xmat, self.patches.local_normal)
        nrm_len = np.linalg.norm(normal_world, axis=1, keepdims=True)
        normal_world = normal_world / np.maximum(nrm_len, 1e-12)

        body_com = data.xipos[self._body_ids]
        r_com = pos_world - body_com  # p_i relative to body COM

        omega = data.cvel[self._body_ids, :3]
        v_subtree = data.cvel[self._body_ids, 3:]
        subtree_com = data.subtree_com[self._body_rootids]

        v_body = v_subtree + np.cross(omega, body_com - subtree_com)
        vel_world = v_body + np.cross(omega, r_com)
        return pos_world, normal_world, r_com, vel_world

    def compute_forces(
        self, data: mujoco.MjData
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Compute per-body 6D wrenches ``[fx, fy, fz, tx, ty, tz]`` and patch forces."""
        body_wrenches = np.zeros((self.model.nbody, 6), dtype=np.float64)
        if self.patches.num_patches == 0:
            stats = {
                "num_patches": 0,
                "num_submerged": 0,
                "num_active": 0,
                "net_force": np.zeros(3, dtype=np.float64),
                "net_torque": np.zeros(3, dtype=np.float64),
                "dissipated_power": 0.0,
            }
            self.last_stats = stats
            self.last_body_wrenches = body_wrenches
            if self.cache_patch_vis:
                self.last_active_patch_pos = np.zeros((0, 3), dtype=np.float64)
            return body_wrenches, np.zeros((0, 3), dtype=np.float64), stats

        pos_world, normal_world, r_com, vel_world = self.compute_patch_kinematics(data)
        patch_forces, details = self.rft_model.compute_patch_forces(
            pos_world=pos_world,
            normal_world=normal_world,
            vel_world=vel_world,
            area=self.patches.area,
            medium=self.medium,
        )
        patch_torques = np.cross(r_com, patch_forces)

        np.add.at(body_wrenches[:, :3], self._body_ids, patch_forces)
        np.add.at(body_wrenches[:, 3:], self._body_ids, patch_torques)

        net_force = np.sum(patch_forces, axis=0)
        net_torque = np.sum(patch_torques, axis=0)
        dissipated_power = float(-np.sum(patch_forces * vel_world))

        stats = {
            "num_patches": self.patches.num_patches,
            "num_submerged": details["num_submerged"],
            "num_active": details["num_active"],
            "net_force": net_force,
            "net_torque": net_torque,
            "dissipated_power": dissipated_power,
        }
        self.last_stats = stats
        self.last_body_wrenches = body_wrenches
        if self.cache_patch_vis:
            active_mask = details["active_mask"]
            self.last_active_patch_pos = (
                pos_world[active_mask].copy()
                if np.any(active_mask)
                else np.zeros((0, 3), dtype=np.float64)
            )
        return body_wrenches, patch_forces, stats

    def _stabilize_wrenches(
        self,
        data: mujoco.MjData,
        body_wrenches: np.ndarray,
        patch_forces: np.ndarray,
        r_com: np.ndarray,
        vel_world: np.ndarray,
        active_mask: np.ndarray,
    ) -> np.ndarray:
        """Apply semi-implicit (backward-Euler) RFT damping stabilization.

        MuJoCo applies ``data.xfrc_applied`` explicitly over ``dt``, which
        causes severe velocity-reversal overshoot, upward ratcheting, and
        ``QACC`` blowups whenever ``(F_rft / v_reg) * dt / m > 1`` (common for
        buried or lightweight bodies).

        We assemble the exact symmetric positive semi-definite 6x6 spatial
        secant damping matrix ``C_b`` per active body, project it to generalized
        coordinates ``D_rft = sum J_b^T C_b J_b``, solve the coupled
        backward-Euler step ``(M_eff + dt * D_rft) dqdot = dt * (f_other + tau_raw)``,
        and return the equivalent wrenches ``w_eff = w_raw - C_b (J_b dqdot)``.
        At steady state (``dqdot = 0``), ``w_eff == w_raw`` identically.
        """
        nv = int(self.model.nv)
        dt = float(self.model.opt.timestep)
        if nv == 0 or dt <= 0.0 or not np.any(active_mask):
            return body_wrenches

        v_a = vel_world[active_mask]
        f_a = patch_forces[active_mask]
        r_a = r_com[active_mask]
        bids_a = self._body_ids[active_mask]

        v_sq = np.einsum("ij,ij->i", v_a, v_a)
        diss = np.maximum(0.0, -np.einsum("ij,ij->i", f_a, v_a))
        c_i = diss / np.maximum(v_sq, 1e-12)

        M = np.zeros((nv, nv), dtype=np.float64)
        if hasattr(data, "qM"):
            mujoco.mj_fullM(self.model, M, data.qM)
        else:
            mujoco.mj_fullM(self.model, data, M)

        M_eff = M
        M_eff[np.arange(nv), np.arange(nv)] += dt * self.model.dof_damping

        D_rft = np.zeros((nv, nv), dtype=np.float64)
        tau_raw = np.zeros(nv, dtype=np.float64)
        jacp = np.zeros((3, nv), dtype=np.float64)
        jacr = np.zeros((3, nv), dtype=np.float64)
        body_C: dict[int, np.ndarray] = {}
        body_J: dict[int, np.ndarray] = {}
        eye3 = np.eye(3, dtype=np.float64)

        for b_raw in self._managed_bodies:
            b = int(b_raw)
            mask = bids_a == b
            if not np.any(mask):
                continue
            cb = c_i[mask]
            rb = r_a[mask]
            c_sum = float(np.sum(cb))
            if c_sum <= 0.0:
                continue
            cr = np.sum(cb[:, None] * rb, axis=0)
            r_sq = np.einsum("ij,ij->i", rb, rb)
            C_rr = float(np.sum(cb * r_sq)) * eye3 - (rb.T * cb) @ rb
            S = np.array(
                [
                    [0.0, -cr[2], cr[1]],
                    [cr[2], 0.0, -cr[0]],
                    [-cr[1], cr[0], 0.0],
                ],
                dtype=np.float64,
            )
            C6 = np.zeros((6, 6), dtype=np.float64)
            C6[:3, :3] = c_sum * eye3
            C6[:3, 3:] = -S
            C6[3:, :3] = S
            C6[3:, 3:] = C_rr

            mujoco.mj_jacBodyCom(self.model, data, jacp, jacr, b)
            J6 = np.vstack([jacp, jacr])
            D_rft += J6.T @ C6 @ J6
            tau_raw += J6.T @ body_wrenches[b]
            body_C[b] = C6
            body_J[b] = J6

        if not body_C:
            return body_wrenches

        f_other = -data.qfrc_bias + data.qfrc_passive
        if self.model.nu > 0:
            gain = self.model.actuator_gainprm[:, 0]
            b0 = self.model.actuator_biasprm[:, 0]
            b1 = self.model.actuator_biasprm[:, 1]
            b2 = self.model.actuator_biasprm[:, 2]
            ctrl = data.ctrl.copy()
            clim = self.model.actuator_ctrllimited.astype(bool)
            if np.any(clim):
                ctrl[clim] = np.clip(
                    ctrl[clim],
                    self.model.actuator_ctrlrange[clim, 0],
                    self.model.actuator_ctrlrange[clim, 1],
                )
            f_act = (
                gain * ctrl
                + b0
                + b1 * data.actuator_length
                + b2 * data.actuator_velocity
            )
            flim = self.model.actuator_forcelimited.astype(bool)
            if np.any(flim):
                f_act[flim] = np.clip(
                    f_act[flim],
                    self.model.actuator_forcerange[flim, 0],
                    self.model.actuator_forcerange[flim, 1],
                )
            trn_joint = int(mujoco.mjtTrn.mjTRN_JOINT)
            for a_idx in range(self.model.nu):
                if int(self.model.actuator_trntype[a_idx]) == trn_joint:
                    jid = int(self.model.actuator_trnid[a_idx, 0])
                    dof = int(self.model.jnt_dofadr[jid])
                    gear = float(self.model.actuator_gear[a_idx, 0])
                    f_other[dof] += gear * float(f_act[a_idx])
                    if float(b2[a_idx]) < 0.0:
                        M_eff[dof, dof] += dt * gear * gear * (-float(b2[a_idx]))

        lhs = M_eff + dt * D_rft
        rhs = dt * (f_other + tau_raw)
        try:
            # Enforce active MuJoCo equality constraints (gear couplings, 4-bar loop
            # closures, welds) via a KKT saddle-point solve so unconstrained implicit
            # damping never hallucinates braking on constrained linkage/paddle bodies.
            ne = int(getattr(data, "ne", 0))
            nefc = int(getattr(data, "nefc", 0))
            if ne > 0 and nefc >= ne and data.efc_J.size == nefc * nv:
                J_eq = data.efc_J[: ne * nv].reshape(ne, nv)
                scale = max(float(np.max(np.abs(np.diag(lhs)))), 1.0)
                kkt = np.zeros((nv + ne, nv + ne), dtype=np.float64)
                kkt[:nv, :nv] = lhs
                kkt[:nv, nv:] = J_eq.T
                kkt[nv:, :nv] = J_eq
                kkt[nv:, nv:] = -1e-9 * scale * np.eye(ne, dtype=np.float64)
                kkt_rhs = np.zeros(nv + ne, dtype=np.float64)
                kkt_rhs[:nv] = rhs
                dqdot = np.linalg.solve(kkt, kkt_rhs)[:nv]
            else:
                dqdot = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            return body_wrenches

        w_eff = body_wrenches.copy()
        for b, C6 in body_C.items():
            dv6 = body_J[b] @ dqdot
            w_eff[b] = body_wrenches[b] - C6 @ dv6
        return w_eff

    def apply_forces(self, data: mujoco.MjData, mode: str = "replace") -> dict[str, Any]:
        """Compute granular wrenches and write them to ``data.xfrc_applied``.

        Args:
            data: MuJoCo ``MjData`` for the current state.
            mode: ``"replace"`` (default) overwrites ``data.xfrc_applied`` for
                managed bodies so repeated callbacks never double-count; ``"add"``
                adds on top of existing wrenches.
        """
        if mode not in ("replace", "add"):
            raise ValueError(f"mode must be 'replace' or 'add', got {mode!r}")

        if self.patches.num_patches == 0:
            _, _, stats = self.compute_forces(data)
            return stats

        pos_world, normal_world, r_com, vel_world = self.compute_patch_kinematics(data)
        patch_forces, details = self.rft_model.compute_patch_forces(
            pos_world=pos_world,
            normal_world=normal_world,
            vel_world=vel_world,
            area=self.patches.area,
            medium=self.medium,
        )
        patch_torques = np.cross(r_com, patch_forces)

        body_wrenches = np.zeros((self.model.nbody, 6), dtype=np.float64)
        np.add.at(body_wrenches[:, :3], self._body_ids, patch_forces)
        np.add.at(body_wrenches[:, 3:], self._body_ids, patch_torques)

        if self.implicit_damping:
            body_wrenches = self._stabilize_wrenches(
                data=data,
                body_wrenches=body_wrenches,
                patch_forces=patch_forces,
                r_com=r_com,
                vel_world=vel_world,
                active_mask=details["active_mask"],
            )

        net_force = np.sum(body_wrenches[self._managed_bodies, :3], axis=0)
        net_torque = np.sum(body_wrenches[self._managed_bodies, 3:], axis=0)
        # Body-level dissipated power using applied wrenches
        b_omega = data.cvel[self._managed_bodies, :3]
        b_vsub = data.cvel[self._managed_bodies, 3:]
        b_subcom = data.subtree_com[self.model.body_rootid[self._managed_bodies]]
        b_com = data.xipos[self._managed_bodies]
        b_v = b_vsub + np.cross(b_omega, b_com - b_subcom)
        dissipated_power = float(
            -np.sum(body_wrenches[self._managed_bodies, :3] * b_v)
            - np.sum(body_wrenches[self._managed_bodies, 3:] * b_omega)
        )

        stats = {
            "num_patches": self.patches.num_patches,
            "num_submerged": details["num_submerged"],
            "num_active": details["num_active"],
            "net_force": net_force,
            "net_torque": net_torque,
            "dissipated_power": max(0.0, dissipated_power),
        }
        self.last_stats = stats
        self.last_body_wrenches = body_wrenches
        if self.cache_patch_vis:
            active_mask = details["active_mask"]
            self.last_active_patch_pos = (
                pos_world[active_mask].copy()
                if np.any(active_mask)
                else np.zeros((0, 3), dtype=np.float64)
            )

        if self._managed_bodies.size > 0:
            if mode == "replace":
                data.xfrc_applied[self._managed_bodies] = body_wrenches[
                    self._managed_bodies
                ]
            else:
                data.xfrc_applied[self._managed_bodies] += body_wrenches[
                    self._managed_bodies
                ]
        return stats

    def clear_forces(self, data: mujoco.MjData) -> None:
        """Zero ``data.xfrc_applied`` on all bodies managed by this engine."""
        if self._managed_bodies.size > 0:
            data.xfrc_applied[self._managed_bodies] = 0.0

    def control_callback(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """MuJoCo ``mjcb_control`` callback invoking optional user control + RFT."""
        if self._user_control_callback is not None:
            self._user_control_callback(model, data)
        self.apply_forces(data, mode="replace")

    def attach(self, user_control_callback: Optional[ControlCallback] = None) -> None:
        """Register this engine as MuJoCo's global ``mjcb_control`` callback."""
        self._user_control_callback = user_control_callback
        mujoco.set_mjcb_control(self.control_callback)

    def detach(self) -> None:
        """Clear MuJoCo's global ``mjcb_control`` callback."""
        self._user_control_callback = None
        mujoco.set_mjcb_control(None)

    @contextmanager
    def attached(
        self, user_control_callback: Optional[ControlCallback] = None
    ) -> Iterator["GranularEngine"]:
        """Context manager ensuring ``mjcb_control`` is cleanly detached on exit."""
        self.attach(user_control_callback=user_control_callback)
        try:
            yield self
        finally:
            self.detach()

    def step(self, data: mujoco.MjData, n_substeps: int = 1) -> dict[str, Any]:
        """Advance ``data`` by ``n_substeps`` with granular forces applied per step."""
        for _ in range(n_substeps):
            mujoco.mj_step1(self.model, data)
            self.apply_forces(data, mode="replace")
            mujoco.mj_step2(self.model, data)
        return self.last_stats
