"""Automatic surface discretization for arbitrary MuJoCo geoms and meshes."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Optional, Sequence

import mujoco
import numpy as np


SUPPORTED_GEOM_TYPES = frozenset(
    {
        int(mujoco.mjtGeom.mjGEOM_BOX),
        int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        int(mujoco.mjtGeom.mjGEOM_SPHERE),
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
        int(mujoco.mjtGeom.mjGEOM_MESH),
    }
)


@dataclass
class PatchSet:
    """Vectorized collection of surface elements across MuJoCo geoms.

    All positions and unit normals are stored in the *owning geom's local frame*.
    World positions, normals, and COM-relative moment arms are evaluated at each
    simulation step from ``data.geom_xpos``, ``data.geom_xmat``, and ``data.xipos``.
    """

    body_id: np.ndarray
    geom_id: np.ndarray
    local_pos: np.ndarray
    local_normal: np.ndarray
    area: np.ndarray
    geom_summary: dict[int, dict[str, Any]] = field(default_factory=dict)

    @property
    def num_patches(self) -> int:
        return int(self.area.shape[0])

    @property
    def total_area(self) -> float:
        return float(np.sum(self.area))

    @classmethod
    def empty(cls) -> "PatchSet":
        return cls(
            body_id=np.zeros((0,), dtype=np.int32),
            geom_id=np.zeros((0,), dtype=np.int32),
            local_pos=np.zeros((0, 3), dtype=np.float64),
            local_normal=np.zeros((0, 3), dtype=np.float64),
            area=np.zeros((0,), dtype=np.float64),
            geom_summary={},
        )


def _resolve_name_set(
    model: mujoco.MjModel,
    obj_type: mujoco.mjtObj,
    items: Optional[Iterable[int | str]],
) -> Optional[set[int]]:
    if items is None:
        return None
    resolved: set[int] = set()
    for item in items:
        if isinstance(item, (int, np.integer)):
            resolved.add(int(item))
        else:
            obj_id = mujoco.mj_name2id(model, obj_type, str(item))
            if obj_id < 0:
                raise ValueError(f"Unknown MuJoCo {obj_type.name} name: {item!r}")
            resolved.add(int(obj_id))
    return resolved


def _subdiv_count(length: float, target_size: float, min_n: int, max_n: int) -> int:
    if length <= 0.0:
        return min_n
    n = int(math.ceil(length / target_size))
    return max(min_n, min(max_n, n))


class SurfaceDiscretizer:
    """Discretizes MuJoCo primitive geoms and STL meshes into surface patches.

    By default, all non-world geoms (``body_id > 0``) of supported types
    (``box``, ``cylinder``, ``sphere``, ``capsule``, ``ellipsoid``, ``mesh``)
    are automatically discretized without hardcoding any robot or geom names.
    """

    def __init__(
        self,
        target_patch_size: float = 0.015,
        min_subdiv: int = 4,
        max_subdiv: int = 20,
        max_tri_subdiv: int = 8,
        include_bodies: Optional[Sequence[int | str]] = None,
        exclude_bodies: Optional[Sequence[int | str]] = None,
        include_geoms: Optional[Sequence[int | str]] = None,
        exclude_geoms: Optional[Sequence[int | str]] = None,
        include_groups: Optional[Sequence[int]] = None,
        include_world_geoms: bool = False,
        ignore_noncolliding: bool = False,
    ) -> None:
        if target_patch_size <= 0.0:
            raise ValueError(
                f"target_patch_size must be positive, got {target_patch_size}"
            )
        if min_subdiv < 1 or max_subdiv < min_subdiv:
            raise ValueError("Invalid min_subdiv/max_subdiv bounds")
        if max_tri_subdiv < 1:
            raise ValueError("max_tri_subdiv must be >= 1")

        self.target_patch_size = float(target_patch_size)
        self.min_subdiv = int(min_subdiv)
        self.max_subdiv = int(max_subdiv)
        self.max_tri_subdiv = int(max_tri_subdiv)
        self.include_bodies = include_bodies
        self.exclude_bodies = exclude_bodies
        self.include_geoms = include_geoms
        self.exclude_geoms = exclude_geoms
        self.include_groups = set(include_groups) if include_groups is not None else None
        self.include_world_geoms = bool(include_world_geoms)
        self.ignore_noncolliding = bool(ignore_noncolliding)

    def discretize(self, model: mujoco.MjModel) -> PatchSet:
        """Iterate over selected geoms in ``model`` and build a ``PatchSet``."""
        inc_bodies = _resolve_name_set(
            model, mujoco.mjtObj.mjOBJ_BODY, self.include_bodies
        )
        exc_bodies = _resolve_name_set(
            model, mujoco.mjtObj.mjOBJ_BODY, self.exclude_bodies
        )
        inc_geoms = _resolve_name_set(
            model, mujoco.mjtObj.mjOBJ_GEOM, self.include_geoms
        )
        exc_geoms = _resolve_name_set(
            model, mujoco.mjtObj.mjOBJ_GEOM, self.exclude_geoms
        )

        body_ids: list[np.ndarray] = []
        geom_ids: list[np.ndarray] = []
        positions: list[np.ndarray] = []
        normals: list[np.ndarray] = []
        areas: list[np.ndarray] = []
        summary: dict[int, dict[str, Any]] = {}

        for gid in range(model.ngeom):
            bid = int(model.geom_bodyid[gid])
            gtype = int(model.geom_type[gid])
            ggroup = int(model.geom_group[gid])

            if not self.include_world_geoms and bid == 0:
                continue
            if (
                self.ignore_noncolliding
                and int(model.geom_contype[gid]) == 0
                and int(model.geom_conaffinity[gid]) == 0
            ):
                continue
            if gtype not in SUPPORTED_GEOM_TYPES:
                continue
            if inc_bodies is not None and bid not in inc_bodies:
                continue
            if exc_bodies is not None and bid in exc_bodies:
                continue
            if inc_geoms is not None and gid not in inc_geoms:
                continue
            if exc_geoms is not None and gid in exc_geoms:
                continue
            if self.include_groups is not None and ggroup not in self.include_groups:
                continue

            pos, nrm, area = self._discretize_geom(model, gid)
            if area.size == 0:
                continue

            n = area.shape[0]
            body_ids.append(np.full(n, bid, dtype=np.int32))
            geom_ids.append(np.full(n, gid, dtype=np.int32))
            positions.append(pos)
            normals.append(nrm)
            areas.append(area)

            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            summary[gid] = {
                "geom_name": gname,
                "body_id": bid,
                "body_name": bname,
                "geom_type": mujoco.mjtGeom(gtype).name,
                "num_patches": n,
                "total_area": float(np.sum(area)),
            }

        if not areas:
            return PatchSet.empty()

        return PatchSet(
            body_id=np.concatenate(body_ids),
            geom_id=np.concatenate(geom_ids),
            local_pos=np.vstack(positions).astype(np.float64),
            local_normal=np.vstack(normals).astype(np.float64),
            area=np.concatenate(areas).astype(np.float64),
            geom_summary=summary,
        )

    def _discretize_geom(
        self, model: mujoco.MjModel, gid: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gtype = int(model.geom_type[gid])
        size = model.geom_size[gid]

        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            return self._discretize_box(size)
        if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            return self._discretize_cylinder(float(size[0]), float(size[1]))
        if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            return self._discretize_sphere(float(size[0]))
        if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            return self._discretize_capsule(float(size[0]), float(size[1]))
        if gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            return self._discretize_ellipsoid(size)
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(model.geom_dataid[gid])
            return self._discretize_mesh(model, mid)
        raise ValueError(f"Unsupported geom type {gtype}")

    def _discretize_box(
        self, size: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hx, hy, hz = float(size[0]), float(size[1]), float(size[2])
        if hx <= 0.0 or hy <= 0.0 or hz <= 0.0:
            return (
                np.zeros((0, 3)),
                np.zeros((0, 3)),
                np.zeros((0,)),
            )

        faces = [
            # (normal, u_axis, v_axis, half_u, half_v, offset)
            (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), hy, hz, hx),
            (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), hy, hz, -hx),
            (np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), hx, hz, hy),
            (np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), hx, hz, -hy),
            (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), hx, hy, hz),
            (np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), hx, hy, -hz),
        ]

        pos_list, nrm_list, area_list = [], [], []
        for nrm, u_ax, v_ax, hu, hv, offset in faces:
            nu = _subdiv_count(2.0 * hu, self.target_patch_size, self.min_subdiv, self.max_subdiv)
            nv = _subdiv_count(2.0 * hv, self.target_patch_size, self.min_subdiv, self.max_subdiv)
            du = (2.0 * hu) / nu
            dv = (2.0 * hv) / nv
            u_centers = np.linspace(-hu + 0.5 * du, hu - 0.5 * du, nu)
            v_centers = np.linspace(-hv + 0.5 * dv, hv - 0.5 * dv, nv)
            uu, vv = np.meshgrid(u_centers, v_centers, indexing="ij")
            uu = uu.ravel()[:, None]
            vv = vv.ravel()[:, None]
            pts = abs(offset) * nrm[None, :] + uu * u_ax[None, :] + vv * v_ax[None, :]
            n = pts.shape[0]
            pos_list.append(pts)
            nrm_list.append(np.repeat(nrm[None, :], n, axis=0))
            area_list.append(np.full(n, du * dv, dtype=np.float64))

        return np.vstack(pos_list), np.vstack(nrm_list), np.concatenate(area_list)

    def _cylinder_wall(
        self, r: float, half_h: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_phi = _subdiv_count(
            2.0 * math.pi * r, self.target_patch_size, max(8, self.min_subdiv), 2 * self.max_subdiv
        )
        n_z = _subdiv_count(
            2.0 * half_h, self.target_patch_size, self.min_subdiv, self.max_subdiv
        )
        dphi = (2.0 * math.pi) / n_phi
        dz = (2.0 * half_h) / n_z
        phis = np.linspace(0.5 * dphi, 2.0 * math.pi - 0.5 * dphi, n_phi)
        zs = np.linspace(-half_h + 0.5 * dz, half_h - 0.5 * dz, n_z)
        pp, zz = np.meshgrid(phis, zs, indexing="ij")
        pp = pp.ravel()
        zz = zz.ravel()
        cos_p = np.cos(pp)
        sin_p = np.sin(pp)
        nrm = np.column_stack([cos_p, sin_p, np.zeros_like(pp)])
        pos = np.column_stack([r * cos_p, r * sin_p, zz])
        area = np.full(pp.shape[0], r * dphi * dz, dtype=np.float64)
        return pos, nrm, area

    def _discretize_cylinder(
        self, r: float, half_h: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if r <= 0.0 or half_h <= 0.0:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,))

        pos_list, nrm_list, area_list = [], [], []
        w_pos, w_nrm, w_area = self._cylinder_wall(r, half_h)
        pos_list.append(w_pos)
        nrm_list.append(w_nrm)
        area_list.append(w_area)

        # Top (+Z) and bottom (-Z) circular caps
        n_r = _subdiv_count(r, self.target_patch_size, max(2, self.min_subdiv // 2), self.max_subdiv)
        r_edges = np.linspace(0.0, r, n_r + 1)
        cap_pts_xy: list[np.ndarray] = []
        cap_areas: list[np.ndarray] = []
        for k in range(n_r):
            r0, r1 = r_edges[k], r_edges[k + 1]
            r_mid = 0.5 * (r0 + r1)
            n_phi = _subdiv_count(
                2.0 * math.pi * r_mid,
                self.target_patch_size,
                max(8, self.min_subdiv),
                2 * self.max_subdiv,
            )
            dphi = (2.0 * math.pi) / n_phi
            # Exact centroid radius for an annular sector
            r_cent = (2.0 / 3.0) * (r1**3 - r0**3) / (r1**2 - r0**2)
            if dphi < math.pi:
                r_cent *= math.sin(0.5 * dphi) / (0.5 * dphi)
            phis = np.linspace(0.5 * dphi, 2.0 * math.pi - 0.5 * dphi, n_phi)
            cap_pts_xy.append(np.column_stack([r_cent * np.cos(phis), r_cent * np.sin(phis)]))
            sec_area = 0.5 * (r1**2 - r0**2) * dphi
            cap_areas.append(np.full(n_phi, sec_area, dtype=np.float64))

        xy = np.vstack(cap_pts_xy)
        c_area = np.concatenate(cap_areas)
        n_cap = xy.shape[0]
        for sign in (1.0, -1.0):
            pos_list.append(np.column_stack([xy, np.full(n_cap, sign * half_h)]))
            nrm_list.append(np.tile([0.0, 0.0, sign], (n_cap, 1)))
            area_list.append(c_area)

        return np.vstack(pos_list), np.vstack(nrm_list), np.concatenate(area_list)

    def _sphere_zone(
        self,
        r: float,
        theta_min: float,
        theta_max: float,
        z_offset: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arc_len = r * (theta_max - theta_min)
        n_theta = _subdiv_count(
            arc_len, self.target_patch_size, max(3, self.min_subdiv // 2), self.max_subdiv
        )
        theta_edges = np.linspace(theta_min, theta_max, n_theta + 1)

        pos_list, nrm_list, area_list = [], [], []
        for i in range(n_theta):
            t0, t1 = theta_edges[i], theta_edges[i + 1]
            t_mid = 0.5 * (t0 + t1)
            ring_circ = 2.0 * math.pi * r * math.sin(t_mid)
            n_phi = _subdiv_count(
                ring_circ, self.target_patch_size, max(6, self.min_subdiv), 2 * self.max_subdiv
            )
            dphi = (2.0 * math.pi) / n_phi
            phis = np.linspace(0.5 * dphi, 2.0 * math.pi - 0.5 * dphi, n_phi)
            sin_t = math.sin(t_mid)
            cos_t = math.cos(t_mid)
            nx = sin_t * np.cos(phis)
            ny = sin_t * np.sin(phis)
            nz = np.full(n_phi, cos_t, dtype=np.float64)
            nrm = np.column_stack([nx, ny, nz])
            pos = r * nrm
            pos[:, 2] += z_offset
            patch_area = (r**2) * dphi * (math.cos(t0) - math.cos(t1))
            pos_list.append(pos)
            nrm_list.append(nrm)
            area_list.append(np.full(n_phi, patch_area, dtype=np.float64))

        return np.vstack(pos_list), np.vstack(nrm_list), np.concatenate(area_list)

    def _discretize_sphere(
        self, r: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if r <= 0.0:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,))
        return self._sphere_zone(r, 0.0, math.pi, z_offset=0.0)

    def _discretize_capsule(
        self, r: float, half_h: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if r <= 0.0:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,))
        pos_list, nrm_list, area_list = [], [], []
        if half_h > 1e-12:
            w_pos, w_nrm, w_area = self._cylinder_wall(r, half_h)
            pos_list.append(w_pos)
            nrm_list.append(w_nrm)
            area_list.append(w_area)

        top_pos, top_nrm, top_area = self._sphere_zone(
            r, 0.0, 0.5 * math.pi, z_offset=half_h
        )
        bot_pos, bot_nrm, bot_area = self._sphere_zone(
            r, 0.5 * math.pi, math.pi, z_offset=-half_h
        )
        pos_list.extend([top_pos, bot_pos])
        nrm_list.extend([top_nrm, bot_nrm])
        area_list.extend([top_area, bot_area])
        return np.vstack(pos_list), np.vstack(nrm_list), np.concatenate(area_list)

    def _discretize_ellipsoid(
        self, size: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a, b, c = float(size[0]), float(size[1]), float(size[2])
        if a <= 0.0 or b <= 0.0 or c <= 0.0:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,))

        max_axis = max(a, b, c)
        n_theta = _subdiv_count(
            math.pi * max_axis, self.target_patch_size, max(6, self.min_subdiv), 2 * self.max_subdiv
        )
        theta_edges = np.linspace(0.0, math.pi, n_theta + 1)

        # 2-point Gauss-Legendre nodes/weights on [-1, 1]
        gp = np.array([-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)])
        pos_list, nrm_list, area_list = [], [], []

        for i in range(n_theta):
            t0, t1 = theta_edges[i], theta_edges[i + 1]
            t_mid = 0.5 * (t0 + t1)
            dt = t1 - t0
            ring_len = 2.0 * math.pi * max(a, b) * math.sin(t_mid)
            n_phi = _subdiv_count(
                ring_len, self.target_patch_size, max(6, self.min_subdiv), 2 * self.max_subdiv
            )
            phi_edges = np.linspace(0.0, 2.0 * math.pi, n_phi + 1)
            dphi = (2.0 * math.pi) / n_phi
            phi_mids = 0.5 * (phi_edges[:-1] + phi_edges[1:])

            # Patch centers and outward normals
            sin_tm = math.sin(t_mid)
            cos_tm = math.cos(t_mid)
            px = a * sin_tm * np.cos(phi_mids)
            py = b * sin_tm * np.sin(phi_mids)
            pz = np.full(n_phi, c * cos_tm)
            pos = np.column_stack([px, py, pz])
            grad = np.column_stack([px / (a * a), py / (b * b), pz / (c * c)])
            gnorm = np.linalg.norm(grad, axis=1, keepdims=True)
            nrm = grad / np.maximum(gnorm, 1e-12)

            # 2x2 Gauss quadrature for exact surface area of each cell
            t_gauss = t_mid + 0.5 * dt * gp  # (2,)
            p_gauss = phi_mids[:, None] + 0.5 * dphi * gp[None, :]  # (n_phi, 2)
            cell_area = np.zeros(n_phi, dtype=np.float64)
            for tg in t_gauss:
                st = math.sin(tg)
                ct = math.cos(tg)
                for pg_idx in range(2):
                    pg = p_gauss[:, pg_idx]
                    cp = np.cos(pg)
                    sp = np.sin(pg)
                    jac = st * np.sqrt(
                        (b * c * st * cp) ** 2
                        + (a * c * st * sp) ** 2
                        + (a * b * ct) ** 2
                    )
                    cell_area += jac * (0.25 * dt * dphi)

            pos_list.append(pos)
            nrm_list.append(nrm)
            area_list.append(cell_area)

        return np.vstack(pos_list), np.vstack(nrm_list), np.concatenate(area_list)

    @staticmethod
    def _is_closed_mesh(faces: np.ndarray) -> bool:
        if faces.shape[0] < 4:
            return False
        edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        edges_sorted = np.sort(edges, axis=1)
        _, counts = np.unique(edges_sorted, axis=0, return_counts=True)
        return bool(np.all(counts >= 2) and np.all(counts % 2 == 0))

    def _discretize_mesh(
        self, model: mujoco.MjModel, mid: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if mid < 0 or mid >= model.nmesh:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,))

        vadr = int(model.mesh_vertadr[mid])
        vnum = int(model.mesh_vertnum[mid])
        fadr = int(model.mesh_faceadr[mid])
        fnum = int(model.mesh_facenum[mid])
        if vnum == 0 or fnum == 0:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,))

        # MuJoCo stores mesh_vert already transformed/scaled into the geom local frame
        verts = model.mesh_vert[vadr : vadr + vnum].astype(np.float64)
        faces = model.mesh_face[fadr : fadr + fnum].astype(np.int64)

        if self._is_closed_mesh(faces):
            vc = verts - np.mean(verts, axis=0, keepdims=True)
            tv0 = vc[faces[:, 0]]
            tv1 = vc[faces[:, 1]]
            tv2 = vc[faces[:, 2]]
            signed_vol = float(np.sum(np.einsum("ij,ij->i", tv0, np.cross(tv1, tv2))) / 6.0)
            if signed_vol < -1e-12:
                faces = faces[:, [0, 2, 1]]

        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]

        e01 = np.linalg.norm(v1 - v0, axis=1)
        e12 = np.linalg.norm(v2 - v1, axis=1)
        e20 = np.linalg.norm(v0 - v2, axis=1)
        max_edge = np.maximum(e01, np.maximum(e12, e20))
        cross_prod = np.cross(v1 - v0, v2 - v0)
        tri_norm_len = np.linalg.norm(cross_prod, axis=1)
        valid = tri_norm_len > 2.0e-12
        if not np.any(valid):
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,))

        v0 = v0[valid]
        v1 = v1[valid]
        v2 = v2[valid]
        max_edge = max_edge[valid]
        tri_normals = cross_prod[valid] / tri_norm_len[valid, None]
        tri_areas = 0.5 * tri_norm_len[valid]

        k_arr = np.clip(
            np.ceil(max_edge / self.target_patch_size).astype(np.int32),
            1,
            self.max_tri_subdiv,
        )

        pos_list, nrm_list, area_list = [], [], []
        for k in np.unique(k_arr):
            mask = k_arr == k
            sv0 = v0[mask]
            sv1 = v1[mask]
            sv2 = v2[mask]
            snrm = tri_normals[mask]
            sarea = tri_areas[mask]

            if k == 1:
                pos_list.append((sv0 + sv1 + sv2) / 3.0)
                nrm_list.append(snrm)
                area_list.append(sarea)
                continue

            # Compute barycentric centroids of all k^2 uniform sub-triangles
            bary_list = []
            kf = float(k)
            for i in range(int(k)):
                for j in range(int(k) - i):
                    # Upward sub-triangle centroid in barycentric (u, v, w)
                    u_c = (i + 1.0 / 3.0) / kf
                    v_c = (j + 1.0 / 3.0) / kf
                    w_c = 1.0 - u_c - v_c
                    bary_list.append((w_c, u_c, v_c))
                    if i + j + 1 < int(k):
                        # Inverted sub-triangle centroid
                        u_d = (i + 2.0 / 3.0) / kf
                        v_d = (j + 2.0 / 3.0) / kf
                        w_d = 1.0 - u_d - v_d
                        bary_list.append((w_d, u_d, v_d))

            bary = np.asarray(bary_list, dtype=np.float64)  # (k^2, 3)
            # (M, k^2, 3) -> (M * k^2, 3)
            pts = (
                sv0[:, None, :] * bary[None, :, 0:1]
                + sv1[:, None, :] * bary[None, :, 1:2]
                + sv2[:, None, :] * bary[None, :, 2:3]
            ).reshape(-1, 3)
            nsub = bary.shape[0]
            pos_list.append(pts)
            nrm_list.append(np.repeat(snrm, nsub, axis=0))
            area_list.append(np.repeat(sarea / float(nsub), nsub))

        return np.vstack(pos_list), np.vstack(nrm_list), np.concatenate(area_list)
