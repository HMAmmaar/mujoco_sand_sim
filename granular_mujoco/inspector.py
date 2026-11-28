"""Model inspection and discretization diagnostic utilities for any MJCF/XML."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import mujoco
import numpy as np

from .discretizer import SUPPORTED_GEOM_TYPES, SurfaceDiscretizer


def inspect_model(
    model: mujoco.MjModel,
    discretizer: Optional[SurfaceDiscretizer] = None,
    target_patch_size: float = 0.015,
    include_bodies: Optional[Sequence[int | str]] = None,
    exclude_bodies: Optional[Sequence[int | str]] = None,
    include_geoms: Optional[Sequence[int | str]] = None,
    exclude_geoms: Optional[Sequence[int | str]] = None,
    ignore_noncolliding: bool = False,
) -> dict[str, Any]:
    """Inspect bodies, geoms, joints, actuators, bounding boxes, and RFT patches."""
    if discretizer is None:
        discretizer = SurfaceDiscretizer(
            target_patch_size=target_patch_size,
            include_bodies=include_bodies,
            exclude_bodies=exclude_bodies,
            include_geoms=include_geoms,
            exclude_geoms=exclude_geoms,
            ignore_noncolliding=ignore_noncolliding,
        )
    else:
        target_patch_size = discretizer.target_patch_size

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    patches = discretizer.discretize(model)

    # Compute world positions of discretized patches for tight bounding boxes
    if patches.num_patches > 0:
        g_xpos = data.geom_xpos[patches.geom_id]
        g_xmat = data.geom_xmat[patches.geom_id].reshape(-1, 3, 3)
        patch_world = g_xpos + np.einsum("nij,nj->ni", g_xmat, patches.local_pos)
    else:
        patch_world = np.zeros((0, 3), dtype=np.float64)

    bodies_info: list[dict[str, Any]] = []
    all_mins: list[np.ndarray] = []
    all_maxs: list[np.ndarray] = []

    for bid in range(1, model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        mass = float(model.body_mass[bid])
        body_geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == bid]

        bmask = patches.body_id == bid
        n_patches = int(np.count_nonzero(bmask))
        b_area = float(np.sum(patches.area[bmask])) if n_patches > 0 else 0.0

        if n_patches > 0:
            pts = patch_world[bmask]
            bmin = np.min(pts, axis=0)
            bmax = np.max(pts, axis=0)
            all_mins.append(bmin)
            all_maxs.append(bmax)
            bbox_size = (bmax - bmin).tolist()
        elif body_geoms:
            gmins = [
                data.geom_xpos[g] - float(model.geom_rbound[g]) for g in body_geoms
            ]
            gmaxs = [
                data.geom_xpos[g] + float(model.geom_rbound[g]) for g in body_geoms
            ]
            bmin = np.min(np.vstack(gmins), axis=0)
            bmax = np.max(np.vstack(gmaxs), axis=0)
            all_mins.append(bmin)
            all_maxs.append(bmax)
            bbox_size = (bmax - bmin).tolist()
        else:
            bbox_size = [0.0, 0.0, 0.0]

        bodies_info.append(
            {
                "id": bid,
                "name": bname,
                "mass_kg": mass,
                "num_geoms": len(body_geoms),
                "rft_patches": n_patches,
                "rft_area_m2": b_area,
                "bbox_size_m": [float(v) for v in bbox_size],
            }
        )

    if all_mins:
        overall_min = np.min(np.vstack(all_mins), axis=0)
        overall_max = np.max(np.vstack(all_maxs), axis=0)
        overall_bbox = (overall_max - overall_min).tolist()
    else:
        overall_min = np.zeros(3)
        overall_max = np.zeros(3)
        overall_bbox = [0.0, 0.0, 0.0]

    geoms_info: list[dict[str, Any]] = []
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        gtype = mujoco.mjtGeom(int(model.geom_type[gid])).name
        colliding = bool(
            int(model.geom_contype[gid]) != 0 or int(model.geom_conaffinity[gid]) != 0
        )
        g_patches = (
            patches.geom_summary[gid]["num_patches"]
            if gid in patches.geom_summary
            else 0
        )
        geoms_info.append(
            {
                "id": gid,
                "name": gname,
                "body_name": bname,
                "type": gtype,
                "colliding": colliding,
                "size": [float(v) for v in model.geom_size[gid]],
                "rft_patches": int(g_patches),
            }
        )

    joints_info: list[dict[str, Any]] = []
    for jid in range(model.njnt):
        bid = int(model.jnt_bodyid[jid])
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        jtype = mujoco.mjtJoint(int(model.jnt_type[jid])).name
        joints_info.append(
            {
                "id": jid,
                "name": jname,
                "body_name": bname,
                "type": jtype,
                "axis": [float(v) for v in model.jnt_axis[jid]],
                "range": [float(v) for v in model.jnt_range[jid]],
                "limited": bool(model.jnt_limited[jid]),
            }
        )

    actuators_info: list[dict[str, Any]] = []
    for aid in range(model.nu):
        aname = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
            or f"actuator_{aid}"
        )
        trntype = int(model.actuator_trntype[aid])
        trnid = int(model.actuator_trnid[aid, 0])
        if trntype in (
            int(mujoco.mjtTrn.mjTRN_JOINT),
            int(mujoco.mjtTrn.mjTRN_JOINTINPARENT),
        ) and trnid >= 0:
            target = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, trnid)
                or f"joint_{trnid}"
            )
        else:
            target = f"trn_{trntype}:{trnid}"
        actuators_info.append(
            {
                "id": aid,
                "name": aname,
                "target": target,
                "ctrlrange": [float(v) for v in model.actuator_ctrlrange[aid]],
                "ctrllimited": bool(model.actuator_ctrllimited[aid]),
                "forcerange": [float(v) for v in model.actuator_forcerange[aid]],
            }
        )

    warnings: list[str] = []
    if patches.num_patches == 0:
        warnings.append(
            "No geoms were discretized into RFT patches. Check body/geom filters or geom types."
        )

    for b in bodies_info:
        rp = b["rft_patches"]
        max_dim = max(b["bbox_size_m"])
        if 0 < rp < 6:
            warnings.append(
                f"Body {b['name']!r} has only {rp} RFT patches (< 6); consider a smaller --patch-size."
            )
        if rp > 0 and max_dim > 0.0 and target_patch_size > 0.35 * max_dim:
            warnings.append(
                f"target_patch_size ({target_patch_size:.4g} m) is large relative to body "
                f"{b['name']!r} max dimension ({max_dim:.4g} m); suggest <= {0.15 * max_dim:.4g} m."
            )
        if rp == 0 and b["mass_kg"] > 0.0 and b["num_geoms"] > 0:
            has_supported = any(
                int(model.geom_bodyid[g]) == b["id"]
                and int(model.geom_type[g]) in SUPPORTED_GEOM_TYPES
                for g in range(model.ngeom)
            )
            if has_supported:
                warnings.append(
                    f"Dynamic body {b['name']!r} has mass {b['mass_kg']:.3g} kg but 0 RFT patches (filtered out)."
                )

    total_mass = float(np.sum(model.body_mass[1:])) if model.nbody > 1 else 0.0
    return {
        "overview": {
            "nbodies": int(model.nbody - 1),
            "ngeoms": int(model.ngeom),
            "njoints": int(model.njnt),
            "nactuators": int(model.nu),
            "total_mass_kg": total_mass,
            "total_rft_patches": int(patches.num_patches),
            "total_rft_area_m2": float(patches.total_area),
            "target_patch_size_m": float(target_patch_size),
            "bbox_min_m": [float(v) for v in overall_min],
            "bbox_max_m": [float(v) for v in overall_max],
            "bbox_size_m": [float(v) for v in overall_bbox],
            "gravity_mps2": [float(v) for v in model.opt.gravity],
            "timestep_s": float(model.opt.timestep),
        },
        "bodies": bodies_info,
        "geoms": geoms_info,
        "joints": joints_info,
        "actuators": actuators_info,
        "warnings": warnings,
    }


def format_inspection_report(report: dict[str, Any]) -> str:
    """Format an ``inspect_model`` dictionary into readable ASCII tables."""
    ov = report["overview"]
    lines: list[str] = []
    lines.append("=== Model Overview ===")
    lines.append(
        f"Bodies (non-world): {ov['nbodies']} | Geoms: {ov['ngeoms']} | "
        f"Joints: {ov['njoints']} | Actuators: {ov['nactuators']}"
    )
    lines.append(
        f"Total Mass: {ov['total_mass_kg']:.4f} kg | "
        f"RFT Patches: {ov['total_rft_patches']} | "
        f"RFT Area: {ov['total_rft_area_m2']:.5f} m^2 | "
        f"Patch Size: {ov['target_patch_size_m']:.4f} m"
    )
    bx = ov["bbox_size_m"]
    lines.append(
        f"Bounding Box (m): {bx[0]:.4f} x {bx[1]:.4f} x {bx[2]:.4f} | "
        f"Gravity: {ov['gravity_mps2']} | dt: {ov['timestep_s']}"
    )

    lines.append("\n=== Bodies ===")
    lines.append(
        f"{'ID':>3}  {'Name':<22} {'Mass(kg)':>9} {'Geoms':>5} {'Patches':>8} {'Area(m2)':>10}  {'BBox (X x Y x Z m)'}"
    )
    for b in report["bodies"]:
        bb = b["bbox_size_m"]
        lines.append(
            f"{b['id']:>3}  {b['name']:<22} {b['mass_kg']:>9.4f} {b['num_geoms']:>5} "
            f"{b['rft_patches']:>8} {b['rft_area_m2']:>10.5f}  "
            f"{bb[0]:.3f} x {bb[1]:.3f} x {bb[2]:.3f}"
        )

    lines.append("\n=== Geoms ===")
    lines.append(
        f"{'ID':>3}  {'Name':<22} {'Body':<18} {'Type':<14} {'Coll':>5} {'Patches':>8}"
    )
    for g in report["geoms"]:
        lines.append(
            f"{g['id']:>3}  {g['name']:<22} {g['body_name']:<18} {g['type']:<14} "
            f"{'yes' if g['colliding'] else 'no':>5} {g['rft_patches']:>8}"
        )

    lines.append("\n=== Joints ===")
    if report["joints"]:
        lines.append(f"{'ID':>3}  {'Name':<22} {'Body':<18} {'Type':<12} {'Range'}")
        for j in report["joints"]:
            rng = f"{j['range'][0]:.3f}..{j['range'][1]:.3f}" if j["limited"] else "unlimited"
            lines.append(
                f"{j['id']:>3}  {j['name']:<22} {j['body_name']:<18} {j['type']:<12} {rng}"
            )
    else:
        lines.append("  (none)")

    lines.append("\n=== Actuators ===")
    if report["actuators"]:
        lines.append(f"{'ID':>3}  {'Name':<22} {'Target':<20} {'CtrlRange'}")
        for a in report["actuators"]:
            cr = (
                f"{a['ctrlrange'][0]:.3f}..{a['ctrlrange'][1]:.3f}"
                if a["ctrllimited"]
                else "unlimited"
            )
            lines.append(f"{a['id']:>3}  {a['name']:<22} {a['target']:<20} {cr}")
    else:
        lines.append("  (none)")

    if report["warnings"]:
        lines.append("\n=== Warnings ===")
        for w in report["warnings"]:
            lines.append(f"  [!] {w}")

    return "\n".join(lines)
