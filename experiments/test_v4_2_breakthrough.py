"""
Test H / I / J: High-leverage burrowing breakthroughs in MuJoCo:
  - Test H: 180-deg alternating crawl gait (phase-shift Gear_1_2 by pi rad) on v4.1!
  - Test I: Thin 3mm flat folding flap (50x36x3mm) + slim clevis (16:1 open/folded area ratio!)
            + spring return + sandfish fairing (in-phase breaststroke, +60 RPM).
  - Test J: Thin 3mm folding flap + slim clevis + 180-deg alternating gait + improved sandfish
            fairing (records HD video + 4-panel plot of the winner!).
"""

from __future__ import annotations

import math
from pathlib import Path
from test_v4_2_fixes import (
    BASE_V41_XML,
    MODELS,
    ROOT,
    V41_MODELS,
    build_sandfish_fairing_stl,
    make_variant_xml,
    run_case,
)

# Exact 4-bar angles for bottom linkage when Gear_2 is shifted by +180 deg (crank pointing -X):
# A2=(-18,45), C2=(-36,45), B2=A2+(-9,0)=(-27,45) -> dist(C2, B2) = 9.0 mm!
# Isosceles triangle C2-E2-B2: base=9.0 (half=4.5), sides=22.5 -> h = sqrt(22.5^2 - 4.5^2) = 22.0454077 mm
# E2 = (-31.5, 45 + 22.0454)
# CF2 vector C2->E2 = (+4.5, +22.0454) -> alpha_CF = atan2(-22.0454, +4.5) = -1.3694384 rad
# BE2 vector B2->E2 = (-4.5, +22.0454) -> alpha_BE = atan2(-22.0454, -4.5) = -1.7721542 rad
ALPHA_CF_180 = math.atan2(-math.sqrt(22.5**2 - 4.5**2), +4.5)
ALPHA_BE_180 = math.atan2(-math.sqrt(22.5**2 - 4.5**2), -4.5)


def apply_180_phase(xml: str) -> str:
    """Phase-shift bottom linkage (gear_2 / be_bot / cf_bot_arm) by 180 deg (alternating crawl gait)."""
    # Keep gear_2 body orientation, rotate its crank pin B from +0.009 to -0.009 (180 deg!)
    # and adjust initial BE/CF angles + visual AB/gear_2 by pi so loop_bot_E starts with 0 error!
    xml = xml.replace(
        '<geom name="g_ab_bot" type="mesh" mesh="m_ab" pos="0 0.00725 0" contype="0" conaffinity="0" rgba="0.88 0.32 0.24 1"/>',
        '<geom name="g_ab_bot" type="mesh" mesh="m_ab" pos="0 0.00725 0" euler="0 3.14159265 0" contype="0" conaffinity="0" rgba="0.88 0.32 0.24 1"/>',
    )
    xml = xml.replace(
        '<body name="be_bot" pos="0.009 0.01085 0" euler="0 -2.2142974 0">',
        f'<body name="be_bot" pos="-0.009 0.01085 0" euler="0 {ALPHA_BE_180:.7f} 0">',
    )
    xml = xml.replace(
        '<body name="cf_bot_arm" euler="0 -0.9272952 0">',
        f'<body name="cf_bot_arm" euler="0 {ALPHA_CF_180:.7f} 0">',
    )
    return xml


def apply_thin_3mm_flap(xml: str, length_m: float = 0.050, height_m: float = 0.036, thick_m: float = 0.003) -> str:
    """Replace bulky 14.8mm-thick Paddle_Flap STL with a crisp 3mm-thick flat folding blade."""
    hx, hy, hz = length_m / 2.0, height_m / 2.0, thick_m / 2.0
    box_geom = (
        f'<geom name="{{name}}" type="box" pos="{hx:.4f} {hy:.4f} 0.0" '
        f'size="{hx:.4f} {hy:.4f} {hz:.4f}" rgba="0.98 0.72 0.15 1"/>'
    )
    xml = xml.replace(
        '<geom name="g_flap_top" type="mesh" mesh="m_paddle_flap" rgba="0.98 0.72 0.15 1"/>',
        box_geom.format(name="g_flap_top"),
    )
    xml = xml.replace(
        '<geom name="g_flap_bot" type="mesh" mesh="m_paddle_flap" rgba="0.98 0.72 0.15 1"/>',
        box_geom.format(name="g_flap_bot"),
    )
    return xml


def main() -> None:
    base_xml = BASE_V41_XML.read_text(encoding="utf-8")
    sandfish_stl = V41_MODELS / "v4.1.5_full_sandfish" / "v4.1.5_fairing_sandfish.stl"
    sandfish_stl.parent.mkdir(parents=True, exist_ok=True)
    build_sandfish_fairing_stl(sandfish_stl)

    def write_xml(name: str, txt: str) -> Path:
        run_dir = V41_MODELS / name
        run_dir.mkdir(parents=True, exist_ok=True)
        p = run_dir / f"{name}.xml"
        p.write_text(txt, encoding="utf-8")
        return p

    # 180-deg alternating crawl gait on existing v4.1 (zero new parts!)
    xml_h = write_xml("v4.1.10_180gait_v41", apply_180_phase(base_xml))

    # Thin 3mm folding flap (50x36x3mm) + slim clevis + light spring + sandfish fairing (in-phase)
    txt_i = make_variant_xml(
        base_xml, flip_stop=False, slim_paddle_base=True, flap_scale_x=1.0, use_sandfish_fairing=True
    )
    txt_i = txt_i.replace('density="450"', 'density="1100"')
    txt_i = txt_i.replace(
        'range="-1.45 0.0" damping="0.001" stiffness="0.0005"',
        'range="-1.48 0.0" damping="0.0003" stiffness="0.03"',
    )
    txt_i = apply_thin_3mm_flap(txt_i, length_m=0.050, height_m=0.036, thick_m=0.003)
    xml_i = write_xml("v4.1.12_thin3mm_inphase", txt_i)

    # Thin 3mm folding flap + slim clevis + 180-deg alternating gait + sandfish fairing
    txt_j = apply_180_phase(txt_i)
    xml_j = write_xml("v4.1.13_thin3mm_180gait", txt_j)

    # Thin 3mm folding flap + slim clevis + v4.1 ORIGINAL fairing (so we isolate flap gain vs fairing!)
    txt_k = make_variant_xml(
        base_xml, flip_stop=False, slim_paddle_base=True, flap_scale_x=1.0, use_sandfish_fairing=False
    )
    txt_k = txt_k.replace(
        'range="-1.45 0.0" damping="0.001" stiffness="0.0005"',
        'range="-1.48 0.0" damping="0.0003" stiffness="0.03"',
    )
    txt_k = apply_thin_3mm_flap(txt_k, length_m=0.050, height_m=0.036, thick_m=0.003)
    xml_k = write_xml("v4.1.11_thin3mm_v41hull", txt_k)

    print("\n=== RUNNING 4.0s BREAKTHROUGH ABLATION (depth=60mm, +60 RPM) ===")
    s_h = run_case("v4.1.10_180gait_v41", xml_h, rpm=+60.0, record=False)
    s_k = run_case("v4.1.11_thin3mm_v41hull", xml_k, rpm=+60.0, record=False)
    s_i = run_case("v4.1.12_thin3mm_inphase", xml_i, rpm=+60.0, record=True)
    s_j = run_case("v4.1.13_thin3mm_180gait", xml_j, rpm=+60.0, record=True)


if __name__ == "__main__":
    main()
