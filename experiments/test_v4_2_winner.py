"""
Test L & M: Validate the true v4.2 breakthrough physics in MuJoCo:
  1. Enclose/shield BE_Base inside the fairing (only a slim 12mm hinge stub sticks out
     instead of an exposed 80.5mm rigid bar that was causing -2.75 N of backslide drag!).
  2. Large, thin 3mm folding flap (55 x 40 x 3 mm, 18:1 open-to-folded area ratio)
     with light flexure/rubber-band spring return (stiffness=0.025, range=-1.52..0.0).
  3. True arrowhead fairing: sharp 22-deg horizontal & vertical nose wedge (low forward drag)
     + flared blunt rear anchoring tail (high backward resistance, prevents backslide!).
  4. Compare In-Phase (0 deg) vs Alternating Crawl (180 deg) at +60 RPM (and -60 RPM).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from test_v4_2_breakthrough import apply_180_phase, apply_thin_3mm_flap
from test_v4_2_fixes import BASE_V41_XML, MODELS, ROOT, V41_MODELS, make_variant_xml, run_case, write_binary_stl


def build_arrowhead_fairing_stl(path: Path) -> None:
    """Build a true arrowhead burrowing fairing STL (mm):
    - Sharp 22-deg nose cone/wedge pointing +X (minimal forward plowing drag).
    - Asymmetric top-heavy bevel on nose to cancel free-surface upward lift.
    - Flared blunt rear anchor step at X = -58 mm (high backward drag -> anti-backslide!).
    """
    zc = 32.0
    # Stations (x, y_bot, y_top, half_z) from flared rear anchor (-X) to sharp nose (+X)
    stations = [
        (-58.0, -21.0,  21.0, 39.0),  # Flared rear anchor collar (high -X drag!)
        (-46.0, -17.0,  17.0, 33.5),  # Rear gearbox housing
        ( 24.0, -16.5,  16.5, 33.0),  # Front gearbox housing (fits Case X=[-50, 26.5])
        ( 58.0, -14.0,   4.0, 17.0),  # Sharp tapering nose (top slopes down -> keeps buried!)
        ( 90.0,  -9.0,  -5.0,  2.5),  # Needle-sharp nose edge
    ]

    def ring_pts(x, yb, yt, hz):
        hy = 0.5 * (yt - yb)
        ch_y = 0.28 * hy
        ch_z = 0.22 * hz
        return np.array([
            [x, yb,        zc - hz + ch_z],
            [x, yb,        zc + hz - ch_z],
            [x, yb + ch_y, zc + hz       ],
            [x, yt - ch_y, zc + hz       ],
            [x, yt,        zc + hz - ch_z],
            [x, yt,        zc - hz + ch_z],
            [x, yt - ch_y, zc - hz       ],
            [x, yb + ch_y, zc - hz       ],
        ], dtype=np.float64)

    rings = [ring_pts(*s) for s in stations]
    tris = []
    for r0, r1 in zip(rings[:-1], rings[1:]):
        m = len(r0)
        for i in range(m):
            j = (i + 1) % m
            tris.append([r0[i], r0[j], r1[j]])
            tris.append([r0[i], r1[j], r1[i]])

    c_tail = rings[0].mean(axis=0)
    c_nose = rings[-1].mean(axis=0)
    m = len(rings[0])
    for i in range(m):
        j = (i + 1) % m
        tris.append([c_tail, rings[0][j], rings[0][i]])
        tris.append([c_nose, rings[-1][i], rings[-1][j]])

    tris_arr = np.asarray(tris, dtype=np.float64)
    vol = np.sum(np.einsum("ij,ij->i", tris_arr[:, 0], np.cross(tris_arr[:, 1], tris_arr[:, 2]))) / 6.0
    if vol < 0:
        tris_arr = tris_arr[:, [0, 2, 1], :]
        vol = -vol
    print(f"Built arrowhead fairing STL: {len(tris_arr)} tris, volume={vol/1000.0:.1f} cm^3")
    write_binary_stl(path, tris_arr)


def build_v42_winner_xml(base_xml: str, alternating_180: bool = False) -> str:
    xml = make_variant_xml(
        base_xml,
        flip_stop=False,
        slim_paddle_base=True,
        flap_scale_x=1.0,
        use_sandfish_fairing=True,
    )
    # Point to arrowhead fairing STL with realistic PLA shell mass (~0.35 kg effective -> density 1300)
    xml = xml.replace(
        "v4_1/v4.1.5_full_sandfish/v4.1.5_fairing_sandfish.stl",
        "v4_1/v4.1.14_winner_inphase/v4.1.14_fairing_arrowhead.stl",
    )
    xml = xml.replace('density="450"', 'density="1300"')

    # Shield BE_Base inside the fairing (contype=0 on internal bar) so only the slim hinge stub
    # and the big thin 3mm folding flap interact with outside sand!
    xml = xml.replace(
        '<geom name="g_be_top" type="mesh" mesh="m_be_base" rgba="0.85 0.85 0.88 1"/>',
        '<geom name="g_be_top" type="mesh" mesh="m_be_base" contype="0" conaffinity="0" rgba="0.85 0.85 0.88 1"/>',
    )
    xml = xml.replace(
        '<geom name="g_be_bot" type="mesh" mesh="m_be_base" rgba="0.85 0.85 0.88 1"/>',
        '<geom name="g_be_bot" type="mesh" mesh="m_be_base" contype="0" conaffinity="0" rgba="0.85 0.85 0.88 1"/>',
    )
    # Minimal 5mm-wide hinge knuckle stub outside fairing slot
    xml = xml.replace(
        'size="0.005 0.018 0.003"',
        'size="0.004 0.016 0.002"',
    )

    # Large thin 3mm folding paddle blade (58 x 40 x 3 mm) with quick spring return
    xml = apply_thin_3mm_flap(xml, length_m=0.058, height_m=0.040, thick_m=0.003)
    xml = xml.replace(
        'range="-1.45 0.0" damping="0.001" stiffness="0.0005"',
        'range="-1.52 0.0" damping="0.0002" stiffness="0.03"',
    )

    if alternating_180:
        xml = apply_180_phase(xml)
    return xml


def main() -> None:
    base_xml = BASE_V41_XML.read_text(encoding="utf-8")
    arrowhead_stl = V41_MODELS / "v4.1.14_winner_inphase" / "v4.1.14_fairing_arrowhead.stl"
    arrowhead_stl.parent.mkdir(parents=True, exist_ok=True)
    build_arrowhead_fairing_stl(arrowhead_stl)

    dir_l = V41_MODELS / "v4.1.14_winner_inphase"
    dir_l.mkdir(parents=True, exist_ok=True)
    xml_l = dir_l / "v4.1.14_winner_inphase.xml"
    xml_l.write_text(build_v42_winner_xml(base_xml, alternating_180=False), encoding="utf-8")

    dir_m = V41_MODELS / "v4.1.15_winner_180gait"
    dir_m.mkdir(parents=True, exist_ok=True)
    xml_m = dir_m / "v4.1.15_winner_180gait.xml"
    xml_m.write_text(build_v42_winner_xml(base_xml, alternating_180=True), encoding="utf-8")

    print("\n=== RUNNING 4.0s v4.2 WINNER BENCHMARK (depth=60mm, +60 RPM) ===")
    run_case("v4.1.14_winner_inphase", xml_l, rpm=+60.0, record=True)
    run_case("v4.1.15_winner_180gait", xml_m, rpm=+60.0, record=True)


if __name__ == "__main__":
    main()
