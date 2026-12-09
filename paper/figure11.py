"""Figure 11: RGB + classes-per-pixel (fraction > 0.05) under global vs
SpecTf-conditional E(MC)^2 for the FC-A scene (emit20250128t190531, NE Kansas; was FC-8).

Needs pipeline/s05_scene.py FC-A (granule download required, see README).
Writes figures/figure11_num_classes_comparison_fc-a.png.
"""

import argparse

import common as C
import scene_plots as S

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="FC-A")
    ap.add_argument("--sim-thresholds", action="store_true",
                    help="conditional map at the unmodified sim-test thresholds (adds _simthr to the filename)")
    a = ap.parse_args()
    s = S.load_scene(a.scene, a.sim_thresholds)
    sfx = "_simthr" if a.sim_thresholds else ""
    out = C.fig_path(f"figure11_num_classes_comparison_{a.scene.lower()}{sfx}.png")
    S.num_classes_comparison(s["rgb"], [s["full"], s["cond"]], ["Global unmixing", "Conditional unmixing"], out)
    print("saved", out)
