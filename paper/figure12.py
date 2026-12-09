"""Figure 12: per-class fractional cover maps for the FC-A scene (was FC-8), conditional
(top row) vs global (bottom row) E(MC)^2, one shared color scale, with the
RGB quicklook as the left column.

Needs pipeline/s05_scene.py FC-A (granule download required, see README).
Writes figures/figure12_fraction_cover_comparison.png (other scenes get a _<scene> suffix).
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
    name = (f"figure12_fraction_cover_comparison{sfx}.png" if a.scene == "FC-A"
            else f"figure12_fraction_cover_comparison_{a.scene}{sfx}.png")
    S.fraction_cover_comparison([s["cond"], s["full"]], ["Conditional unmixing", "Global unmixing"], C.fig_path(name),
                                rgb=s["rgb"])
    print("saved", C.fig_path(name))
