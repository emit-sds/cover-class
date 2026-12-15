"""Figure 12: per-class fractional cover maps for the FC-A scene (was FC-8), conditional
(top row) vs global (bottom row) E(MC)^2, one shared color scale, with the
RGB quicklook as the left column.

Needs pipeline/s05_scene.py FC-A (granule download required, see README).
Writes figures/figure12_fraction_cover_comparison.png (--scene X: _X suffix).
"""

import argparse

import common as C
import scene_plots as S

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="FC-A")
    a = ap.parse_args()
    s = S.load_scene(a.scene)
    name = ("figure12_fraction_cover_comparison.png" if a.scene == "FC-A"
            else f"figure12_fraction_cover_comparison_{a.scene}.png")
    S.fraction_cover_comparison([s["cond"], s["full"]], ["Conditional unmixing", "Global unmixing"], C.fig_path(name),
                                rgb=s["rgb"])
    print("saved", C.fig_path(name))
