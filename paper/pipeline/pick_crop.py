"""Pick a scene crop (crop_origin / crop_size for configs/scenes.yaml) from the
EMIT L2A browse quicklook PNG, without downloading the reflectance granule.

The L2A browse PNG is published publicly by LP DAAC (no Earthdata login) and is in
sensor geometry at full resolution (downtrack x crosstrack, same shape as the
reflectance cube), so PNG pixel (row, col) == scenes.yaml crop_origin [row, col].
The PNG is cached under <granule_cache>/../emit_quicklooks/<GranuleUR>/.

Usage:
    # full scene with a 100-px grid, lower half shaded, and the candidate box
    python pipeline/pick_crop.py emit20250128t190531 --size 500 --origin 1400,300

    # interactive: click to place the box, arrows nudge, +/- resize, p prints yaml,
    # close the window to save the figure and print the yaml
    python pipeline/pick_crop.py emit20250128t190531 --size 500 --click

Writes outputs/figures/crop_pick_<timestamp>.png (full scene + box, and the zoomed crop).
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C
from pipeline.emit_download import CMR, timestamp


def quicklook(fid):
    """-> (GranuleUR, path to the cached L2A browse PNG)."""
    pat = f"EMIT_L2A_RFL_001_{timestamp(fid)}*"
    r = requests.get(CMR, params={"short_name": "EMITL2ARFL", "readable_granule_name": pat,
                                  "options[readable_granule_name][pattern]": "true"}, timeout=60)
    r.raise_for_status()
    items = r.json()["items"]
    if len(items) != 1:
        raise SystemExit(f"{fid}: CMR returned {len(items)} EMITL2ARFL granules for {pat}")
    u = items[0]["umm"]
    gid = u["GranuleUR"]
    d = Path(C.CFG["granule_cache"]).parent / "emit_quicklooks" / gid
    p = d / f"{gid}.png"
    if not p.exists() or p.stat().st_size == 0:
        url = next(x["URL"] for x in u["RelatedUrls"]
                   if x["URL"].startswith("https") and x["URL"].endswith(f"{gid}.png"))
        d.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        p.write_bytes(resp.content)
    return gid, p


def clamp(origin, size, shape):
    h, w = size
    r0 = int(np.clip(origin[0], 0, shape[0] - h))
    c0 = int(np.clip(origin[1], 0, shape[1] - w))
    return r0, c0


def plot(img, gid, origin, size, half, out, grid=100):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    (r0, c0), (h, w) = origin, size
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 9), gridspec_kw=dict(width_ratios=[1, 1.4]))
    a.imshow(img, interpolation="nearest")
    a.set_xticks(np.arange(0, img.shape[1], grid * 2)), a.set_yticks(np.arange(0, img.shape[0], grid * 2))
    a.set_xticks(np.arange(0, img.shape[1], grid), minor=True)
    a.set_yticks(np.arange(0, img.shape[0], grid), minor=True)
    a.grid(which="both", color="yellow", lw=0.3, alpha=0.5)
    a.tick_params(labelsize=7)
    a.set_xlabel("crosstrack (col)"), a.set_ylabel("downtrack (row)")
    if half:
        mid = img.shape[0] // 2
        a.axhline(mid, color="cyan", lw=1, ls="--")
        a.axhspan(0, mid, color="black", alpha=0.35) if half == "lower" else \
            a.axhspan(mid, img.shape[0], color="black", alpha=0.35)
    a.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), w, h, fill=False, ec="red", lw=1.5))
    a.set_title(gid, fontsize=8)
    b.imshow(img[r0:r0 + h, c0:c0 + w], interpolation="nearest")
    b.set_title(f"crop_origin [{r0}, {c0}], crop_size {h if h == w else [h, w]}  "
                f"({h * 60 / 1000:.0f} x {w * 60 / 1000:.0f} km at 60 m)", fontsize=9)
    b.tick_params(labelsize=7)
    fig.tight_layout()
    return fig, a, b


def yaml_snippet(fid, gid, origin, size):
    h, w = size
    return (f"\nscenes.yaml entry:\n\nNEW-SCENE:\n  fid: {fid}\n  granule: {gid}\n"
            f"  crop_size: {h if h == w else [h, w]}\n  crop_origin: [{origin[0]}, {origin[1]}]\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fid", help="EMIT fid or anything containing YYYYMMDDtHHMMSS")
    ap.add_argument("--size", default="500", help="crop size: N or H,W in pixels (default 500)")
    ap.add_argument("--origin", default=None, help="top-left row,col (default: center of --half)")
    ap.add_argument("--half", choices=["lower", "upper", "none"], default="none",
                    help="shade the other half of the PNG. NOTE the PNG is sensor geometry, roughly "
                         "180 deg from north-up for descending-row scenes (emit20250128t190531: row 0 = "
                         "south, col 0 = east), so 'lower half' of a map is usually the PNG's upper half")
    ap.add_argument("--click", action="store_true", help="interactive: click to set the box center")
    a = ap.parse_args()

    gid, png = quicklook(a.fid)
    img = np.asarray(Image.open(png).convert("RGB"))
    s = [int(v) for v in a.size.split(",")]
    size = (s[0], s[0]) if len(s) == 1 else tuple(s)
    half = None if a.half == "none" else a.half
    if a.origin:
        origin = tuple(int(v) for v in a.origin.split(","))
    else:
        rows = {"lower": 3 * img.shape[0] // 4, "upper": img.shape[0] // 4}.get(half, img.shape[0] // 2)
        origin = (rows - size[0] // 2, img.shape[1] // 2 - size[1] // 2)
    origin = clamp(origin, size, img.shape)
    print(f"{gid}: quicklook {png} ({img.shape[0]} rows x {img.shape[1]} cols)")

    if not a.click:
        matplotlib.use("Agg")
    fig, ax_full, ax_crop = plot(img, gid, origin, size, half, None)
    state = dict(origin=origin)

    if a.click:
        import matplotlib.pyplot as plt
        st = dict(origin=list(origin), size=list(size))
        rect = ax_full.patches[-1]

        def redraw():
            (r0, c0), (h, w) = st["origin"], st["size"]
            rect.set_xy((c0 - 0.5, r0 - 0.5)), rect.set_width(w), rect.set_height(h)
            ax_crop.images[0].set_data(img[r0:r0 + h, c0:c0 + w])
            ax_crop.images[0].set_extent((-0.5, w - 0.5, h - 0.5, -0.5))
            ax_crop.set_xlim(-0.5, w - 0.5), ax_crop.set_ylim(h - 0.5, -0.5)
            ax_crop.set_title(f"crop_origin [{r0}, {c0}], crop_size {h if h == w else [h, w]}  "
                              f"({h * 0.06:.0f} x {w * 0.06:.0f} km)", fontsize=9)
            fig.canvas.draw_idle()
            print(f"  crop_origin: [{r0}, {c0}]  crop_size: {h if h == w else [h, w]}", flush=True)

        def place(r0, c0):
            st["origin"] = list(clamp((r0, c0), st["size"], img.shape))
            redraw()

        def onclick(ev):
            if ev.inaxes is ax_full and ev.xdata is not None and ev.button == 1:
                place(int(ev.ydata) - st["size"][0] // 2, int(ev.xdata) - st["size"][1] // 2)

        def onkey(ev):
            k, (r0, c0), (h, w) = ev.key, st["origin"], st["size"]
            step = 50 if k and k.startswith("shift+") else 10
            k = k.replace("shift+", "") if k else k
            moves = {"up": (-step, 0), "down": (step, 0), "left": (0, -step), "right": (0, step)}
            if k in moves:
                place(r0 + moves[k][0], c0 + moves[k][1])
            elif k in ("+", "=", "-", "_"):
                d = 50 if k in ("+", "=") else -50
                cr, cc = r0 + h // 2, c0 + w // 2
                st["size"] = [int(np.clip(h + d, 50, img.shape[0])), int(np.clip(w + d, 50, img.shape[1]))]
                place(cr - st["size"][0] // 2, cc - st["size"][1] // 2)
            elif k == "p":
                print(yaml_snippet(a.fid, gid, st["origin"], st["size"]), flush=True)

        fig.canvas.mpl_connect("button_press_event", onclick)
        fig.canvas.mpl_connect("key_press_event", onkey)
        print("left-click: center box | arrows: nudge 10 px (shift: 50) | +/-: size +-50 px | "
              "p: print yaml | toolbar zoom/pan works too | close window to save")
        redraw()
        plt.show()
        state["origin"], size = tuple(st["origin"]), tuple(st["size"])
        plt.close("all")
        matplotlib.use("Agg", force=True)
        fig, *_ = plot(img, gid, state["origin"], size, half, None)

    out = C.out_path("figures", f"crop_pick_{timestamp(a.fid).lower()}.png")   # tool output, not a paper figure
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    print(yaml_snippet(a.fid, gid, state["origin"], size))


if __name__ == "__main__":
    main()
