"""Stage 5: run a crop of an EMIT L2A RFL scene through SpecTf + E(MC)^2.

Mirrors EMIT-FC scenes/run_scene.py: crop in sensor geometry, drop bad bands,
classify valid pixels with SpecTf at the sim-test (F1-opt) thresholds
(conditional unmixing always uses SpecTf, never the MLP), then unmix
every valid pixel globally (all classes) and conditionally (predicted classes;
pixels with no predicted class are left unprocessed -> NaN, as run_scene did).

Writes outputs/scenes/<name>/{fraction_map.npy, fraction_map_full.npy,
rgb_quicklook.npy, class_probabilities.npy, scene_meta.json}.

Scenes are configured in configs/scenes.yaml. The granule is downloaded into
the persistent cache on first use (pipeline/emit_download.py, Earthdata login).
Every step caches its result, so an interrupted run resumes where it stopped. Usage:  python pipeline/s05_scene.py FC-8
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C
from pipeline.emit_download import granule_path

RGB_IDX = [39, 24, 14]   # ~650/560/490 nm on the 285-band grid
BAD_BANDS = [[0, 440], [1310, 1490], [1770, 2050], [2440, 2880]]


def scene_config(name):
    with open(C.PAPER_DIR / "configs" / "scenes.yaml") as f:
        cfg = yaml.safe_load(f)[name]
    cfg["nc_file"] = granule_path(name)   # cached; downloads from LP DAAC on first use
    return cfg


def crop_bounds(nrow, ncol, size, origin):
    h, w = (size, size) if np.isscalar(size) else size
    h, w = min(h, nrow), min(w, ncol)
    r0, c0 = origin if origin is not None else ((nrow - h) // 2, (ncol - w) // 2)
    r0, c0 = int(np.clip(r0, 0, nrow - h)), int(np.clip(c0, 0, ncol - w))
    return r0, r0 + h, c0, c0 + w


def clahe_stretch(rgb, clip_limit=5.0, tile=(8, 8)):
    """Per-band min-max + CLAHE (EMIT-FC plot_scene._clahe_stretch)."""
    import cv2
    rgb = rgb.astype(np.float32).copy()
    mins, maxs = np.nanmin(rgb, axis=(0, 1)), np.nanmax(rgb, axis=(0, 1))
    span = np.where(maxs - mins == 0, 1, maxs - mins)
    rgb = np.nan_to_num(np.clip((rgb - mins) / span * 255, 0, 255)).astype("uint8")
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
    for b in range(3):
        rgb[..., b] = clahe.apply(rgb[..., b])
    return rgb.astype(np.float32) / 255.0


def main(name, n_jobs=None, chunk=5000, sim_thresholds=False):
    cfg = scene_config(name)
    out = C.out_path("scenes", name, "x").parent
    weights = str(C.CFG["spectf"]["weights"])
    meta_path = out / "scene_meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()).get("spectf_weights", weights) != weights:
        raise SystemExit(f"{out} was made with different SpecTf weights; delete it to rerun.")
    ds = xr.open_dataset(cfg["nc_file"])
    wl = xr.open_dataset(cfg["nc_file"], group="sensor_band_parameters")["wavelengths"].values
    rfl = ds["reflectance"]
    r0, r1, c0, c1 = crop_bounds(*rfl.shape[:2], cfg["crop_size"], cfg.get("crop_origin"))
    if meta_path.exists() and json.loads(meta_path.read_text()).get("crop_bounds", [r0, r1, c0, c1]) != [r0, r1, c0, c1]:
        raise SystemExit(f"{out} was made with a different crop; delete it to rerun.")
    cube = rfl[r0:r1, c0:c1].values          # read only the crop
    h, w, _ = cube.shape
    good = np.ones(len(wl), bool)
    for lo, hi in BAD_BANDS:
        good &= ~((wl >= lo) & (wl <= hi))
    flat = cube.reshape(-1, cube.shape[-1])[:, good].astype(np.float32)
    valid = ~np.any(flat <= -9990, axis=1) & ~np.all(flat == 0, axis=1) & np.all(np.isfinite(flat), axis=1)
    print(f"{name}: crop [{r0}:{r1}, {c0}:{c1}] -> {h}x{w}, {valid.sum()} valid px, {good.sum()} bands")

    np.save(out / "rgb_quicklook.npy", clahe_stretch(cube[:, :, RGB_IDX]))
    thr = C.load_preds("spectf", "sim_test")["thresholds"].copy()   # sim-test F1-optimal (s02)
    # Optional per-scene overrides (scenes.yaml `threshold_overrides: {class: thr}`), scene figures only.
    # Overridden runs get their own conditional SMA cache dir, so switching back reuses the old one.
    # sim_thresholds=True ignores the overrides and writes fraction_map_simthr.npy
    # (scene_meta.json is left describing the configured run).
    overrides = {} if sim_thresholds else (cfg.get("threshold_overrides") or {})
    for k, v in overrides.items():
        thr[C.CLASSES.index(k)] = v
    cond_dir = "sma_conditional" + "".join(f"_{k}{v:g}" for k, v in sorted(overrides.items()))
    if not sim_thresholds:
        meta_path.write_text(json.dumps(
            dict(nc_file=str(cfg["nc_file"]), crop_bounds=[r0, r1, c0, c1], spectf_weights=weights,
                 thresholds=dict(zip(C.CLASSES, map(float, thr))), threshold_overrides=overrides,
                 conditional_dir=cond_dir), indent=2))
    if overrides:
        print(f"{name}: threshold overrides {overrides}", flush=True)

    prob_file = out / "class_probabilities.npy"
    if prob_file.exists():
        probs = np.load(prob_file).reshape(len(flat), -1)
    else:
        model, device = C.load_spectf(wl[good])
        probs = np.zeros((len(flat), len(C.CLASSES)), np.float32)
        probs[valid] = C.predict_spectf(model, device, flat[valid])
        np.save(prob_file, probs.reshape(h, w, -1))
        del model
    presence = (probs >= thr[None]) & valid[:, None]
    print(f"{name}: SpecTf presence rate", dict(zip(C.CLASSES, presence[valid].mean(0).round(3))), flush=True)

    truth = np.zeros((len(flat), len(C.CLASSES)))
    full = np.full((len(flat), len(C.CLASSES)), np.nan)
    idx = np.flatnonzero(valid)
    full[idx] = C.run_sma(flat[idx], wl[good], truth[idx], out / "sma_global", n_jobs=n_jobs, chunk=chunk)
    np.save(out / "fraction_map_full.npy", full.reshape(h, w, -1))

    cond = np.full_like(full, np.nan)
    idx = np.flatnonzero(presence.any(1))
    cond[idx] = C.run_sma(flat[idx], wl[good], truth[idx], out / cond_dir,
                          subsets=C.subsets_from_presence(presence[idx]), n_jobs=n_jobs, chunk=chunk)
    np.save(out / ("fraction_map_simthr.npy" if sim_thresholds else "fraction_map.npy"), cond.reshape(h, w, -1))
    print(f"{name}: {len(idx)} px with >=1 detected class; done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="scene key in configs/scenes.yaml, e.g. FC-8")
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=5000,
                    help="pixels per Julia process; finished chunks are kept, so a rerun resumes")
    ap.add_argument("--sim-thresholds", action="store_true",
                    help="ignore scenes.yaml threshold_overrides; write fraction_map_simthr.npy")
    args = ap.parse_args()
    main(args.name, args.n_jobs, args.chunk, args.sim_thresholds)
