# Manuscript reproduction: v2 simulator + SpecTf

Regenerates the tables and figures of *Fractional Cover Estimation from Imaging
Spectroscopy with Machine Learning Informed Conditional Unmixing* (`ref/latex`)
with the **v2 specmix simulator** (`../src/specmix`), the **existing SpecTf
label-query checkpoint** (`spectf_decoder_v4/model_epoch400.pth`, Fresnel sun+sky glint, not retrained),
and **MLP-NPV retrained** on v2. It ports the relevant parts of
`EMIT-FC/frac-cover` (Y. Marchetti), which depended on the old `cover_class`
simulator.

`tables/RESULTS.md` is a side-by-side of the manuscript numbers and the
regenerated ones.

## Setup

```bash
mamba activate spectf
pip install seaborn opencv-python-headless       # figures 7/8, scene RGB
```

E(MC)^2 runs `julia/unmix_pipeline_v2.jl` (Marchetti's script) on the
`add_spec_res` branch of her SpectralUnmixing.jl fork. The upstream emit-sds
release has a different API. Paths are set in `configs/paper.yaml`.
See `julia/fork.md` for how the fork differs and what switching to upstream would take.

```bash
cd ~/Documents/EMIT/tools
curl -LO https://julialang-s3.julialang.org/bin/mac/aarch64/1.10/julia-1.10.5-macaarch64.tar.gz && tar xzf julia-1.10.5-macaarch64.tar.gz
git clone -b add_spec_res https://github.com/marchett2/SpectralUnmixing SpectralUnmixing-marchett
cd SpectralUnmixing-marchett
JULIA_DEPOT_PATH=../julia-depot ../julia-1.10.5/bin/julia --project=. \
  -e 'using Pkg; Pkg.instantiate(); Pkg.add(["ProgressMeter","JSON"])'
```

## Run

`./run_all.sh` runs everything that does not need an EMIT scene, in about
1.5 h on an M-series laptop. Each pipeline stage caches its results in
`outputs/`; delete a stage's outputs to recompute it.

| Stage | Produces |
|---|---|
| `pipeline/s01_make_data.py` | 10k held-out sim test set (val endmember split, seed 43), stratified forced-fraction set (5 classes x 20 bins x 1000), and the SMA library (v2-subsampled train-split endmembers: soil 80, pv 40, npv 40, snow+ice 50, water 50) |
| `pipeline/s02_spectf.py` | SpecTf probabilities and sim-test thresholds (see Conventions) |
| `pipeline/s03_train_mlp.py` | MLP-NPV trained over 10 CV seeds; picks the seed whose sim mean F1 is closest to the median |
| `pipeline/s04_sma.py` | E(MC)^2 `nmc30_nend25_bvls`, global plus SpecTf- and MLP-conditional, on sim test and OOD |
| `pipeline/emit_download.py [names]` | EMIT L2A RFL granules via CMR + Earthdata login, into the persistent granule cache |
| `pipeline/s05_scene.py <name>` | Scene crop: SpecTf, then global and SpecTf-conditional E(MC)^2 (`configs/scenes.yaml`) |
| `pipeline/s06_logit_thresholds.py` | Optional: F1 thresholds picked on logits instead of probabilities |

| Script | Manuscript item | Output (`figures/`) | Manuscript file (`ref/latex/Figures/`) | EMIT-FC source |
|---|---|---|---|---|
| `figure1.py` | Fig 1, FC-4 global unmixing (scene) | `figure1_fraction_cover_full_FC-4.png` | `fraction_cover_full_FC-4.png` | `scenes/plot_scene.py` |
| `figure2.py` | Fig 2, pipeline diagram (static) | `figure2_conditional_unmixing_pipeline_v4.pdf` | `conditional_unmixing_pipeline_v4.pdf` | `paper/make_pipeline_figure.py` |
| `figure3.py` | Fig 3, reduced library | `figure3_reduced_library.pdf` | `reduced_library.pdf` | `scripts/plot_reduced_library.py` |
| `figure4.py` | Fig 4, simulated spectra | `figure4_simulated_spectra.png` | `sim_spectra_seed6.png` | `scripts/plot_simulated_examples.py` |
| `figure5.py` | Fig 5, MLP architecture (static) | `figure5_mlp_npv_architecture.png` | `mlp_npv_architecture.png` | `paper/mlp_npv_diagram.py` |
| `figure5b.py` | New: SpecTf label-query architecture (not yet in the tex) | `figure5b_spectf_architecture.png` | | new (sizes from `configs/spectf_model_config.yaml` + checkpoint) |
| `figure6.py` | Fig 6, polygon FC-35 (scene, no model) | `figure6_polygon_FC-35.pdf` | `polygon_FC-35.pdf` | `paper/polygon_figure.py` |
| `figure7.py` | Fig 7, t-SNE | `figure7_tsne_class_colored.png` | `tsne_class_colored.png` | `scripts/tsne_comparison.py` |
| `figure8.py` | Fig 8a/b, soil/NPV t-SNE and k-NN coverage | `figure8a_tsne_soil_npv_real_only.png`, `figure8b_class_coverage_heatmap_ood.png` | `tsne_soil_npv_real_only.png`, `class_coverage_heatmap_ood.png` | `scripts/tsne_comparison.py` |
| `figure9.py` | Fig 9, TPR vs fraction | `figure9_tpr_by_fraction.pdf` | `tpr_by_fraction.pdf` | `scripts/plot_tpr_by_fraction.py` |
| `figure10.py` | Fig 10 and the Sec 4.3 numbers | `figure10_sma_ood_class_count.png` | `sma_ood_class_count_figure.png` | `scripts/compare_sma.py` (`plot_class_count_figure`) |
| `figure11.py` | Fig 11, FC-A classes per pixel (scene; was FC-8) | `figure11_num_classes_comparison_fc-a.png` | `num_classes_comparison_fc-8.png` | `scenes/plot_scene.py` |
| `figure12.py` | Fig 12, FC-A fraction maps (scene; was FC-8) | `figure12_fraction_cover_comparison.png` | `fraction_cover_comparison.png` | `scenes/plot_scene.py` |
| `scene_info.py <name>` | Fig 1/11 caption metadata (granule, date, center, RGB nm) | stdout | | `scenes/scene_info.py` |
| `table1.py` | Tables 1/2, libraries | `table1_libraries.{csv,tex}` | | |
| `table3.py` | Table 3, validation summary | `table3_validation_summary.{csv,tex}` | | `paper/summarize_polygons.py` |
| `table3b.py` | New: classifier F1 / thresholds (sim test + OOD; ROC AUC in CSV only) | `table3b_classifier.{csv,tex}` | | new |
| `table4.py` | Table 4, OOD TPR/FPR | `table4_presence.{csv,tex}` | | `scripts/figures.py` |
| `table5.py` | Table 5, sim MAE | `table5_mae.{csv,tex}` | | `scripts/figures.py` |
| `report.py` | Old vs new comparison | `tables/RESULTS.md` | | |

Every figure file starts with `figureN_` so it is easy to tell which manuscript
figure it is. Drop it in by renaming to the manuscript file name in the fourth
column. EMIT-FC sources are relative to `EMIT-FC/frac-cover/` (`paper/` is
`EMIT-FC/paper/`) and were last synced at EMIT-FC `db36a37` (2026-10-26).

`figure4.py` uses example-selection seed 6, as the manuscript did. Since the
v2 sim set is new, the examples it picks are different. `python figure4.py
--browse 0-9` writes quick looks to `outputs/figures/figure4_browse/` so you
can choose another seed.

### Scene figures (1, 6, 11, 12)

```bash
./run_scenes.sh          # all three scenes, overnight; log in outputs/scenes.log
./run_scenes.sh FC-A     # one scene
```

Run `./run_all.sh` (at least `pipeline/s02_spectf.py`) first. The scenes use
its SpecTf sim-test thresholds. Conditional unmixing on scenes always uses
**SpecTf**, never the MLP.

**Granules.** `pipeline/emit_download.py` looks up each scene's `fid`
(`configs/scenes.yaml`) in CMR, then downloads the EMIT L2A RFL v001 `.nc`
(~1.9 GB) from LP DAAC. The file is SHA-512 verified and resumes if
interrupted. Granules go into a persistent cache outside git and `outputs/`:
`granule_cache` in `configs/paper.yaml`, which defaults to
`emit-frac/data/emit_granules/<GranuleUR>/` and can be overridden with
`$EMIT_GRANULE_CACHE`. Each granule is downloaded once. `s05_scene.py` and
`figure6.py` download it on first use, so you never need to run the
downloader by hand. Credentials are read from `$EARTHDATA_TOKEN`, then
`$EARTHDATA_USERNAME`/`$EARTHDATA_PASSWORD`, then `~/.netrc`
(`machine urs.earthdata.nasa.gov login <user> password <pass>`).
`python pipeline/emit_download.py --check` tests the login and
`--list` shows the cache.

**Resuming.** `s05_scene.py` caches each step in `outputs/scenes/<name>/`:
SpecTf probabilities, then E(MC)^2 in 5,000-pixel chunks. Rerunning after an
interruption picks up from the last finished chunk. It refuses to reuse a
scene directory made with different SpecTf weights. Delete
`outputs/scenes/<name>` to redo a scene.

| Scene | Figures | Crop | E(MC)^2 |
|---|---|---|---|
| FC-35 | 6 | none (no model) | none |
| FC-A | 11, 12 | 500x500 at [585, 115] (emit20250128t190531, picked with `pipeline/pick_crop.py`) | global + SpecTf-conditional |
| FC-A-v2 | not used yet (FC-A on L2A RFL v002; `./run_scenes.sh FC-A-v2`) | same as FC-A | global + SpecTf-conditional |
| FC-8 | previous 11, 12 (`./run_scenes.sh FC-8`) | 500x500 at [100, 100] (matched to manuscript panel) | global + SpecTf-conditional |
| FC-4 | 1 | 500x500 at [0, 0] | global (+ conditional, unused) |

A 600x600 crop is ~360k pixels. FC-8's global run measured ~44 ms/pixel per
job with 8 jobs before the library cache below (~35 min); the cache roughly halves
the per-pixel time. Conditional runs are faster because 1-class pixels skip
E(MC)^2. The pipeline was validated end to end on
the local `test-scene` entry, a 40x40 crop of `data/test-scene`.

### Running on a many-core machine (HPC)

E(MC)^2 dominates the run time and scales with cores: `common.run_sma` runs
`$SMA_N_JOBS` (default `sma.n_jobs` = 8) single-threaded Julia processes. Results do
not depend on the job count. Julia paths can be overridden without editing
`paper.yaml`, via `$SMA_JULIA`, `$SMA_JULIA_PROJECT`, and `$SMA_JULIA_DEPOT`. Set up the
Julia fork as in Setup, using the Linux Julia 1.10.5 tarball.

```bash
export SMA_N_JOBS=$(nproc)        # or your allocation's core count
./run_all.sh                      # s01-s04, tables, figures, report
./run_scenes.sh                   # FC-35, FC-A, FC-4 (add FC-A-v2 / FC-8 if wanted)
```

SpecTf (s02, s05) runs on CUDA if there is a GPU, otherwise on CPU. Keep the
default batch of 128 on MPS.

**What a threshold change recomputes.** Cached results under `outputs/` are reused
only where they are still valid:
- `s02` and `s03` rewrite `pred_*.npz` every time they run. `s03` skips training for
  seeds whose `model.pt` exists, so it only re-evaluates.
- Global SMA (`outputs/sma/*/global`, `outputs/scenes/*/sma_global`) does not
  depend on thresholds and is reused.
- Conditional SMA (`outputs/sma/*/{spectf,mlp}`, `outputs/scenes/*/sma_conditional`)
  stores a hash of its per-pixel class subsets. If the thresholds change the subsets,
  only the chunks whose subsets differ are re-unmixed.
- Chunks are also keyed by pixel range. Changing `$SMA_N_JOBS` re-chunks a run that
  has not finished, but never touches a finished `predicted_fraction.csv`.

To start from scratch, delete `outputs/` (granules live outside it).

## Conventions (same as EMIT-FC unless noted)

- **OOD**: `data/val_merge_20261128_subsampled.h5` (163 polygons, 26,169
  spectra; merge of 20260908, 20261028_v2 and 20261104, incl. harder NPV) for
  every model. Uncertain labels (2) are excluded. The manuscript had used the
  20260317 file for SpecTf and the class-count figure, and 20260908 for the rest.
- **Thresholds** (changed 2026-11-28, research-team decision): per-class
  thresholds fit on the **simulated test set** only, then applied
  unchanged to OOD and to scenes, for both SpecTF and MLP-NPV. Nothing is fit on
  the OOD labels (EMIT-FC fit OOD thresholds in-sample on OOD).
  Since 2026-12-14 the threshold is the **lowest** one whose sim-test F1 is within
  `threshold_f1_tol` = 0.001 of the maximum (`common.f1_opt_thr`), not the exact
  argmax. The sim-test F1 curves are flat near the peak, so the argmax was mostly
  noise: SpecTf snow+ice had F1 0.952-0.953 anywhere from 0.9 to its argmax of
  0.9991, and at 0.9991 the FC-A scene calls swung on small reflectance changes
  (v001 vs v002). With the tolerance, SpecTf thresholds are soil 0.327, PV 0.246,
  NPV 0.741, snow+ice 0.883, water 0.384, and sim F1 drops by at most 0.001 per class.
  The per-scene `threshold_overrides` (FC-A snow+ice 0.99) are gone.
  MLP-NPV seed *selection* still uses the plain argmax (tol 0), so the chosen
  seed does not depend on the tolerance. The OOD-optimal
  thresholds are still logged in `outputs/<model>/metrics.json` for reference.
  The forced-fraction sweep (Fig 9) uses 0.5, as `plot_tpr_by_fraction.py` did.
- **Table 3b** (new): classifier-only per-class F1 (ROC AUC kept in the CSV only) on sim test and
  OOD, plus the sim-test thresholds, for SpecTF and MLP-NPV.
- **Table 4**: presence means E(MC)^2 fraction >= 0.05.
- **Table 5**: MAE over pixels where the class is truly present; mixed is
  0 < x < 1, pure is x = 1.
- **E(MC)^2**: `n_mc 30`, `num_endmembers 25`, BVLS, class-even, `max_combinations 10`,
  `refl_scale 0.3`. Conditional pixels with one class get 1.0; pixels with no
  predicted class fall back to global (`unmix_pipeline_v2.jl`). On scenes,
  as in `run_scene.py`, they are left blank.
- **Library cache** (wrapper only, 2026-12-01): `unmix_pipeline_v2.jl` builds
  the endmember library once per class subset instead of re-reading the CSV for
  every pixel. Output is bit-identical to the original script on the paper's
  OOD global and conditional chunks and on FC-8. The SpectralUnmixing.jl solver
  is unchanged.
- **One change to the Julia script**: `SpectralLibrary(..., Float64[])`, with no
  ignore regions. The fork's `get_good_bands_mask` otherwise marks *every*
  band bad when no band lies above 2440 nm, which turns the whole library into NaN.
- **Figs 7/8**: OOD spectra are colored by the argmax of the 0/1/2 label row,
  as in the original. An uncertain (2) label outranks a present (1) one,
  which affects 8,835 / 26,169 spectra (7,809 / 18,353 in 20260908). `--ood-class present` gives the
  corrected version. The t-SNE uses perplexity 40, KDE `bw_adjust` 1.5, and
  serif paper fonts, matching EMIT-FC `db36a37`. Fig 8b follows
  `class_pairwise_coverage`: the scaler is fit on all OOD spectra and each
  class is capped at 3,000. It reproduces the manuscript's 0.19 / 0.14 / ≤ 0.09.
- **Fig 3**: the library is the v2-subsampled train split (soil 70 + 10 rock,
  PV 40, NPV 40, snow/ice 50, water 50), not k-medoids-100. The caption's
  "k-medoids" and "100 endmembers per class + 30 rock" no longer apply.
