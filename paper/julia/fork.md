# SpectralUnmixing.jl: fork vs upstream

E(MC)^2 here runs `unmix_pipeline_v2.jl` (Y. Marchetti's script) against her fork of
SpectralUnmixing.jl, not the official release. This note covers what it would take to
switch to upstream. Written 2026-12-14 from a code comparison; nothing here has been run
against upstream yet.

| | Fork (what we use) | Upstream |
|---|---|---|
| Repo | github.com/marchett2/SpectralUnmixing, branch `add_spec_res` (HEAD `0d57986`) | github.com/emit-sds/SpectralUnmixing.jl, `main` (`fcbba53`, v0.3.1) |
| Julia | 1.10.5 | `julia = "1.11"` in `[compat]`, so 1.11 or newer |
| RNG | `Random.seed!(mc)` per MC draw (global RNG) | `StableRNG(mc)` per MC draw |

The fork is 5 commits on an old upstream base (merge base `9a69bdc`, emit-sds PR #32). Since
that base, upstream has added about 60 commits: StableRNGs, a CLI, allocation and compiler
work, and docs.

## What the fork adds (5 commits)

1. **Spectral residuals.** `scale_data` also returns the normalisation, and `unmix_pixel`
   returns a 5th value: the unnormalised, unscaled coefficients (`cfru`). `unmix_line` and
   `write_line_results` can also write a residual file.
2. **`nnls` optimisation** (NonNegLeastSquares.jl), for `sma` only.
3. **`prepare_options(...; subsample, max_combinations, seed_value)`.** This draws random
   class-even combinations instead of the full Cartesian product.
4. New dependencies: Glob, HDF5, JLLWrappers, NonNegLeastSquares.

`get_good_bands_mask` is identical in both, so the empty-ignore-list workaround
(`SpectralLibrary(..., Float64[])`) works the same way on upstream.

## What our script needs from the fork

The paper settings are `model sma`, `optimization bvls`, `normalization none`,
`combination_type class-even`, `n_mc 30`, `num_endmembers 25`, `max_combinations 10`
(`configs/paper.yaml`).

| Fork feature | Used where in `unmix_pipeline_v2.jl` | Needed on upstream? |
|---|---|---|
| `prepare_options(...; subsample=true, max_combinations)` | Called for every pixel. | **No, for `sma`.** In `sma` mode `unmix_pixel` never reads `options` (only `mesma` does), and it reseeds per MC draw, so the `Random.seed!(1234)` inside `prepare_options` has no effect either. On upstream, pass `options = []` for `sma`. Do **not** call upstream `prepare_options` with `class-even`: it builds the full product of class indices (80x40x40x50x50 = 320M tuples). For `mesma`, port the fork's ~15-line subsampler into the script. |
| 5th return value `cfru` | Only `predicted_spectra[i, :] = spectra' * cfru[1:end-1]`, written to the spectral columns of `predicted_fraction.csv`. | **No.** The Python side reads only the class columns (`common.run_sma`, `common.load_sma`). Destructure 4 values and drop the predicted spectra, or fill them with NaN. |
| `nnls` | Not used (paper uses `bvls`). | No. |

So the script changes are small: replace the `prepare_options` call with `options = []` (for
`sma`), destructure 4 return values, and drop `cfru`. The per-class-subset library cache,
the empty ignore list, and the CLI are unaffected.

## Upstream blocker: E(MC)^2 collapses to one draw in `sma` mode

This comes from reading the code; confirm it with a quick run before relying on it. In
upstream `_unmix_pixel_kernel` (src/SpectralUnmixing.jl, `sma` branch):

```julia
rng = StableRNG(mc)                       # per-draw RNG, used for the uncertainty perturbation
...
perm = get_sma_permutation(
    class_idx, num_endmembers, combination_type, size(library.spectra)[1]
)                                         # <- rng NOT passed
```

`get_sma_permutation(...; rng::AbstractRNG=StableRNG(0))` uses a default argument, and
Julia evaluates that on every call. So every MC draw gets a fresh `StableRNG(0)` and the
**same** endmember subset. We pass no reflectance uncertainty (`unc_dat = nothing`), so all
30 draws are identical. E(MC)^2 then reduces to a single fixed-subset SMA, and the MC
spread becomes zero. The `mesma` branch does pass `rng`, so this is an omission, not a
design choice. The fork doesn't have the problem because it seeds the global RNG per draw.

Fix: pass `rng` as the 5th argument in that call. It's a one-line upstream PR and worth
filing regardless of what we do. Until that fix is merged, switching to upstream needs a
pinned commit that includes it (or a local patch). Without it, every SMA number would be
wrong.

Quick check once upstream is installed: unmix one pixel with `n_mc = 30` and look at
`output_comp_frac_var`. It is all zeros if the bug is present.

## Switching procedure

1. Install Julia 1.11 or newer (brew julia 1.13 is already on the Mac). Clone upstream (with
   the rng fix), then `Pkg.instantiate()` and `Pkg.add(["ProgressMeter","JSON","HDF5"])`
   into a separate depot. HDF5 used to come in through the fork's dependencies; the script
   uses it directly.
2. Make the script edits above (`options = []` for `sma`, 4 return values, no `cfru`).
3. Point `SMA_JULIA`, `SMA_JULIA_PROJECT` and `SMA_JULIA_DEPOT` at the new install, or
   update `sma:` in `configs/paper.yaml`.
4. **Delete every cached SMA result.** `common.run_sma` keys its cache on pixels and class
   subsets, not on the solver version, so it would silently reuse fork output:
   `rm -r outputs/sma outputs/scenes/*/sma_* outputs/scenes/*/fraction_map*.npy`
5. Rerun `s04`, the scenes, and the tables and figures. Everything SMA-derived changes:
   Tables 4 and 5, Fig 10, and the scene Figs 1, 11 and 12. The StableRNG stream draws
   different endmember subsets, so results won't match the fork bit for bit, only to
   within MC noise. Global SMA is about 14 ms/pixel/job here; upstream's allocation work
   may be faster.
6. Compare against the fork run (`tables/RESULTS.md`) and expect small differences. Large
   ones point to a setup problem, most likely the rng bug.

## Effort

About an hour of script edits plus checks, an upstream PR for the rng fix, and a full SMA
rerun (a few hours on the Mac, much less on HPC). The manuscript numbers came from the
fork, so after switching, the paper's E(MC)^2 description should name the upstream
version and commit.
