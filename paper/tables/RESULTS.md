# v2 simulator + SpecTf (spectf_decoder_v4, epoch 400) results vs. current manuscript

Format: `manuscript → **regenerated**`. EMIT Test = val_merge_20261128_subsampled.h5 (163 polygons, 26,169 spectra) for all models. Classifier thresholds are F1-optimal on Simulated Validation and applied unchanged to EMIT Test.

## Table 3b (new) — classifier only (Simulated Validation thresholds)

| Class | Thr SpecTF | Thr MLP | Sim Val F1 SpecTF | Sim Val F1 MLP | Sim Val AUC SpecTF | Sim Val AUC MLP | EMIT Test F1 SpecTF | EMIT Test F1 MLP | EMIT Test AUC SpecTF | EMIT Test AUC MLP |
|---|---|---|---|---|---|---|---|---|---|---|
| NPV | 0.766 | 0.309 | 0.867 | 0.865 | 0.966 | 0.959 | 0.884 | 0.788 | 0.975 | 0.965 |
| PV | 0.279 | 0.495 | 0.988 | 0.978 | 0.999 | 0.997 | 0.921 | 0.938 | 0.991 | 0.993 |
| Bare | 0.461 | 0.202 | 0.964 | 0.927 | 0.995 | 0.985 | 0.957 | 0.953 | 0.993 | 0.979 |
| Snow/ice | 0.999 | 0.653 | 0.953 | 0.965 | 0.997 | 0.997 | 0.953 | 0.989 | 0.998 | 1.000 |
| Water | 0.456 | 0.372 | 0.969 | 0.942 | 0.999 | 0.998 | 0.966 | 0.994 | 0.993 | 1.000 |

## Table 4 — EMIT Test presence (E(MC)² fraction ≥ 0.05)

| Class | Global TPR | Global FPR | SpecTF TPR | SpecTF FPR | MLP-NPV TPR | MLP-NPV FPR |
|---|---|---|---|---|---|---|
| NPV | 0.64 → **0.72** | 0.39 → **0.29** | 0.68 → **0.70** | 0.08 → **0.02** | 0.70 → **0.71** | 0.30 → **0.05** |
| PV | 0.80 → **0.85** | 0.16 → **0.22** | 0.82 → **0.83** | 0.06 → **0.04** | 0.79 → **0.79** | 0.01 → **0.01** |
| Bare | 0.99 → **0.97** | 0.14 → **0.08** | 0.90 → **0.95** | 0.05 → **0.02** | 0.93 → **0.91** | 0.00 → **0.00** |
| Snow/ice | 1.00 → **1.00** | 0.45 → **0.42** | 0.96 → **0.99** | 0.05 → **0.02** | 0.97 → **1.00** | 0.00 → **0.01** |
| Water | 1.00 → **1.00** | 0.67 → **0.80** | 0.99 → **0.95** | 0.12 → **0.02** | 1.00 → **0.99** | 0.02 → **0.00** |

Raw classifier presence (before unmixing), for reference:

| Class | SpecTF TPR | SpecTF FPR | MLP-NPV TPR | MLP-NPV FPR |
|---|---|---|---|---|
| NPV | 0.82 | 0.01 | 0.73 | 0.05 |
| PV | 0.96 | 0.06 | 0.89 | 0.01 |
| Bare | 0.95 | 0.02 | 0.91 | 0.00 |
| Snow/ice | 0.95 | 0.01 | 1.00 | 0.01 |
| Water | 0.94 | 0.00 | 0.99 | 0.00 |

## Table 5 — Simulated Validation MAE

| Class | Mixed Global | Mixed SpecTF | Mixed MLP | Pure Global | Pure SpecTF | Pure MLP |
|---|---|---|---|---|---|---|
| NPV | 0.18 → **0.19** | 0.16 → **0.15** | 0.17 → **0.16** | 0.45 → **0.40** | 0.00 → **0.01** | 0.04 → **0.03** |
| PV | 0.18 → **0.19** | 0.12 → **0.13** | 0.13 → **0.13** | 0.19 → **0.24** | 0.00 → **0.01** | 0.01 → **0.01** |
| Bare | 0.23 → **0.17** | 0.17 → **0.17** | 0.20 → **0.18** | 0.45 → **0.51** | 0.07 → **0.09** | 0.07 → **0.07** |
| Snow/ice | 0.18 → **0.15** | 0.15 → **0.14** | 0.18 → **0.15** | 0.51 → **0.41** | 0.02 → **0.07** | 0.11 → **0.05** |
| Water | 0.22 → **0.18** | 0.25 → **0.22** | 0.25 → **0.27** | 0.32 → **0.29** | 0.00 → **0.00** | 0.02 → **0.01** |

## Section 4.3 / Figure 10 — active classes per EMIT Test pixel (SpecTF conditional)

| Quantity | Global | Conditional |
|---|---|---|
| frac_1 | 0.12 → **0.08** | 0.53 → **0.71** |
| frac_le2 | **0.46** | 0.90 → **0.91** |
| frac_ge3 | 0.57 → **0.54** | **0.09** |
| frac_ge4 | 0.24 → **0.26** | 0.03 → **0.00** |
| mean@0.05 | 2.70 → **2.73** | 1.60 → **1.38** |
| mean@0.1 | 2.20 → **2.29** | 1.50 → **1.30** |
| mean@0.2 | 1.80 → **1.78** | 1.35 → **1.19** |

## Figure 8b — EMIT Test k-NN coverage (k=10)

| Quantity | Value |
|---|---|
| soil→npv | 0.19 → **0.17** |
| npv→soil | 0.14 → **0.18** |
| max other pair | 0.09 → **0.08** |

## MLP-NPV CV seeds (v2 simulator)

Chosen seed **2550** (Simulated Validation mean F1 closest to CV median 0.9349).

Mean F1 across 10 seeds: Simulated Validation 0.935 ± 0.002, EMIT Test 0.913 ± 0.021.

| Seed | Simulated Validation mean F1 | EMIT Test mean F1 |
|---|---|---|
| 154 | 0.9341 | 0.8641 |
| 9086 | 0.9370 | 0.9089 |
| 2202 | 0.9362 | 0.9129 |
| 3335 | 0.9343 | 0.9188 |
| 6818 | 0.9346 | 0.9057 |
| 5925 | 0.9388 | 0.9160 |
| 2550 (chosen) | 0.9352 | 0.9324 |
| 1759 | 0.9367 | 0.9265 |
| 1843 | 0.9342 | 0.9439 |
| 537 | 0.9301 | 0.8973 |

## Presence thresholds (F1-optimal on Simulated Validation; used everywhere)

EMIT Test-optimal thresholds shown for reference only (not used).

| Class | SpecTF | MLP-NPV | SpecTF (EMIT Test-opt, unused) | MLP-NPV (EMIT Test-opt, unused) |
|---|---|---|---|---|
| Bare | 0.461 | 0.202 | 0.641 | 0.119 |
| PV | 0.279 | 0.495 | 0.951 | 0.445 |
| NPV | 0.766 | 0.309 | 0.369 | 0.066 |
| Snow/ice | 0.999 | 0.653 | 0.999 | 0.773 |
| Water | 0.456 | 0.372 | 0.436 | 0.238 |
