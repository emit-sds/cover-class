"""Stage 2: SpecTf presence probabilities (existing spectf_decoder checkpoint).

Thresholds: per class, the lowest threshold whose F1 on the *simulated test set*
is within paper.yaml `threshold_f1_tol` of the maximum (common.f1_opt_thr),
applied unchanged to OOD (no fitting on the OOD labels). The OOD-optimal
thresholds are still recorded in metrics.json (ood_f1_opt_thresholds) for
reference only. The forced-fraction sweep uses 0.5, as plot_tpr_by_fraction.py
did (no threshold file).

Writes outputs/spectf/pred_{sim_test,ood,forced}.npz and metrics.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C


def run(predict, tag):
    X, F, wl = C.load_sim_test()
    Xo, Yo, _, wlo = C.load_ood()
    # EMIT scene grid sits ~0.15 nm off the library grid; same 207 bands.
    assert np.allclose(wl, wlo, atol=0.5), "OOD and simulator band grids differ"
    ff = np.load(C.out_path("data", "forced_fraction.npz"))

    metrics = {}
    thr = None
    for split, x, truth in [("sim_test", X, (F > 0).astype(float)),
                            ("ood", Xo, C.ood_truth_masked(Yo))]:
        probs = predict(x)
        if thr is None:            # sim_test comes first: fit there, reuse on OOD
            thr = C.f1_opt_thr(probs, truth, C.THR_TOL)
        pred = (probs >= thr[None]).astype(np.int8)
        np.savez_compressed(C.out_path(tag, f"pred_{split}.npz"),
                            probs=probs, thresholds=thr, presence=pred)
        metrics[split] = dict(threshold_f1_tol=C.THR_TOL, thresholds=dict(zip(C.CLASSES, thr.tolist())),
                              roc_auc=dict(zip(C.CLASSES, C.roc_auc(truth, probs).tolist())),
                              **C.presence_metrics(truth, pred))
        if split == "ood":
            metrics[split]["ood_f1_opt_thresholds"] = dict(zip(C.CLASSES, C.f1_opt_thr(probs, truth).tolist()))
        print(tag, split, {c: round(m["f1"], 3) for c, m in metrics[split].items() if c in C.CLASSES})

    probs = predict(ff["X"])
    thr = np.full(len(C.CLASSES), 0.5)
    np.savez_compressed(C.out_path(tag, "pred_forced.npz"), probs=probs, thresholds=thr,
                        presence=(probs >= thr[None]).astype(np.int8))
    C.out_path(tag, "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))


if __name__ == "__main__":
    _, _, wl = C.load_sim_test()
    model, device = C.load_spectf(wl)
    run(lambda x: C.predict_spectf(model, device, x), "spectf")
