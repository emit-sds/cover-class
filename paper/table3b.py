"""Table 3b (new): presence-classifier performance alone, before unmixing.

Per class, for SpecTF and MLP-NPV: the decision threshold (lowest within threshold_f1_tol of max F1 on the
simulated test set; the same threshold is applied to OOD), F1 at that
threshold, on the simulated test set and on the real EMIT OOD validation set.
Uncertain OOD labels are excluded. ROC AUC is kept in the CSV only.

Writes tables/table3b_classifier.{csv,tex}.
"""

import numpy as np
import pandas as pd

import common as C

MODELS = [("spectf", "SpecTF"), ("mlp", "MLP-NPV")]
SPLITS = [("sim_test", "Simulated Validation"), ("ood", "EMIT Test")]


def main():
    X, F, _ = C.load_sim_test()
    _, Y, _, _ = C.load_ood()
    truths = {"sim_test": (F > 0).astype(float), "ood": C.ood_truth_masked(Y)}
    rows = []
    for m, _ in MODELS:
        thr_sim = C.load_preds(m, "sim_test")["thresholds"]
        for s, _ in SPLITS:
            p = C.load_preds(m, s)
            assert np.allclose(p["thresholds"], thr_sim), f"{m}/{s}: thresholds are not the sim-test ones"
            met = C.presence_metrics(truths[s], p["presence"])
            auc = C.roc_auc(truths[s], p["probs"])
            for j, cls in enumerate(C.CLASSES):
                rows.append(dict(model=m, split=s, cls=cls, threshold=thr_sim[j],
                                 f1=met[cls]["f1"], roc_auc=auc[j],
                                 tpr=met[cls]["tpr"], fpr=met[cls]["fpr"]))
    df = pd.DataFrame(rows)
    df.to_csv(C.tab_path("table3b_classifier.csv"), index=False)
    d = df.set_index(["model", "split", "cls"])

    lines = [r"\begin{tabular}{l cc cc cc}", r"\toprule",
             r" & \multicolumn{2}{c}{Threshold} & \multicolumn{2}{c}{Simulated Validation F1} & \multicolumn{2}{c}{EMIT Test F1} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
             "Class & " + " & ".join([lab for _, lab in MODELS] * 3) + r" \\", r"\midrule"]

    def pair(s, k, cls, nd=2):
        vals = {m: round(d.loc[(m, s, cls), k], nd) for m, _ in MODELS}
        best = max(vals.values())
        return [rf"\textbf{{{vals[m]:.{nd}f}}}" if vals[m] == best else f"{vals[m]:.{nd}f}" for m, _ in MODELS]

    for cls in C.TABLE_ORDER_MAE:
        cells = [f"{d.loc[(m, 'sim_test', cls), 'threshold']:.3f}" for m, _ in MODELS]
        for s, _ in SPLITS:
            cells += pair(s, "f1", cls)
        lines.append(f"{C.CLASS_LABELS[cls]} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    cells = ["", ""]
    for s, _ in SPLITS:
        cells += [f"{d.loc[(m, s), 'f1'].mean():.2f}" for m, _ in MODELS]
    lines.append("Mean & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    C.tab_path("table3b_classifier.tex").write_text("\n".join(lines) + "\n")
    print(df.pivot_table(index="cls", columns=["split", "model"], values="f1").loc[C.DISPLAY_ORDER].round(3).to_string())
    print(df[df.split == "sim_test"].pivot(index="cls", columns="model", values="threshold").loc[C.DISPLAY_ORDER].round(3).to_string())


if __name__ == "__main__":
    main()
