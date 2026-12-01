import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, confusion_matrix

TRACK = sys.argv[1] if len(sys.argv) > 1 else "text_benchmark"

DATA_DIR = Path("data/kaggle_bundle")
R3_DIR   = Path("ml/experiments/run3_ticgat_v2_5fold") / TRACK
R4_DIR   = Path("ml/experiments/run4_xlmr_large_5fold") / TRACK
R5_DIR   = Path("ml/experiments/run5_ensemble_blend") / TRACK
R6_DIR   = Path("ml/experiments/run6_mdeberta_v3_5fold") / TRACK
OUT_DIR  = Path("ml/experiments/run7_3family_ensemble") / TRACK
OUT_DIR.mkdir(parents=True, exist_ok=True)

FINE_COLS = ["Defamation", "Fake", "Hate", "Offensive"]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def zscore_fit(oof: np.ndarray, *others: np.ndarray):
    mu, sd = float(oof.mean()), float(oof.std()) + 1e-8
    return (oof - mu) / sd, tuple((a - mu) / sd for a in others)


def search_3model_simplex(a_oof, b_oof, c_oof, y_true, use_logits: bool):
    """Grid-searches w3 + w4 + w6 = 1.0 strictly on 7,034 OOF predictions."""
    best = {"wf1": -1.0, "auc": -1.0, "weights": (0.5, 0.5, 0.0), "th": 0.5}
    grid = np.round(np.linspace(0.0, 1.0, 21), 2)
    for w3 in grid:
        for w4 in grid:
            w6 = round(1.0 - w3 - w4, 2)
            if w6 < -1e-9 or w6 > 1.0 + 1e-9:
                continue
            w6 = max(0.0, w6)
            raw = w3 * a_oof + w4 * b_oof + w6 * c_oof
            probs = sigmoid(raw) if use_logits else raw
            auc = float(roc_auc_score(y_true, probs))
            for th in np.linspace(0.32, 0.68, 73):
                wf1 = float(f1_score(y_true, (probs >= th).astype(int), average="weighted", zero_division=0))
                if (wf1 > best["wf1"] + 1e-7) or (abs(wf1 - best["wf1"]) <= 1e-7 and auc > best["auc"]):
                    best = {"wf1": wf1, "auc": auc, "weights": (float(w3), float(w4), float(w6)), "th": round(float(th), 3)}
    return best


def tune_fine_3model(r3_f, r4_f, r6_f, c_pred_oof, f_true):
    weights, ths = {}, {}
    grid = np.round(np.linspace(0.0, 1.0, 11), 2)
    for i, col in enumerate(FINE_COLS):
        best_f1, best_w, best_th = -1.0, (0.5, 0.5, 0.0), 0.5
        for w3 in grid:
            for w4 in grid:
                w6 = round(1.0 - w3 - w4, 2)
                if w6 < -1e-9:
                    continue
                w6 = max(0.0, w6)
                p = w3 * r3_f[:, i] + w4 * r4_f[:, i] + w6 * r6_f[:, i]
                for th in np.linspace(0.25, 0.70, 46):
                    score = float(f1_score(f_true[:, i], ((p >= th) & (c_pred_oof == 1)).astype(int), zero_division=0))
                    if score > best_f1:
                        best_f1, best_w, best_th = score, (float(w3), float(w4), float(w6)), float(th)
        weights[col] = {"ticgat": best_w[0], "xlmr": best_w[1], "mdeberta": best_w[2]}
        ths[col] = round(best_th, 3)
    return weights, ths


def compute_metrics(c_probs, f_probs, c_true, f_true, c_th: float, fine_ths: dict) -> dict:
    c_pred = (c_probs >= c_th).astype(int)
    f_pred = np.zeros_like(f_true)
    for i, col in enumerate(FINE_COLS):
        f_pred[:, i] = ((f_probs[:, i] >= fine_ths[col]) & (c_pred == 1)).astype(int)
    orphan = (c_pred == 1) & (f_pred.sum(axis=1) == 0)
    if orphan.any():
        f_pred[orphan, f_probs[orphan].argmax(axis=1)] = 1
    per_class = {col: round(float(f1_score(f_true[:, i], f_pred[:, i], zero_division=0)) * 100, 2) for i, col in enumerate(FINE_COLS)}
    tn, fp, fn, tp = confusion_matrix(c_true, c_pred, labels=[0, 1]).ravel()
    return {
        "coarse_weighted_f1": round(float(f1_score(c_true, c_pred, average="weighted", zero_division=0)) * 100, 2),
        "coarse_macro_f1":    round(float(f1_score(c_true, c_pred, average="macro", zero_division=0)) * 100, 2),
        "coarse_accuracy":    round(float(accuracy_score(c_true, c_pred)) * 100, 2),
        "coarse_roc_auc":     round(float(roc_auc_score(c_true, c_probs)) * 100, 2),
        "errors":             int(fp + fn),
        "confusion_matrix":   {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "fine_weighted_f1":   round(float(f1_score(f_true, f_pred, average="weighted", zero_division=0)) * 100, 2),
        "fine_macro_f1":      round(float(f1_score(f_true, f_pred, average="macro", zero_division=0)) * 100, 2),
        "fine_per_class_f1":  per_class,
    }


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    a_ok, b_ok = (pred_a == y_true), (pred_b == y_true)
    b_only = int((~a_ok & b_ok).sum())
    a_only = int((a_ok & ~b_ok).sum())
    n_disc = a_only + b_only
    p_val = float(binomtest(min(a_only, b_only), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"a_right_b_wrong": a_only, "a_wrong_b_right": b_only, "p_value": round(p_val, 5)}


if __name__ == "__main__":
    dev_df   = pd.concat([pd.read_csv(DATA_DIR / "train_unified.csv"), pd.read_csv(DATA_DIR / "val_unified.csv")], ignore_index=True)
    test_c21 = pd.read_csv(DATA_DIR / "test_constraint21_official.csv")
    test_m25 = pd.read_csv(DATA_DIR / "test_mentor2526.csv")

    r3_oof, r3_c21, r3_m25 = np.load(R3_DIR / "probs_oof_dev.npz"), np.load(R3_DIR / "probs_test_c21.npz"), np.load(R3_DIR / "probs_test_mentor2526.npz")
    r4_oof, r4_c21, r4_m25 = np.load(R4_DIR / "probs_oof_dev.npz"), np.load(R4_DIR / "probs_test_c21.npz"), np.load(R4_DIR / "probs_test_mentor2526.npz")
    r6_oof, r6_c21, r6_m25 = np.load(R6_DIR / "probs_oof_dev.npz"), np.load(R6_DIR / "probs_test_c21.npz"), np.load(R6_DIR / "probs_test_mentor2526.npz")

    y_dev_c, y_dev_f = dev_df["Hostile"].values.astype(int), dev_df[FINE_COLS].values.astype(int)
    y_c21_c, y_c21_f = test_c21["Hostile"].values.astype(int), test_c21[FINE_COLS].values.astype(int)
    y_m25_c, y_m25_f = test_m25["Hostile"].values.astype(int), test_m25[FINE_COLS].values.astype(int)

    best_prob = search_3model_simplex(r3_oof["coarse_probs"], r4_oof["coarse_probs"], r6_oof["coarse_probs"], y_dev_c, use_logits=False)

    r3_zo, (r3_zc, r3_zm) = zscore_fit(r3_oof["coarse_logits"], r3_c21["coarse_logits"], r3_m25["coarse_logits"])
    r4_zo, (r4_zc, r4_zm) = zscore_fit(r4_oof["coarse_logits"], r4_c21["coarse_logits"], r4_m25["coarse_logits"])
    r6_zo, (r6_zc, r6_zm) = zscore_fit(r6_oof["coarse_logits"], r6_c21["coarse_logits"], r6_m25["coarse_logits"])
    best_zlog = search_3model_simplex(r3_zo, r4_zo, r6_zo, y_dev_c, use_logits=True)

    print(f"\n{'#'*76}\nRUN 7 — 3-FAMILY OOF-LOCKED ENSEMBLE (Ti-CGAT v2 + XLM-R-L + mDeBERTa-v3) | {TRACK}\n{'#'*76}")
    print(f"OOF Prob Blend   -> WF1={best_prob['wf1']*100:.2f}% | AUC={best_prob['auc']*100:.2f}% | w(TiCGAT/XLMR/mDeB)={best_prob['weights']} | th={best_prob['th']}")
    print(f"OOF ZLogit Blend -> WF1={best_zlog['wf1']*100:.2f}% | AUC={best_zlog['auc']*100:.2f}% | w(TiCGAT/XLMR/mDeB)={best_zlog['weights']} | th={best_zlog['th']}")

    if best_prob["wf1"] >= best_zlog["wf1"]:
        mode, (w3, w4, w6), c_th = "prob_blend", best_prob["weights"], best_prob["th"]
        oof_c = w3 * r3_oof["coarse_probs"] + w4 * r4_oof["coarse_probs"] + w6 * r6_oof["coarse_probs"]
        c21_c = w3 * r3_c21["coarse_probs"] + w4 * r4_c21["coarse_probs"] + w6 * r6_c21["coarse_probs"]
        m25_c = w3 * r3_m25["coarse_probs"] + w4 * r4_m25["coarse_probs"] + w6 * r6_m25["coarse_probs"]
    else:
        mode, (w3, w4, w6), c_th = "zlogit_blend", best_zlog["weights"], best_zlog["th"]
        oof_c = sigmoid(w3 * r3_zo + w4 * r4_zo + w6 * r6_zo)
        c21_c = sigmoid(w3 * r3_zc + w4 * r4_zc + w6 * r6_zc)
        m25_c = sigmoid(w3 * r3_zm + w4 * r4_zm + w6 * r6_zm)

    fine_w, fine_ths = tune_fine_3model(r3_oof["fine_probs"], r4_oof["fine_probs"], r6_oof["fine_probs"], (oof_c >= c_th).astype(int), y_dev_f)
    def blend_fine(a, b, c):
        return np.column_stack([fine_w[col]["ticgat"]*a[:, i] + fine_w[col]["xlmr"]*b[:, i] + fine_w[col]["mdeberta"]*c[:, i] for i, col in enumerate(FINE_COLS)])

    oof_f = blend_fine(r3_oof["fine_probs"], r4_oof["fine_probs"], r6_oof["fine_probs"])
    c21_f = blend_fine(r3_c21["fine_probs"], r4_c21["fine_probs"], r6_c21["fine_probs"])
    m25_f = blend_fine(r3_m25["fine_probs"], r4_m25["fine_probs"], r6_m25["fine_probs"])

    print(f"\nLocked Mode={mode} | Coarse w(TiCGAT/XLMR/mDeB)=({w3}, {w4}, {w6}), th={c_th}")
    print(f"Fine Weights={fine_w}")
    print(f"Fine Ths={fine_ths}")

    results = {"track": TRACK, "mode": mode, "coarse_weights": {"ticgat": w3, "xlmr": w4, "mdeberta": w6}, "fine_weights": fine_w, "thresholds": {"coarse": c_th, "fine": fine_ths}}
    for ename, (cp, fp, ct, ft) in {
        "oof_all_dev":     (oof_c, oof_f, y_dev_c, y_dev_f),
        "test_c21":        (c21_c, c21_f, y_c21_c, y_c21_f),
        "test_mentor2526": (m25_c, m25_f, y_m25_c, y_m25_f),
    }.items():
        m = compute_metrics(cp, fp, ct, ft, c_th, fine_ths)
        results[ename] = m
        print(f"\n--- {ename.upper()} ({TRACK}) ---")
        print(f"  Coarse WF1={m['coarse_weighted_f1']:.2f}% | MacroF1={m['coarse_macro_f1']:.2f}% | AUC={m['coarse_roc_auc']:.2f}% | Errors={m['errors']} | CM={m['confusion_matrix']}")
        print(f"  Fine   WF1={m['fine_weighted_f1']:.2f}% | MacroF1={m['fine_macro_f1']:.2f}% | Per-Class={m['fine_per_class_f1']}")

    r3_meta = json.loads((R3_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    r4_meta = json.loads((R4_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    r6_meta = json.loads((R6_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    p_ens = (c21_c >= c_th).astype(int)
    results["mcnemar_test_c21"] = {
        "ticgat_vs_3ens":   mcnemar_exact(y_c21_c, (r3_c21["coarse_probs"] >= r3_meta["thresholds"]["coarse"]).astype(int), p_ens),
        "xlmr_vs_3ens":     mcnemar_exact(y_c21_c, (r4_c21["coarse_probs"] >= r4_meta["thresholds"]["coarse"]).astype(int), p_ens),
        "mdeberta_vs_3ens": mcnemar_exact(y_c21_c, (r6_c21["coarse_probs"] >= r6_meta["thresholds"]["coarse"]).astype(int), p_ens),
    }
    print("\n--- McNEMAR EXACT SIGNIFICANCE (TEST_C21) ---")
    for k, v in results["mcnemar_test_c21"].items():
        print(f"  {k:<18}: {v}")

    (OUT_DIR / "metrics_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved 3-family ensemble -> {OUT_DIR / 'metrics_summary.json'}")