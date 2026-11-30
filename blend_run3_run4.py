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
OUT_DIR  = Path("ml/experiments/run5_ensemble_blend") / TRACK
OUT_DIR.mkdir(parents=True, exist_ok=True)

FINE_COLS = ["Defamation", "Fake", "Hate", "Offensive"]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def zscore_fit_transform(oof: np.ndarray, *others: np.ndarray):
    """Standardize logits strictly using OOF mean/std to remove cross-model scale drift."""
    mu, sd = float(oof.mean()), float(oof.std()) + 1e-8
    return (oof - mu) / sd, tuple((arr - mu) / sd for arr in others)


def tune_coarse_blend(r3_oof, r4_oof, y_true, use_logits: bool):
    best = {"wf1": -1.0, "auc": -1.0, "alpha": 0.5, "th": 0.5}
    for alpha in np.linspace(0.0, 1.0, 41):
        raw = alpha * r3_oof + (1.0 - alpha) * r4_oof
        probs = sigmoid(raw) if use_logits else raw
        auc = float(roc_auc_score(y_true, probs))
        for th in np.linspace(0.30, 0.70, 81):
            wf1 = float(f1_score(y_true, (probs >= th).astype(int), average="weighted", zero_division=0))
            if (wf1 > best["wf1"] + 1e-7) or (abs(wf1 - best["wf1"]) <= 1e-7 and auc > best["auc"]):
                best = {"wf1": wf1, "auc": auc, "alpha": round(float(alpha), 3), "th": round(float(th), 3)}
    return best


def tune_fine_blend(r3_f_oof, r4_f_oof, c_pred_oof, f_true):
    """Tune per-class blend weight alpha_c & threshold strictly on OOF."""
    alphas, ths = {}, {}
    for i, col in enumerate(FINE_COLS):
        best_f1, best_a, best_th = -1.0, 0.5, 0.5
        for alpha in np.linspace(0.0, 1.0, 21):
            p = alpha * r3_f_oof[:, i] + (1.0 - alpha) * r4_f_oof[:, i]
            for th in np.linspace(0.25, 0.75, 51):
                preds = ((p >= th) & (c_pred_oof == 1)).astype(int)
                score = float(f1_score(f_true[:, i], preds, zero_division=0))
                if score > best_f1:
                    best_f1, best_a, best_th = score, float(alpha), float(th)
        alphas[col] = round(best_a, 3)
        ths[col] = round(best_th, 3)
    return alphas, ths


def compute_metrics(c_probs, f_probs, c_true, f_true, c_th: float, fine_ths: dict) -> dict:
    c_pred = (c_probs >= c_th).astype(int)
    f_pred = np.zeros_like(f_true)
    for i, col in enumerate(FINE_COLS):
        f_pred[:, i] = ((f_probs[:, i] >= fine_ths[col]) & (c_pred == 1)).astype(int)

    orphan = (c_pred == 1) & (f_pred.sum(axis=1) == 0)
    if orphan.any():
        f_pred[orphan, f_probs[orphan].argmax(axis=1)] = 1

    per_class = {
        col: round(float(f1_score(f_true[:, i], f_pred[:, i], zero_division=0)) * 100, 2)
        for i, col in enumerate(FINE_COLS)
    }
    tn, fp, fn, tp = confusion_matrix(c_true, c_pred, labels=[0, 1]).ravel()
    return {
        "coarse_weighted_f1": round(float(f1_score(c_true, c_pred, average="weighted", zero_division=0)) * 100, 2),
        "coarse_macro_f1":    round(float(f1_score(c_true, c_pred, average="macro", zero_division=0)) * 100, 2),
        "coarse_accuracy":    round(float(accuracy_score(c_true, c_pred)) * 100, 2),
        "coarse_roc_auc":     round(float(roc_auc_score(c_true, c_probs)) * 100, 2),
        "confusion_matrix":   {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "fine_weighted_f1":   round(float(f1_score(f_true, f_pred, average="weighted", zero_division=0)) * 100, 2),
        "fine_macro_f1":      round(float(f1_score(f_true, f_pred, average="macro", zero_division=0)) * 100, 2),
        "fine_per_class_f1":  per_class,
    }


def evaluate_bias_slices(df: pd.DataFrame, text_col: str, c_probs, c_true, c_th: float) -> dict:
    c_pred = (c_probs >= c_th).astype(int)
    raw = df["Post"].fillna("").astype(str)
    clean = df[text_col].fillna("").astype(str)
    slices = {
        "raw_has_url":        raw.str.contains(r"https?://|www\.", regex=True).values,
        "raw_no_url":         (~raw.str.contains(r"https?://|www\.", regex=True)).values,
        "clean_has_latin":    clean.str.contains(r"[A-Za-z]{3,}", regex=True).values,
        "clean_pure_devanag": (~clean.str.contains(r"[A-Za-z]{3,}", regex=True)).values,
    }
    out = {}
    for name, mask in slices.items():
        n = int(mask.sum())
        if n >= 10 and len(np.unique(c_true[mask])) == 2:
            out[name] = {
                "n": n,
                "coarse_wf1": round(float(f1_score(c_true[mask], c_pred[mask], average="weighted")) * 100, 2),
            }
    return out


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact two-sided McNemar test between two binary classifiers."""
    a_ok = (pred_a == y_true)
    b_ok = (pred_b == y_true)
    b_only = int((~a_ok & b_ok).sum())   # Model B fixes Model A's error
    a_only = int((a_ok & ~b_ok).sum())   # Model A right, Model B wrong
    n_disc = a_only + b_only
    p_val = float(binomtest(min(a_only, b_only), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"a_right_b_wrong": a_only, "a_wrong_b_right": b_only, "discordant": n_disc, "p_value": round(p_val, 5)}


if __name__ == "__main__":
    # 1. Load ground-truth tables (same concatenation order as Run 3 & Run 4)
    dev_df   = pd.concat([pd.read_csv(DATA_DIR / "train_unified.csv"), pd.read_csv(DATA_DIR / "val_unified.csv")], ignore_index=True)
    test_c21 = pd.read_csv(DATA_DIR / "test_constraint21_official.csv")
    test_m25 = pd.read_csv(DATA_DIR / "test_mentor2526.csv")

    r3_oof, r3_c21, r3_m25 = np.load(R3_DIR / "probs_oof_dev.npz"), np.load(R3_DIR / "probs_test_c21.npz"), np.load(R3_DIR / "probs_test_mentor2526.npz")
    r4_oof, r4_c21, r4_m25 = np.load(R4_DIR / "probs_oof_dev.npz"), np.load(R4_DIR / "probs_test_c21.npz"), np.load(R4_DIR / "probs_test_mentor2526.npz")

    r3_meta = json.loads((R3_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    r4_meta = json.loads((R4_DIR / "metrics_summary.json").read_text(encoding="utf-8"))

    y_dev_c, y_dev_f = dev_df["Hostile"].values.astype(int), dev_df[FINE_COLS].values.astype(int)
    y_c21_c, y_c21_f = test_c21["Hostile"].values.astype(int), test_c21[FINE_COLS].values.astype(int)
    y_m25_c, y_m25_f = test_m25["Hostile"].values.astype(int), test_m25[FINE_COLS].values.astype(int)

    # 2. Compare Probability Blend vs. Z-Standardized Logit Blend strictly on OOF
    best_prob = tune_coarse_blend(r3_oof["coarse_probs"], r4_oof["coarse_probs"], y_dev_c, use_logits=False)

    r3_zo, (r3_zc, r3_zm) = zscore_fit_transform(r3_oof["coarse_logits"], r3_c21["coarse_logits"], r3_m25["coarse_logits"])
    r4_zo, (r4_zc, r4_zm) = zscore_fit_transform(r4_oof["coarse_logits"], r4_c21["coarse_logits"], r4_m25["coarse_logits"])
    best_zlog = tune_coarse_blend(r3_zo, r4_zo, y_dev_c, use_logits=True)

    print(f"\n{'#'*76}\nRUN 5 — Ti-CGAT v2 + XLM-R-Large OOF-LOCKED ENSEMBLE | {TRACK}\n{'#'*76}")
    print(f"OOF Prob Blend   -> WF1={best_prob['wf1']*100:.2f}% | AUC={best_prob['auc']*100:.2f}% | alpha(TiCGAT)={best_prob['alpha']} | th={best_prob['th']}")
    print(f"OOF ZLogit Blend -> WF1={best_zlog['wf1']*100:.2f}% | AUC={best_zlog['auc']*100:.2f}% | alpha(TiCGAT)={best_zlog['alpha']} | th={best_zlog['th']}")

    # Lock whichever blending space wins strictly on OOF
    if best_prob["wf1"] >= best_zlog["wf1"]:
        mode, alpha_c, c_th = "prob_blend", best_prob["alpha"], best_prob["th"]
        oof_c = alpha_c * r3_oof["coarse_probs"] + (1.0 - alpha_c) * r4_oof["coarse_probs"]
        c21_c = alpha_c * r3_c21["coarse_probs"] + (1.0 - alpha_c) * r4_c21["coarse_probs"]
        m25_c = alpha_c * r3_m25["coarse_probs"] + (1.0 - alpha_c) * r4_m25["coarse_probs"]
    else:
        mode, alpha_c, c_th = "zlogit_blend", best_zlog["alpha"], best_zlog["th"]
        oof_c = sigmoid(alpha_c * r3_zo + (1.0 - alpha_c) * r4_zo)
        c21_c = sigmoid(alpha_c * r3_zc + (1.0 - alpha_c) * r4_zc)
        m25_c = sigmoid(alpha_c * r3_zm + (1.0 - alpha_c) * r4_zm)

    # 3. Tune per-class fine-grained blend weights strictly on OOF
    fine_alphas, fine_ths = tune_fine_blend(
        r3_oof["fine_probs"], r4_oof["fine_probs"], (oof_c >= c_th).astype(int), y_dev_f
    )
    oof_f = np.column_stack([fine_alphas[c] * r3_oof["fine_probs"][:, i] + (1 - fine_alphas[c]) * r4_oof["fine_probs"][:, i] for i, c in enumerate(FINE_COLS)])
    c21_f = np.column_stack([fine_alphas[c] * r3_c21["fine_probs"][:, i] + (1 - fine_alphas[c]) * r4_c21["fine_probs"][:, i] for i, c in enumerate(FINE_COLS)])
    m25_f = np.column_stack([fine_alphas[c] * r3_m25["fine_probs"][:, i] + (1 - fine_alphas[c]) * r4_m25["fine_probs"][:, i] for i, c in enumerate(FINE_COLS)])

    print(f"\nLocked Mode={mode} | Coarse alpha(TiCGAT)={alpha_c}, th={c_th}")
    print(f"Fine alphas(TiCGAT)={fine_alphas} | Fine ths={fine_ths}")

    # 4. Evaluate on OOF, C21 Test, and Mentor 2025-26 Test
    results = {
        "track": TRACK,
        "blend_mode": mode,
        "coarse_alpha_ticgat": alpha_c,
        "fine_alphas_ticgat": fine_alphas,
        "thresholds": {"coarse": c_th, "fine": fine_ths},
    }
    for ename, (edf, cp, fp, ct, ft) in {
        "oof_all_dev":     (dev_df,   oof_c, oof_f, y_dev_c, y_dev_f),
        "test_c21":        (test_c21, c21_c, c21_f, y_c21_c, y_c21_f),
        "test_mentor2526": (test_m25, m25_c, m25_f, y_m25_c, y_m25_f),
    }.items():
        m = compute_metrics(cp, fp, ct, ft, c_th, fine_ths)
        m["bias_slices"] = evaluate_bias_slices(edf, TRACK, cp, ct, c_th)
        results[ename] = m
        print(f"\n--- {ename.upper()} ({TRACK}) ---")
        print(
            f"  Coarse WF1={m['coarse_weighted_f1']:.2f}% | MacroF1={m['coarse_macro_f1']:.2f}% | "
            f"Acc={m['coarse_accuracy']:.2f}% | AUC={m['coarse_roc_auc']:.2f}% | CM={m['confusion_matrix']}"
        )
        print(
            f"  Fine   WF1={m['fine_weighted_f1']:.2f}% | MacroF1={m['fine_macro_f1']:.2f}% | "
            f"Per-Class={m['fine_per_class_f1']}"
        )
        print(f"  Bias Slices: {m['bias_slices']}")

    # 5. Exact McNemar Significance Tests on Official CONSTRAINT-2021 Test Set
    p_r3  = (r3_c21["coarse_probs"] >= r3_meta["thresholds"]["coarse"]).astype(int)
    p_r4  = (r4_c21["coarse_probs"] >= r4_meta["thresholds"]["coarse"]).astype(int)
    p_ens = (c21_c >= c_th).astype(int)

    results["mcnemar_test_c21"] = {
        "xlmr_vs_ticgat":   mcnemar_exact(y_c21_c, p_r4, p_r3),
        "xlmr_vs_ensemble": mcnemar_exact(y_c21_c, p_r4, p_ens),
        "ticgat_vs_ensemble": mcnemar_exact(y_c21_c, p_r3, p_ens),
    }
    print("\n--- McNEMAR EXACT SIGNIFICANCE (TEST_C21) ---")
    for k, v in results["mcnemar_test_c21"].items():
        print(f"  {k:<20}: {v}")

    (OUT_DIR / "metrics_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved ensemble metrics -> {OUT_DIR / 'metrics_summary.json'}")