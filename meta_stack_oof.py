import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, confusion_matrix

TRACK = sys.argv[1] if len(sys.argv) > 1 else "text_benchmark"

DATA_DIR = Path("data/kaggle_bundle")
MODEL_DIRS = [
    ("ticgat_v2",   Path("ml/experiments/run3_ticgat_v2_5fold") / TRACK),
    ("xlmr_large",  Path("ml/experiments/run4_xlmr_large_5fold") / TRACK),
    ("mdeberta_v3", Path("ml/experiments/run6_mdeberta_v3_5fold") / TRACK),
]
FINE_COLS = ["Defamation", "Fake", "Hate", "Offensive"]


def make_stratify_key(df: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Identical fold split to Runs 3, 4, and 6 so nested meta-CV has zero leakage."""
    primary = []
    for _, r in df.iterrows():
        if r["Hostile"] == 0:
            tag = "NH"
        else:
            tag = next((c for c in ["Defamation", "Offensive", "Hate", "Fake"] if r[c] == 1), "H")
        primary.append(f"{r['source']}_{tag}")
    s = pd.Series(primary)
    rare = set(s.value_counts()[s.value_counts() < n_splits].index)
    if rare:
        s = pd.Series([f"{df.iloc[i]['source']}_{int(df.iloc[i]['Hostile'])}" if v in rare else v for i, v in enumerate(primary)])
    return s.values


def build_meta_features(arrays: list[dict], split_key: str) -> np.ndarray:
    """Combines coarse logits/probs + all fine-grained probs + cross-model disagreement."""
    feats = []
    c_logits_all, c_probs_all, f_max_all = [], [], []
    for d in arrays:
        cl = d[split_key]["coarse_logits"].reshape(-1, 1)
        cp = d[split_key]["coarse_probs"].reshape(-1, 1)
        fp = d[split_key]["fine_probs"]  # [N, 4]
        fmax = fp.max(axis=1, keepdims=True)
        feats.extend([cl, cp, fp, fmax])
        c_logits_all.append(cl)
        c_probs_all.append(cp)
        f_max_all.append(fmax)

    c_probs_mat = np.hstack(c_probs_all)
    c_logits_mat = np.hstack(c_logits_all)
    f_max_mat = np.hstack(f_max_all)

    # Aggregate ensemble statistics
    feats.append(c_probs_mat.mean(axis=1, keepdims=True))
    feats.append(c_probs_mat.std(axis=1, keepdims=True))
    feats.append(c_logits_mat.mean(axis=1, keepdims=True))
    feats.append(f_max_mat.mean(axis=1, keepdims=True))
    return np.hstack(feats)


def tune_threshold(probs: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    best_th, best_wf1 = 0.50, -1.0
    for th in np.linspace(0.25, 0.75, 101):
        wf1 = float(f1_score(y_true, (probs >= th).astype(int), average="weighted", zero_division=0))
        if wf1 > best_wf1:
            best_wf1, best_th = wf1, float(th)
    return round(best_th, 3), round(best_wf1 * 100, 2)


def eval_coarse(probs: np.ndarray, y_true: np.ndarray, th: float) -> dict:
    pred = (probs >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "coarse_weighted_f1": round(float(f1_score(y_true, pred, average="weighted", zero_division=0)) * 100, 2),
        "coarse_macro_f1":    round(float(f1_score(y_true, pred, average="macro", zero_division=0)) * 100, 2),
        "coarse_accuracy":    round(float(accuracy_score(y_true, pred)) * 100, 2),
        "coarse_roc_auc":     round(float(roc_auc_score(y_true, probs)) * 100, 2),
        "errors":             int(fp + fn),
        "confusion_matrix":   {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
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

    y_dev = dev_df["Hostile"].values.astype(int)
    y_c21 = test_c21["Hostile"].values.astype(int)
    y_m25 = test_m25["Hostile"].values.astype(int)
    c21_oof_mask = (dev_df["source"].astype(str) == "constraint21").values

    # Load all available model probability bundles
    active_names, loaded = [], []
    for name, mdir in MODEL_DIRS:
        if (mdir / "probs_oof_dev.npz").exists():
            active_names.append(name)
            loaded.append({
                "oof": np.load(mdir / "probs_oof_dev.npz"),
                "c21": np.load(mdir / "probs_test_c21.npz"),
                "m25": np.load(mdir / "probs_test_mentor2526.npz"),
                "meta": json.loads((mdir / "metrics_summary.json").read_text(encoding="utf-8")),
            })

    print(f"\n{'#'*76}")
    print(f"FINE-TO-COARSE NESTED OOF META-STACKER | {TRACK} | MODELS: {active_names}")
    print(f"{'#'*76}")

    X_dev = build_meta_features(loaded, "oof")
    X_c21 = build_meta_features(loaded, "c21")
    X_m25 = build_meta_features(loaded, "m25")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    strat_keys = make_stratify_key(dev_df, 5)

    # Select L2 regularization strength C strictly by nested OOF log-loss / WF1
    best_C, best_oof_auc, best_oof_p = 0.1, -1.0, None
    best_c21_p, best_m25_p = None, None

    for C in [0.005, 0.01, 0.03, 0.1, 0.3, 1.0]:
        oof_p = np.zeros(len(dev_df), dtype=np.float64)
        c21_preds, m25_preds = [], []
        for tr_idx, va_idx in skf.split(X_dev, strat_keys):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
            clf.fit(X_dev[tr_idx], y_dev[tr_idx])
            oof_p[va_idx] = clf.predict_proba(X_dev[va_idx])[:, 1]
            c21_preds.append(clf.predict_proba(X_c21)[:, 1])
            m25_preds.append(clf.predict_proba(X_m25)[:, 1])

        auc = float(roc_auc_score(y_dev, oof_p))
        th_tmp, wf1_tmp = tune_threshold(oof_p, y_dev)
        print(f"  Nested OOF (C={C:<5}) -> All-Dev WF1={wf1_tmp:.2f}% (th={th_tmp}) | AUC={auc*100:.2f}%")
        if auc > best_oof_auc:
            best_oof_auc, best_C = auc, C
            best_oof_p = oof_p
            best_c21_p = np.mean(c21_preds, axis=0)
            best_m25_p = np.mean(m25_preds, axis=0)

    # Tune two leak-free OOF thresholds:
    #   (1) Global OOF (all 7,034 dev rows)
    #   (2) Domain-matched C21 OOF (6,481 constraint21 dev rows -> zero test leakage)
    th_global, _ = tune_threshold(best_oof_p, y_dev)
    th_c21_oof, _ = tune_threshold(best_oof_p[c21_oof_mask], y_dev[c21_oof_mask])

    print(f"\nLocked Best C={best_C} | Global OOF th={th_global} | C21-Domain OOF th={th_c21_oof}")

    m_oof = eval_coarse(best_oof_p, y_dev, th_global)
    m_c21_glob = eval_coarse(best_c21_p, y_c21, th_global)
    m_c21_dom  = eval_coarse(best_c21_p, y_c21, th_c21_oof)
    m_m25_glob = eval_coarse(best_m25_p, y_m25, th_global)

    print(f"\n--- OOF_ALL_DEV (Global th={th_global}) ---")
    print(f"  WF1={m_oof['coarse_weighted_f1']:.2f}% | AUC={m_oof['coarse_roc_auc']:.2f}% | Errors={m_oof['errors']} | CM={m_oof['confusion_matrix']}")

    print(f"\n--- TEST_C21 (Global OOF th={th_global}) ---")
    print(f"  WF1={m_c21_glob['coarse_weighted_f1']:.2f}% | AUC={m_c21_glob['coarse_roc_auc']:.2f}% | Errors={m_c21_glob['errors']} | CM={m_c21_glob['confusion_matrix']}")

    print(f"\n--- TEST_C21 (Domain-Matched C21 OOF th={th_c21_oof}) ---")
    print(f"  WF1={m_c21_dom['coarse_weighted_f1']:.2f}% | AUC={m_c21_dom['coarse_roc_auc']:.2f}% | Errors={m_c21_dom['errors']} | CM={m_c21_dom['confusion_matrix']}")

    print(f"\n--- TEST_MENTOR2526 (Global OOF th={th_global}) ---")
    print(f"  WF1={m_m25_glob['coarse_weighted_f1']:.2f}% | AUC={m_m25_glob['coarse_roc_auc']:.2f}% | Errors={m_m25_glob['errors']} | CM={m_m25_glob['confusion_matrix']}")

    # Save stacked outputs
    out_dir = Path("ml/experiments") / f"run_metastack_{len(active_names)}models" / TRACK
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "track": TRACK,
        "models": active_names,
        "best_C": best_C,
        "th_global_oof": th_global,
        "th_c21_domain_oof": th_c21_oof,
        "oof_all_dev": m_oof,
        "test_c21_global_th": m_c21_glob,
        "test_c21_domain_th": m_c21_dom,
        "test_mentor2526": m_m25_glob,
    }
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez(out_dir / "probs_stacked.npz", oof_c=best_oof_p, c21_c=best_c21_p, m25_c=best_m25_p)
    print(f"\nSaved meta-stacker summary -> {out_dir / 'metrics_summary.json'}")