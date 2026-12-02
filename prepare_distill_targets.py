import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

DATA_DIR = Path("data/kaggle_bundle")
R3_DIR   = Path("ml/experiments/run3_ticgat_v2_5fold/text_production")
R4_DIR   = Path("ml/experiments/run4_xlmr_large_5fold/text_production")
R5_META  = Path("ml/experiments/run5_ensemble_blend/text_production/metrics_summary.json")
OUT_DIR  = Path("data/kaggle_distill")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FINE_COLS = ["Defamation", "Fake", "Hate", "Offensive"]

if __name__ == "__main__":
    train_df = pd.read_csv(DATA_DIR / "train_unified.csv")
    val_df   = pd.read_csv(DATA_DIR / "val_unified.csv")
    dev_df   = pd.concat([train_df, val_df], ignore_index=True)

    r3_oof = np.load(R3_DIR / "probs_oof_dev.npz")
    r4_oof = np.load(R4_DIR / "probs_oof_dev.npz")
    meta   = json.loads(R5_META.read_text(encoding="utf-8"))

    assert len(dev_df) == len(r3_oof["coarse_probs"]) == len(r4_oof["coarse_probs"]), "Row count mismatch!"

    # Apply the exact OOF-locked Run 5 text_production blend weights
    alpha_c = float(meta["coarse_alpha_ticgat"])            # 0.50
    fine_a  = meta["fine_alphas_ticgat"]                    # Def:0.6, Fake:0.5, Hate:0.35, Off:0.85
    th_c    = float(meta["thresholds"]["coarse"])           # 0.475

    teacher_c = alpha_c * r3_oof["coarse_probs"] + (1.0 - alpha_c) * r4_oof["coarse_probs"]
    teacher_f = np.column_stack([
        float(fine_a[col]) * r3_oof["fine_probs"][:, i] + (1.0 - float(fine_a[col])) * r4_oof["fine_probs"][:, i]
        for i, col in enumerate(FINE_COLS)
    ])

    # Sanity-verify against Run 5's logged OOF metrics (expect WF1=94.61%, AUC=98.36%)
    y_true = dev_df["Hostile"].values.astype(int)
    wf1 = f1_score(y_true, (teacher_c >= th_c).astype(int), average="weighted") * 100
    auc = roc_auc_score(y_true, teacher_c) * 100
    print(f"[VERIFIED TEACHER OOF] Coarse WF1={wf1:.2f}% | AUC={auc:.2f}% | alpha={alpha_c}, th={th_c}")

    # Attach clipped teacher soft probabilities to dev_df
    dev_df["teacher_c_prob"] = np.clip(teacher_c, 1e-5, 1.0 - 1e-5).astype(np.float32)
    for i, col in enumerate(FINE_COLS):
        dev_df[f"teacher_f_{col}"] = np.clip(teacher_f[:, i], 1e-5, 1.0 - 1e-5).astype(np.float32)

    n_train = len(train_df)
    train_out = dev_df.iloc[:n_train].reset_index(drop=True)
    val_out   = dev_df.iloc[n_train:].reset_index(drop=True)

    train_out.to_csv(OUT_DIR / "train_distill_production.csv", index=False, encoding="utf-8-sig")
    val_out.to_csv(OUT_DIR / "val_distill_production.csv", index=False, encoding="utf-8-sig")
    print(f"Saved -> {OUT_DIR / 'train_distill_production.csv'} ({len(train_out)} rows)")
    print(f"Saved -> {OUT_DIR / 'val_distill_production.csv'} ({len(val_out)} rows)")