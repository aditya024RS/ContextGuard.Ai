import re
import unicodedata
from pathlib import Path
import pandas as pd
import emoji

# === INPUTS & OUTPUT ===
C21_DIR    = Path("data/clean/constraint2021")
MENTOR_DIR = Path("data/clean/mentor_2025_2026")
BUNDLE_DIR = Path("data/kaggle_bundle")
BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

LABEL_COLS = ["Non-Hostile", "Hostile", "Defamation", "Fake", "Hate", "Offensive"]
FINE_COLS  = ["Defamation", "Fake", "Hate", "Offensive"]

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
URL_RE        = re.compile(r"(?:https?://\S+|www\.\S+|pic\.twitter\.com/\S+)", re.IGNORECASE)
MENTION_RE    = re.compile(r"@\w+")
HASHTAG_RE    = re.compile(r"#(\S+)")
MULTI_WS_RE   = re.compile(r"\s+")
REPEAT_CH_RE  = re.compile(r"(.)\1{4,}")


def norm_dedup(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = URL_RE.sub("", text)
    text = MENTION_RE.sub("", text)
    return MULTI_WS_RE.sub(" ", text).strip()


def make_text_benchmark(text: str) -> str:
    """Matches standard CONSTRAINT-2021 paper preprocessing (keeps HTTPURL & @USER)."""
    s = unicodedata.normalize("NFC", str(text))
    s = URL_RE.sub(" HTTPURL ", s)
    s = MENTION_RE.sub(" @USER ", s)
    s = REPEAT_CH_RE.sub(r"\1\1\1", s)
    return MULTI_WS_RE.sub(" ", s).strip()


def make_text_production(text: str) -> str:
    """Debiased preprocessing for real-world Tier 1 deployment (eliminates -79% URL shortcut)."""
    s = unicodedata.normalize("NFC", str(text))
    s = URL_RE.sub(" ", s)               # Remove URLs completely
    s = MENTION_RE.sub(" ", s)           # Remove @handles completely
    s = HASHTAG_RE.sub(r"\1", s)         # Strip '#' symbol, keep topic word
    s = REPEAT_CH_RE.sub(r"\1\1\1", s)   # Cap extreme character elongation
    return MULTI_WS_RE.sub(" ", s).strip()


def load_clean_csv(path: Path, source: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["Post"] = df["Post"].fillna("").astype(str)
    df["source"] = source
    df["_norm"] = df["Post"].apply(norm_dedup)
    return df


def print_bias_audit(title: str, df: pd.DataFrame, col: str) -> None:
    print(f"\n--- Shortcut Audit on '{col}' ({title}, n={len(df)}) ---")
    s = df[col].fillna("").astype(str)
    feats = {
        "has_url":       s.str.contains(r"https?://|www\.|HTTPURL", regex=True),
        "has_mention":   s.str.contains(r"@\w+|@USER", regex=True),
        "has_hashtag":   s.str.contains(r"#\S+", regex=True),
        "has_emoji":     s.apply(lambda x: emoji.emoji_count(x) > 0),
        "has_latin_mix": s.str.contains(r"[A-Za-z]{3,}", regex=True),
    }
    for fname, mask in feats.items():
        hr = mask[df["Hostile"] == 1].mean() * 100
        nr = mask[df["Non-Hostile"] == 1].mean() * 100
        print(f"  {fname:<15}: Hostile={hr:5.1f}% | Non-Hostile={nr:5.1f}% | Gap={hr - nr:+5.1f}%")


if __name__ == "__main__":
    # 1. Load all 6 clean splits
    c21_train = load_clean_csv(C21_DIR / "constraint21_train.csv", "constraint21")
    c21_val   = load_clean_csv(C21_DIR / "constraint21_val.csv",   "constraint21")
    c21_test  = load_clean_csv(C21_DIR / "constraint21_test.csv",  "constraint21")

    m25_train = load_clean_csv(MENTOR_DIR / "mentor_25_26_train.csv", "mentor_25_26")
    m25_val   = load_clean_csv(MENTOR_DIR / "mentor_25_26_val.csv",   "mentor_25_26")
    m25_test  = load_clean_csv(MENTOR_DIR / "mentor_25_26_test.csv",  "mentor_25_26")

    # 2. Inspect & scrub CONSTRAINT-2021 train/val ONLY (keep official 1,653 test untouched)
    print("=== SCRUBBING CONSTRAINT-2021 TRAIN & VAL ===")
    non_dev_mask = ~c21_train["Post"].str.contains(DEVANAGARI_RE)
    if non_dev_mask.any():
        print(f"  Dropping {int(non_dev_mask.sum())} non-Devanagari row(s) from c21_train:")
        for _, r in c21_train[non_dev_mask].iterrows():
            print(f"    ID={r['SL No.']} | Hostile={r['Hostile']} | Post={r['Post'][:90]!r}")
        c21_train = c21_train[~non_dev_mask].copy()

    # Deduplicate within c21_train
    n_before = len(c21_train)
    c21_train = c21_train.drop_duplicates(subset=["_norm"], keep="first").copy()
    print(f"  Dropped {n_before - len(c21_train)} within-split duplicate(s) from c21_train")

    # Remove cross-split overlaps (priority: test > val > train)
    test_norms = set(c21_test["_norm"]) | set(m25_test["_norm"])

    val_leak = c21_val["_norm"].isin(test_norms)
    print(f"  Dropped {int(val_leak.sum())} test-leaked row(s) from c21_val")
    c21_val = c21_val[~val_leak].copy()

    val_norms = set(c21_val["_norm"]) | set(m25_val["_norm"])
    train_test_leak = c21_train["_norm"].isin(test_norms)
    train_val_leak  = (~train_test_leak) & c21_train["_norm"].isin(val_norms)
    print(f"  Dropped {int(train_test_leak.sum())} test-leaked & {int(train_val_leak.sum())} val-leaked row(s) from c21_train")
    c21_train = c21_train[~(train_test_leak | train_val_leak)].copy()

    # 3. Combine train & val pools
    train_unified = pd.concat([c21_train, m25_train], ignore_index=True)
    val_unified   = pd.concat([c21_val,   m25_val],   ignore_index=True)

    # 4. Generate dual text columns across all 4 export tables
    exports = {
        "train_unified.csv":              train_unified,
        "val_unified.csv":                val_unified,
        "test_constraint21_official.csv": c21_test.copy(),
        "test_mentor2526.csv":            m25_test.copy(),
    }

    OUT_COLS = ["sample_id", "source", "Post", "text_benchmark", "text_production"] + LABEL_COLS

    print("\n=== EXPORTING KAGGLE BUNDLE ===")
    for fname, df in exports.items():
        prefix = fname.replace(".csv", "")
        df["sample_id"]       = [f"{prefix}_{i:05d}" for i in range(1, len(df) + 1)]
        df["text_benchmark"]  = df["Post"].apply(make_text_benchmark)
        df["text_production"] = df["Post"].apply(make_text_production)

        # Safety check: drop any train/val row that became empty after stripping URLs/mentions
        empty_prod = df["text_production"].str.strip() == ""
        if empty_prod.any():
            print(f"  [WARN] {fname}: {int(empty_prod.sum())} row(s) became empty after URL/mention stripping.")
            if fname.startswith(("train_", "val_")):
                df = df[~empty_prod].copy()
            else:
                df.loc[empty_prod, "text_production"] = df.loc[empty_prod, "text_benchmark"]

        out_path = BUNDLE_DIR / fname
        df[OUT_COLS].to_csv(out_path, index=False, encoding="utf-8-sig")

        h_pct = df["Hostile"].mean() * 100
        src_counts = df["source"].value_counts().to_dict()
        print(f"  {fname:<32} | rows={len(df):>5} | Hostile={h_pct:5.2f}% | sources={src_counts}")

    # 5. Re-verify zero leakage & audit debiased features
    s_tr = set(train_unified["_norm"])
    s_va = set(val_unified["_norm"])
    s_tc = set(c21_test["_norm"])
    s_tm = set(m25_test["_norm"])
    assert len(s_tr & s_va) == 0, "Leakage: train ∩ val"
    assert len(s_tr & s_tc) == 0, "Leakage: train ∩ c21_test"
    assert len(s_tr & s_tm) == 0, "Leakage: train ∩ m25_test"
    assert len(s_va & s_tc) == 0, "Leakage: val ∩ c21_test"
    assert len(s_va & s_tm) == 0, "Leakage: val ∩ m25_test"

    print_bias_audit("Unified Train — Benchmark Text",  train_unified, "text_benchmark")
    print_bias_audit("Unified Train — Production Text", train_unified, "text_production")

    print("\nKAGGLE BUNDLE READY -> data/kaggle_bundle/ (ALL LEAKAGE CHECKS PASSED)")