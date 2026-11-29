import re
import unicodedata
from pathlib import Path
import pandas as pd
import emoji

# === PATHS ===
RAW_ROOT   = Path("data/raw/constraint2021")
OUT_DIR    = Path("data/clean/constraint2021")
MENTOR_DIR = Path("data/clean/mentor_2025_2026")
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLS_8     = ["SL No.", "Post", "Non-Hostile", "Hostile", "Defamation", "Fake", "Hate", "Offensive"]
LABEL_COLS = ["Non-Hostile", "Hostile", "Defamation", "Fake", "Hate", "Offensive"]
FINE_COLS  = ["Defamation", "Fake", "Hate", "Offensive"]
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

TOKEN_MAP = {
    "non-hostile": "Non-Hostile",
    "hostile":     "Hostile",
    "defamation":  "Defamation",
    "defame":      "Defamation",
    "fake":        "Fake",
    "hate":        "Hate",
    "offensive":   "Offensive",
    "offense":     "Offensive",
    "offence":     "Offensive",
}


def read_any(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def find_col(columns: list[str], candidates: list[str]) -> str | None:
    norm_map = {re.sub(r"[\s_]+", " ", str(c).strip().lower()): c for c in columns}
    for cand in candidates:
        key = re.sub(r"[\s_]+", " ", cand.strip().lower())
        if key in norm_map:
            return norm_map[key]
    return None


def infer_split_name(path: Path) -> str:
    name = path.stem.lower()
    if "train" in name:
        return "train"
    if "valid" in name or "val" in name or "dev" in name:
        return "val"
    if "test" in name:
        return "test"
    return path.stem


def parse_label_set(raw_val) -> tuple[dict[str, int] | None, str | None]:
    flags = {c: 0 for c in LABEL_COLS}
    if pd.isna(raw_val):
        return flags, None

    s = unicodedata.normalize("NFC", str(raw_val)).strip().lower()
    if s in {"", "nan", "none", "null"}:
        return flags, None

    s = re.sub(r"\bnon[\s\-_]*hostile\b", "non-hostile", s)
    s = re.sub(r"\bfake[\s\-_]*news\b", "fake", s)
    s = re.sub(r"\bhate[\s\-_]*speech\b", "hate", s)

    tokens = [t.strip(" .") for t in re.split(r"[,;/|+&\n\s]+", s) if t.strip(" .")]
    if not tokens:
        return flags, None

    unknown = [t for t in tokens if t not in TOKEN_MAP]
    if unknown:
        return None, f"unknown_label_token:{'|'.join(sorted(set(unknown)))}"

    for tok in tokens:
        flags[TOKEN_MAP[tok]] = 1

    if any(flags[c] == 1 for c in FINE_COLS):
        flags["Hostile"] = 1

    return flags, None


def clean_post(val) -> str:
    if pd.isna(val):
        return ""
    return unicodedata.normalize("NFC", str(val)).replace("\r\n", "\n").replace("\r", "\n").strip()


def norm_dedup(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+|@\w+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def convert_file(path: Path, split_name: str, audit_logs: list[dict]) -> pd.DataFrame | None:
    df = read_any(path)
    df.columns = [str(c).strip() for c in df.columns]

    id_col    = find_col(list(df.columns), ["Unique ID", "SL No.", "ID"])
    post_col  = find_col(list(df.columns), ["Post", "Posts", "Text", "Tweet"])
    label_col = find_col(list(df.columns), ["Labels Set", "Label Set", "Labels", "Label"])

    if not post_col:
        print(f"[SKIPPED] {path.name} — no Post column found (cols={list(df.columns)})")
        return None

    if not label_col:
        print(f"[WARNING] {path.name} ({len(df)} rows) has NO label column! (cols={list(df.columns)})")
        return None

    print(f"[LOAD] {path.relative_to(RAW_ROOT)} | split={split_name} | rows={len(df)} | cols=({id_col}, {post_col}, {label_col})")

    rows = []
    for idx, row in df.iterrows():
        orig_id = str(idx + 1) if (not id_col or pd.isna(row[id_col])) else str(row[id_col]).strip()
        post = clean_post(row[post_col])
        raw_lbl = "" if pd.isna(row[label_col]) else str(row[label_col]).strip()

        flags, parse_err = parse_label_set(row[label_col])
        reason = parse_err

        if reason is None and flags is not None:
            all_zero = sum(flags.values()) == 0
            if post == "" and all_zero:
                reason = "empty_row"
            elif post == "":
                reason = "empty_post"
            elif all_zero:
                reason = "unlabeled_row"
            else:
                nh, h = flags["Non-Hostile"], flags["Hostile"]
                fine_sum = sum(flags[c] for c in FINE_COLS)
                if nh == 1 and h == 1:
                    reason = "coarse_contradiction"
                elif nh == 0 and h == 0:
                    reason = "missing_coarse_label"
                elif nh == 1 and fine_sum > 0:
                    reason = "nonhostile_with_fine_tags"
                elif h == 1 and fine_sum == 0:
                    reason = "hostile_missing_fine_tags"

        if reason is not None:
            audit_logs.append({
                "split": split_name,
                "row_idx": idx + 2,
                "orig_id": orig_id,
                "reason": reason,
                "raw_label_set": raw_lbl,
                "Post": post,
            })
        else:
            rec = {"SL No.": orig_id, "Post": post, "_norm": norm_dedup(post)}
            rec.update(flags)  # type: ignore[arg-type]
            rows.append(rec)

    return pd.DataFrame(rows, columns=COLS_8 + ["_norm"])


def print_audit_stats(name: str, df: pd.DataFrame) -> None:
    print(f"\n{'='*64}\nCONSTRAINT-2021 SPLIT: {name.upper()} | Rows: {len(df)}\n{'='*64}")
    for col in LABEL_COLS:
        cnt = int(df[col].sum())
        print(f"  {col:<12}: {cnt:>5} ({cnt / len(df) * 100:5.2f}%)")

    w_len = df["Post"].str.split().str.len()
    wq = w_len.quantile([0.5, 0.9, 0.95, 0.99]).to_dict()
    print(f"\n  Word len — med:{wq[0.5]:.0f}, p90:{wq[0.9]:.0f}, p95:{wq[0.95]:.0f}, p99:{wq[0.99]:.0f}, max:{w_len.max()}")

    feats = {
        "has_url":        df["Post"].str.contains(r"https?://|www\.", regex=True),
        "has_mention":    df["Post"].str.contains(r"@\w+", regex=True),
        "has_hashtag":    df["Post"].str.contains(r"#\S+", regex=True),
        "has_emoji":      df["Post"].apply(lambda s: emoji.emoji_count(s) > 0),
        "has_latin_mix":  df["Post"].str.contains(r"[A-Za-z]{3,}", regex=True),
        "has_devanagari": df["Post"].str.contains(DEVANAGARI_RE),
    }
    print("  Shortcut Feature Rates (Hostile vs Non-Hostile):")
    for fname, mask in feats.items():
        hr = mask[df["Hostile"] == 1].mean() * 100
        nr = mask[df["Non-Hostile"] == 1].mean() * 100
        print(f"    {fname:<15}: Hostile={hr:5.1f}% | Non-Hostile={nr:5.1f}% | Gap={hr - nr:+5.1f}%")

    dups = int(df["_norm"].duplicated().sum())
    non_dev = int((~feats["has_devanagari"]).sum())
    print(f"  Within-split normalized duplicates: {dups} | Non-Devanagari rows: {non_dev}")


if __name__ == "__main__":
    if not RAW_ROOT.exists():
        raise FileNotFoundError(f"Clone CONSTRAINT-2021 first into: {RAW_ROOT.resolve()}")

    files = sorted(
        p for p in RAW_ROOT.rglob("*")
        if p.is_file() and ".git" not in p.parts and p.suffix.lower() in {".csv", ".xlsx", ".xls"}
    )
    if not files:
        raise FileNotFoundError(f"No CSV/Excel files found under {RAW_ROOT.resolve()}")

    audit_logs: list[dict] = []
    splits: dict[str, pd.DataFrame] = {}

    for f in files:
        sname = infer_split_name(f)
        if sname in splits:
            sname = f.stem  # Avoid silent overwrite if duplicate split names exist
        converted = convert_file(f, sname, audit_logs)
        if converted is not None:
            splits[sname] = converted

    # Export clean 8-column CSVs (keeping official benchmark test set untouched for fair comparison)
    print("\n=== EXPORTING CONSTRAINT-2021 8-COLUMN CSVs ===")
    for sname, df in splits.items():
        out_path = OUT_DIR / f"constraint21_{sname}.csv"
        df[COLS_8].to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"  {sname:<8}: {len(df):>5} rows -> {out_path}")
        print_audit_stats(sname, df)

    # 1. Internal cross-split overlap check
    print(f"\n{'='*64}\nINTERNAL CROSS-SPLIT OVERLAP (CONSTRAINT-2021)\n{'='*64}")
    sets = {k: set(v["_norm"]) for k, v in splits.items()}
    keys = list(sets.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            print(f"  {a} ∩ {b}: {len(sets[a] & sets[b])} overlapping posts")

    # 2. Cross-dataset overlap check against cleaned mentor_2025_2026 CSVs
    mentor_files = sorted(MENTOR_DIR.glob("mentor_25_26_*.csv"))
    if mentor_files:
        print(f"\n{'='*64}\nCROSS-DATASET OVERLAP (CONSTRAINT-2021 ∩ MENTOR 2025-2026)\n{'='*64}")
        mentor_sets = {}
        for mf in mentor_files:
            mdf = pd.read_csv(mf, encoding="utf-8-sig")
            mentor_sets[mf.stem] = set(mdf["Post"].fillna("").astype(str).apply(norm_dedup))
        for ck, cset in sets.items():
            for mk, mset in mentor_sets.items():
                ov = len(cset & mset)
                if ov > 0:
                    print(f"  [OVERLAP] constraint21_{ck} ∩ {mk}: {ov} posts")
        total_cross = sum(len(cset & mset) for cset in sets.values() for mset in mentor_sets.values())
        if total_cross == 0:
            print("  0 overlapping posts between CONSTRAINT-2021 and Mentor 2025-2026.")

    # Save audit log if any bad rows were found
    audit_path = OUT_DIR / "constraint21_dropped_audit.csv"
    audit_df = pd.DataFrame(audit_logs, columns=["split", "row_idx", "orig_id", "reason", "raw_label_set", "Post"])
    audit_df.to_csv(audit_path, index=False, encoding="utf-8-sig")
    print(f"\nDropped/invalid rows logged: {len(audit_df)} -> {audit_path}")
    if len(audit_df) > 0:
        print(audit_df.groupby(["split", "reason"]).size().to_string())