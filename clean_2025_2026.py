import re
import unicodedata
from pathlib import Path
import pandas as pd

# === PATHS ===
RAW_DIR = Path("data/raw/mentor_2025_2026")
OUT_DIR = Path("data/clean/mentor_2025_2026")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "train": RAW_DIR / "train_Alldatasets.xlsx",
    "val":   RAW_DIR / "validation_Alldatasets.xlsx",
    "test":  RAW_DIR / "test_Alldatasets.xlsx",
}

DROP_NON_DEVANAGARI = True  # Drops 100% pure-English rows to prevent language bias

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


def find_col(columns: list[str], candidates: list[str]) -> str | None:
    norm_map = {re.sub(r"[\s_]+", " ", str(c).strip().lower()): c for c in columns}
    for cand in candidates:
        key = re.sub(r"[\s_]+", " ", cand.strip().lower())
        if key in norm_map:
            return norm_map[key]
    return None


def parse_label_set(raw_val) -> tuple[dict[str, int] | None, str | None]:
    """Parse multi-label 'Label Set' string into the 6 binary flags."""
    flags = {c: 0 for c in LABEL_COLS}
    if pd.isna(raw_val):
        return flags, None

    s = unicodedata.normalize("NFC", str(raw_val)).strip().lower()
    if s in {"", "nan", "none", "null"}:
        return flags, None

    # Collapse multi-word label variants BEFORE splitting on whitespace/delimiters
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

    # Standard CONSTRAINT-2021 rule: any fine-grained tag implies Hostile = 1
    if any(flags[c] == 1 for c in FINE_COLS):
        flags["Hostile"] = 1

    return flags, None


def clean_post_text(val) -> str:
    if pd.isna(val):
        return ""
    text = unicodedata.normalize("NFC", str(val))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def norm_for_dedup(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"https?://\S+|www\.\S+|@\w+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def load_and_transform(split_name: str, path: Path, audit_logs: list[dict]) -> tuple[pd.DataFrame, int]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path.resolve()}")

    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]

    id_col    = find_col(list(df.columns), ["Unique ID", "SL No.", "ID"])
    post_col  = find_col(list(df.columns), ["Post", "Posts", "Text", "Tweet"])
    label_col = find_col(list(df.columns), ["Label Set", "Labels Set", "Label", "Labels"])

    if not post_col or not label_col:
        raise ValueError(
            f"[{path.name}] Could not find Post / Label Set columns.\n"
            f"Found columns: {list(df.columns)}"
        )

    raw_count = len(df)
    print(f"[LOAD] {path.name:<28} | rows={raw_count:>4} | cols=({id_col}, {post_col}, {label_col})")

    kept_rows = []
    for idx, row in df.iterrows():
        excel_row = idx + 2  # Header is row 1
        orig_id = "" if (not id_col or pd.isna(row[id_col])) else str(row[id_col]).strip()
        post = clean_post_text(row[post_col])
        raw_lbl = "" if pd.isna(row[label_col]) else str(row[label_col]).strip()

        flags, parse_err = parse_label_set(row[label_col])
        reason = parse_err

        if reason is None and flags is not None:
            all_zero = sum(flags.values()) == 0
            if post == "" and all_zero:
                reason = "empty_excel_row"
            elif post == "":
                reason = "empty_post"
            elif all_zero:
                reason = "unlabeled_row"
            else:
                nh = flags["Non-Hostile"]
                h = flags["Hostile"]
                fine_sum = sum(flags[c] for c in FINE_COLS)

                if nh == 1 and h == 1:
                    reason = "coarse_contradiction"
                elif nh == 0 and h == 0:
                    reason = "missing_coarse_label"
                elif nh == 1 and fine_sum > 0:
                    reason = "nonhostile_with_fine_tags"
                elif h == 1 and fine_sum == 0:
                    reason = "hostile_missing_fine_tags"
                elif DROP_NON_DEVANAGARI and not DEVANAGARI_RE.search(post):
                    reason = "no_devanagari_script"

        if reason is not None:
            audit_logs.append({
                "split": split_name,
                "excel_row": excel_row,
                "orig_id": orig_id,
                "reason": reason,
                "raw_label_set": raw_lbl,
                "Post": post,
            })
        else:
            rec = {
                "SL No.": orig_id,
                "Post": post,
                "_orig_id": orig_id,
                "_excel_row": excel_row,
                "_raw_label_set": raw_lbl,
            }
            rec.update(flags)  # type: ignore[arg-type]
            kept_rows.append(rec)

    clean_df = pd.DataFrame(
        kept_rows, columns=COLS_8 + ["_orig_id", "_excel_row", "_raw_label_set"]
    )
    clean_df["_norm"] = clean_df["Post"].apply(norm_for_dedup)

    # Deduplicate within the same split (keep first occurrence)
    dup_mask = clean_df["_norm"].duplicated(keep="first")
    if dup_mask.any():
        first_lookup = clean_df[~dup_mask].set_index("_norm")[LABEL_COLS]
        for _, row in clean_df[dup_mask].iterrows():
            orig = first_lookup.loc[row["_norm"]]
            conflict = not (row[LABEL_COLS].values == orig.values).all()
            if conflict:
                print(
                    f"  [WARN] Within-{split_name} duplicate with CONFLICTING labels "
                    f"at Excel row {int(row['_excel_row'])} (ID: {row['_orig_id']})"
                )
            audit_logs.append({
                "split": split_name,
                "excel_row": int(row["_excel_row"]),
                "orig_id": row["_orig_id"],
                "reason": "within_split_duplicate_conflict" if conflict else "within_split_duplicate",
                "raw_label_set": row["_raw_label_set"],
                "Post": row["Post"],
            })
        clean_df = clean_df[~dup_mask].copy()

    return clean_df, raw_count


def scrub_cross_split_leakage(dfs: dict[str, pd.DataFrame], audit_logs: list[dict]) -> None:
    """Enforce zero overlap with strict priority: test > val > train."""
    pairs = [
        ("val", "test", "val_test_leakage"),
        ("train", "test", "train_test_leakage"),
        ("train", "val", "train_val_leakage"),
    ]
    print("\n=== CROSS-SPLIT LEAKAGE CHECK & SCRUB ===")
    for drop_from, keep_in, reason in pairs:
        keep_map = dfs[keep_in].set_index("_norm")[LABEL_COLS]
        leak_mask = dfs[drop_from]["_norm"].isin(keep_map.index)
        print(f"  {drop_from} ∩ {keep_in}: {int(leak_mask.sum())} overlapping row(s)")

        for _, row in dfs[drop_from][leak_mask].iterrows():
            ref_labels = keep_map.loc[row["_norm"]]
            matches = (row[LABEL_COLS].values == ref_labels.values).all()
            print(
                f"    Dropping {drop_from} Excel row {int(row['_excel_row'])} "
                f"(ID: {row['_orig_id']}) | Labels match {keep_in}? {matches}"
            )
            if not matches:
                print(f"      {drop_from:<5}: {row[LABEL_COLS].to_dict()}")
                print(f"      {keep_in:<5}: {ref_labels.to_dict()}")

            audit_logs.append({
                "split": drop_from,
                "excel_row": int(row["_excel_row"]),
                "orig_id": row["_orig_id"],
                "reason": reason,
                "raw_label_set": row["_raw_label_set"],
                "Post": row["Post"],
            })

        dfs[drop_from] = dfs[drop_from][~leak_mask].copy()


if __name__ == "__main__":
    audit_logs: list[dict] = []
    raw_counts: dict[str, int] = {}
    dfs: dict[str, pd.DataFrame] = {}

    for split_name, path in FILES.items():
        dfs[split_name], raw_counts[split_name] = load_and_transform(split_name, path, audit_logs)

    scrub_cross_split_leakage(dfs, audit_logs)

    print("\n=== EXPORTED 8-COLUMN CLEAN CSVs ===")
    for split_name, df in dfs.items():
        out_df = df[COLS_8].reset_index(drop=True)
        out_df["SL No."] = range(1, len(out_df) + 1)
        out_path = OUT_DIR / f"mentor_25_26_{split_name}.csv"
        out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

        dropped_n = raw_counts[split_name] - len(out_df)
        counts_str = " | ".join(f"{c}={int(out_df[c].sum())}" for c in LABEL_COLS)
        print(
            f"  {split_name:<5}: {raw_counts[split_name]:>4} raw -> {len(out_df):>4} clean "
            f"(dropped {dropped_n:>2}) -> {out_path}"
        )
        print(f"         {counts_str}")

    audit_path = OUT_DIR / "dropped_rows_audit.csv"
    audit_cols = ["split", "excel_row", "orig_id", "reason", "raw_label_set", "Post"]
    audit_df = pd.DataFrame(audit_logs, columns=audit_cols)
    audit_df.to_csv(audit_path, index=False, encoding="utf-8-sig")

    print(f"\n=== DROPPED ROWS SUMMARY (Total: {len(audit_df)}) ===")
    if len(audit_df) > 0:
        print(audit_df.groupby(["split", "reason"]).size().to_string())
        # Highlight any typos so you can inspect them immediately
        typos = audit_df[audit_df["reason"].str.startswith("unknown_label_token")]
        if len(typos) > 0:
            print("\n[ACTION NEEDED] Unknown label tokens found (possible typos):")
            print(typos[["split", "excel_row", "orig_id", "raw_label_set"]].to_string(index=False))
    else:
        print("  None")
    print(f"Audit log saved -> {audit_path}")

    # Hard verification assertions
    s_train, s_val, s_test = (set(dfs[k]["_norm"]) for k in ("train", "val", "test"))
    assert len(s_train & s_test) == 0, "Leakage remains: train ∩ test"
    assert len(s_train & s_val) == 0, "Leakage remains: train ∩ val"
    assert len(s_val & s_test) == 0, "Leakage remains: val ∩ test"
    for split_name, df in dfs.items():
        assert ((df["Non-Hostile"] + df["Hostile"]) == 1).all(), f"Bad coarse label in {split_name}"
        assert ((df["Hostile"] == 0) | (df[FINE_COLS].sum(axis=1) > 0)).all(), f"Hostile w/o fine tag in {split_name}"
        assert ((df["Non-Hostile"] == 0) | (df[FINE_COLS].sum(axis=1) == 0)).all(), f"NH w/ fine tag in {split_name}"

    print("\nALL INTEGRITY ASSERTIONS PASSED.")