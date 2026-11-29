from pathlib import Path
import pandas as pd

BASE = Path("ml/experiments/run1_indicbertv2_baseline")
FINE_COLS = ["Defamation", "Fake", "Hate", "Offensive"]

bench = pd.read_csv(BASE / "text_benchmark/val_errors.csv", encoding="utf-8-sig")
prod  = pd.read_csv(BASE / "text_production/val_errors.csv", encoding="utf-8-sig")


def summarize(name: str, df: pd.DataFrame, text_col: str) -> None:
    print(f"\n{'='*72}\nERROR AUDIT: {name.upper()} (total={len(df)})\n{'='*72}")
    fp = df[(df["Hostile"] == 0) & (df["pred_coarse"] == 1)]
    fn = df[(df["Hostile"] == 1) & (df["pred_coarse"] == 0)]
    print(f"FP (Safe -> Hostile): {len(fp)} | FN (Hostile -> Safe): {len(fn)}")
    print("Errors by source:", df["source"].value_counts().to_dict())

    if len(fn) > 0:
        fn_tags = {c: int(fn[c].sum()) for c in FINE_COLS}
        print("Missed Hostile (FN) fine-grained tag counts:", fn_tags)

    # Check Latin-mix & length in errors
    has_latin = df[text_col].fillna("").str.contains(r"[A-Za-z]{3,}", regex=True).mean() * 100
    avg_words = df[text_col].fillna("").str.split().str.len().mean()
    print(f"Error slice profile: has_latin={has_latin:.1f}% | avg_words={avg_words:.1f}")

    print("\nTop 12 Highest-Confidence Errors:")
    for _, r in df.head(12).iterrows():
        err_type = "FP" if r["Hostile"] == 0 else "FN"
        tags = [c for c in FINE_COLS if r[c] == 1] or ["Non-Hostile"]
        snippet = str(r[text_col]).replace("\n", " ")[:130]
        print(
            f"  [{err_type} | p={r['pred_prob']:.3f} | {r['source']:<12} | {','.join(tags):<20}] "
            f"{snippet}"
        )


if __name__ == "__main__":
    summarize("text_benchmark", bench, "text_benchmark")
    summarize("text_production", prod, "text_production")

    b_ids, p_ids = set(bench["sample_id"]), set(prod["sample_id"])
    print(f"\n{'='*72}\nTRACK OVERLAP\n{'='*72}")
    print(f"Shared hard errors (both tracks missed): {len(b_ids & p_ids)}")
    print(f"Benchmark-only errors                  : {len(b_ids - p_ids)}")
    print(f"Production-only errors (URL-drop cost) : {len(p_ids - b_ids)}")