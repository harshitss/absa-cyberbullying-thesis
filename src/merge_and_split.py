
import argparse, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit
from preprocess_utils import clean_text, ensure_dir

def stratified_splits(df, test_size, dev_size, seed):
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    idx = df.index.values
    y = df["abusive"].values
    tr_idx, te_idx = next(sss1.split(idx, y))
    df_tr, df_te = df.loc[tr_idx], df.loc[te_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=dev_size/(1.0 - test_size), random_state=seed)
    tr2_idx, dv_idx = next(sss2.split(df_tr.index.values, df_tr["abusive"].values))
    return df_tr.iloc[tr2_idx].copy(), df_tr.iloc[dv_idx].copy(), df_te.copy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hatexplain", required=True)
    ap.add_argument("--olid", required=True)
    ap.add_argument("--wiki", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--dev_size", type=float, default=0.1)
    ap.add_argument("--test_size", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    hex_df  = pd.read_csv(args.hatexplain)
    olid_df = pd.read_csv(args.olid)
    wiki_df = pd.read_csv(args.wiki)

    # Ensure required cols exist
    for name, df in [("hatexplain", hex_df), ("olid", olid_df), ("wiki", wiki_df)]:
        for col in ["text", "label_str"]:
            if col not in df.columns:
                raise ValueError(f"{name} is missing required column: {col}")
        if "abusive" not in df.columns:
            df["abusive"] = df["label_str"].isin(["offensive","hate"]).astype(int)
        df["source"] = name if "source" not in df.columns else df["source"]

    # Harmonize optional spans_json
    for df in (hex_df, olid_df, wiki_df):
        if "spans_json" not in df.columns:
            df["spans_json"] = ""

    # Concatenate
    df = pd.concat([hex_df, olid_df, wiki_df], ignore_index=True)

    # Clean + dedupe
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset=["text","source"]).reset_index(drop=True)

    # Save per-source label counts for the thesis appendix
    ensure_dir(args.out_dir)
    by_src_lbl = df.groupby(["source","label_str"]).size().unstack(fill_value=0)
    by_src_lbl.to_csv(Path(args.out_dir)/"counts_by_source_label.csv")

    # Split (stratify by abusive)
    train_df, dev_df, test_df = stratified_splits(df, args.test_size, args.dev_size, args.seed)

    # Columns to keep (include spans_json if any non-empty present)
    keep_cols = ["text","label_str","abusive","source"]
    if (df["spans_json"].astype(str).str.len() > 2).any():
        keep_cols.append("spans_json")

    train_df[keep_cols].to_csv(Path(args.out_dir)/"train.csv", index=False)
    dev_df[keep_cols].to_csv(Path(args.out_dir)/"dev.csv", index=False)
    test_df[keep_cols].to_csv(Path(args.out_dir)/"test.csv", index=False)
    df[keep_cols].to_csv(Path(args.out_dir)/"all.csv", index=False)

    print("[DONE]")
    print(f"All: {len(df)} | Train: {len(train_df)} | Dev: {len(dev_df)} | Test: {len(test_df)}")
    print(f"Saved: {args.out_dir}")
    print("Per-source label counts saved to counts_by_source_label.csv")

if __name__ == "__main__":
    main()
