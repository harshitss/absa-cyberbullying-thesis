import argparse, json, pandas as pd
from pathlib import Path
from preprocess_utils import ensure_dir, standardize_cols

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_path", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.in_path.endswith(".csv"):
        df = pd.read_csv(args.in_path)
    elif args.in_path.endswith(".jsonl"):
        df = pd.read_json(args.in_path, lines=True)
    else:
        df = pd.read_json(args.in_path)

    if "text" not in df.columns:
        raise ValueError("Expected 'text' in HateXplain input.")
    label_col = "label" if "label" in df.columns else None
    if not label_col:
        raise ValueError("Expected 'label' in HateXplain input.")

    out = df[["text", label_col]].rename(columns={label_col:"label_str"}).copy()
    lut = {"hate":"hate","hatespeech":"hate","offensive":"offensive","normal":"normal"}
    out["label_str"] = out["label_str"].astype(str).str.lower().map(lambda v: lut.get(v, v))
    out["abusive"] = out["label_str"].isin(["hate","offensive"]).astype(int)
    std = standardize_cols(out, source="hatexplain")

    if "spans_json" in df.columns:
        std["spans_json"] = df["spans_json"]

    ensure_dir(Path(args.out).parent)
    std.to_csv(args.out, index=False)
    print(f"[OK] Wrote {len(std)} rows → {args.out} (spans_json present? {'spans_json' in std.columns})")

if __name__ == "__main__":
    main()
