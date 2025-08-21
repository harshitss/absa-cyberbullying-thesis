import pandas as pd
import argparse
import json
import re
from ast import literal_eval


HATE_KEYWORDS = [
    "nigger", "chink", "paki", "spic", "faggot", "kike", "coon", "raghead",
    "sandnigger", "wetback", "beaner", "tranny", "retard", "gook", "jungle bunny",
    "terrorist", "islamist", "jihadi", "muslim", "islam", "jew", "zionist"
]

def detect_label(text, toxicity_score, threshold):
    text_lower = text.lower()
    if toxicity_score < threshold:
        return "normal"
    for kw in HATE_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", text_lower):
            return "hate"
    return "offensive"

def create_spans_json(text, label):
    """Make ABSA-style span annotations for hate/offensive words."""
    tokens = text.split()
    spans = []
    if label in ["hate", "offensive"]:
        for i, tok in enumerate(tokens):
            tok_lower = tok.lower()
            if any(re.fullmatch(rf"{re.escape(kw)}", tok_lower) for kw in HATE_KEYWORDS):
                spans.append({"start": i, "end": i + 1, "label": label})
    return json.dumps(spans, ensure_ascii=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wiki_path", required=True, help="Path to raw wiki.csv")
    parser.add_argument("--out", required=True, help="Output processed CSV path")
    parser.add_argument("--th", type=float, default=0.8, help="Toxicity threshold for offensive/hate")
    args = parser.parse_args()

    df = pd.read_csv(args.wiki_path)

    # Ensure text column exists
    if "comment" in df.columns:
        df["text"] = df["comment"].astype(str)
    elif "comment_text" in df.columns:
        df["text"] = df["comment_text"].astype(str)
    else:
        raise ValueError("No comment column found in Wikipedia dataset.")

    # Detect labels
    df["label_str"] = df.apply(lambda r: detect_label(r["text"], r["toxicity_mean"], args.th), axis=1)

    # Create spans_json column
    df["spans_json"] = df.apply(lambda r: create_spans_json(r["text"], r["label_str"]), axis=1)

    # Keep only required columns for ABSA format
    df_out = df[["text", "label_str", "spans_json"]].rename(columns={"label_str": "label"})

    df_out.to_csv(args.out, index=False)
    print(f"[OK] Wrote {len(df_out)} rows → {args.out} (spans_json present? {df_out['spans_json'].notna().any()})")
    print(df_out["label"].value_counts())

if __name__ == "__main__":
    main()
