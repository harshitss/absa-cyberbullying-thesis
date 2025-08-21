
import argparse
import json
import re
from pathlib import Path

import pandas as pd

# ========= Heuristic hate lexicon (extend as you like) =========
HATE_KEYWORDS = [
    "nigger","chink","paki","spic","faggot","kike","coon","raghead","sandnigger",
    "wetback","beaner","tranny","retard","gook","subhuman","vermin","parasite",
    "cockroach","gas the","kill all","kys","jungle bunny","monkey",
    # group-targeting (can be noisy; keep if you want broader coverage)
    "terrorist","jihadi","islamist"
]
PATTERNS = [re.compile(rf"(?<!\w){re.escape(k)}(?!\w)", re.IGNORECASE) for k in HATE_KEYWORDS]

CANDIDATES = [
    "olid-training-v1.0.tsv",
    "olid-training-v1.tsv",
    "olid-training-v1.0/olid-training-v1.0.tsv",
    "olid-training-v1/olid-training-v1.tsv"
]

def find_olid_tsv(olid_dir: Path) -> Path:
    for rel in CANDIDATES:
        p = olid_dir / rel
        if p.exists():
            return p
    # fallback: any .tsv in the folder
    tsvs = list(olid_dir.rglob("*.tsv"))
    if not tsvs:
        raise FileNotFoundError("No OLID TSV found under --olid_dir. Put the training .tsv there.")
    return tsvs[0]

def merge_spans(spans):
    if not spans:
        return []
    spans = sorted(spans, key=lambda s: (s["start"], s["end"]))
    merged = [spans[0]]
    for s in spans[1:]:
        last = merged[-1]
        if s["start"] <= last["end"]:  # overlap/adjacent
            last["end"] = max(last["end"], s["end"])
        else:
            merged.append(s)
    return merged

def hate_char_spans(text: str):
    out = []
    for pat in PATTERNS:
        for m in pat.finditer(text):
            out.append({"start": int(m.start()), "end": int(m.end()), "label": "hate"})
    return merge_spans(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--olid_dir", required=True, help="Folder containing OLID TSV")
    ap.add_argument("--out", required=True, help="Output CSV path")
    args = ap.parse_args()

    tsv_path = find_olid_tsv(Path(args.olid_dir))
    df = pd.read_csv(tsv_path, sep="\t", encoding="utf-8")

    # Column detection
    text_col = "tweet" if "tweet" in df.columns else ("text" if "text" in df.columns else None)
    lab_col  = "subtask_a" if "subtask_a" in df.columns else ("a" if "a" in df.columns else None)
    if not text_col or not lab_col:
        raise ValueError("Expected OLID columns 'tweet'/'text' and 'subtask_a'/'a'.")

    out = pd.DataFrame()
    out["text"] = df[text_col].astype(str)

    # Base label mapping
    base = df[lab_col].astype(str).str.upper().map({"OFF": "offensive", "NOT": "normal"})
    # Heuristic upgrade to 'hate' if hate spans present
    labels = []
    spans_json = []
    for txt, lab in zip(out["text"], base):
        spans = hate_char_spans(txt)
        if lab == "offensive" and spans:
            labels.append("hate")
        else:
            labels.append(lab)
        spans_json.append(json.dumps(spans, ensure_ascii=False) if spans else "[]")

    out["label_str"] = labels
    out["abusive"] = out["label_str"].isin(["offensive", "hate"]).astype(int)
    out["source"] = "olid"
    out["spans_json"] = spans_json

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"[OK] Wrote {len(out)} rows → {args.out}")
    print(out["label_str"].value_counts())
    print("Columns:", list(out.columns))

if __name__ == "__main__":
    main()
