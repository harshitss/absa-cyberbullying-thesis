

import argparse, json, sys, os, csv
from collections import Counter, defaultdict

CANDIDATE_LABEL_FIELDS = ["label", "doc_label", "label_id", "y", "category", "abusive", "is_abusive"]

def read_jsonl(path):
    rows = []
    bad = 0
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except Exception as e:
                bad += 1
                if bad <= 5:
                    print(f"[WARN] {path}:{i} bad JSON: {e}", file=sys.stderr)
    if bad:
        print(f"[WARN] {path}: {bad} malformed JSON lines skipped.", file=sys.stderr)
    return rows

def derive_binary_from_spans(bio_tags):
    if not isinstance(bio_tags, list) or len(bio_tags) == 0:
        return "NEUTRAL"
    for t in bio_tags:
        if isinstance(t, str) and t != "O":
            return "ABUSIVE"
    return "NEUTRAL"

def word_count(text):
    if not isinstance(text, str):
        return 0
    # crude word heuristic (good enough for spotting big mismatches)
    return len([w for w in text.strip().split() if w])

def count_bio(bio_tags):
    c = Counter()
    if isinstance(bio_tags, list):
        for t in bio_tags:
            c[str(t)] += 1
    return c

def audit_split(name, path, dump_samples=0, sample_csv_dir=None):
    print(f"\n==== [{name.upper()}] {path} ====")
    rows = read_jsonl(path)
    print(f"rows: {len(rows)}")

    # Collect stats
    label_field_counts = {f: Counter() for f in CANDIDATE_LABEL_FIELDS}
    present_fields = Counter()
    missing_label_rows = 0
    examples_missing = []
    bio_counter = Counter()
    bio_row_has_nonO = 0
    total_with_bio = 0
    derived_counter = Counter()
    lengths = Counter()
    mismatch_examples = []
    text_none = 0

    for idx, r in enumerate(rows):
        # text stats
        txt = r.get("text", None)
        if txt is None:
            text_none += 1
        wc = word_count(txt)
        bc = len(r.get("bio_tags", [])) if isinstance(r.get("bio_tags"), list) else 0
        # Rough check: huge mismatch in word vs tag count
        if bc and wc and abs(bc - wc) > max(5, int(0.5 * wc)):
            if len(mismatch_examples) < 5:
                mismatch_examples.append({"index": idx, "word_count": wc, "bio_len": bc, "text_sample": (txt[:120] if isinstance(txt,str) else None)})
        lengths["wc_total"] += wc
        lengths["bc_total"] += bc
        lengths["rows_with_bio"] += 1 if bc > 0 else 0

        # label fields
        has_any_label = False
        for f in CANDIDATE_LABEL_FIELDS:
            if f in r and r[f] is not None:
                present_fields[f] += 1
                label_field_counts[f][str(r[f])] += 1
                has_any_label = True

        if not has_any_label:
            missing_label_rows += 1
            if len(examples_missing) < 10:
                examples_missing.append({"index": idx, "text_sample": (txt[:120] if isinstance(txt,str) else None)})

        # BIO stats
        if isinstance(r.get("bio_tags"), list):
            total_with_bio += 1
            bio_counter.update(count_bio(r["bio_tags"]))
            if any((isinstance(t, str) and t != "O") for t in r["bio_tags"]):
                bio_row_has_nonO += 1

        # derived document label
        derived = derive_binary_from_spans(r.get("bio_tags"))
        derived_counter[derived] += 1

    # Report: label fields
    print("\n-- Candidate document label fields present (count of rows that have the field) --")
    for f in CANDIDATE_LABEL_FIELDS:
        if present_fields[f]:
            print(f"  {f}: {present_fields[f]} rows")
    if not any(present_fields.values()):
        print("  (none found) -> you can derive a binary label from spans or specify a field in script flags")

    # Show top values per candidate field
    for f in CANDIDATE_LABEL_FIELDS:
        cnt = label_field_counts[f]
        if not cnt:
            continue
        print(f"\n  Field `{f}` unique values (top 20):")
        for val, n in cnt.most_common(20):
            print(f"    {repr(val)}: {n}")
        print(f"  Total unique in `{f}`: {len(cnt)}")

    # Missing label rows
    print(f"\n-- Rows with NO explicit doc label in any known field: {missing_label_rows} / {len(rows)}")
    if examples_missing:
        print("  examples (index, text sample):")
        for ex in examples_missing:
            print(f"    {ex['index']}: {repr(ex['text_sample'])}")

    # Derived binary label distribution
    print("\n-- Derived document label from BIO spans (NEUTRAL vs ABUSIVE) --")
    for k, v in derived_counter.items():
        print(f"  {k}: {v}")

    # BIO tag distribution
    uniq_bio = sorted(bio_counter.keys())
    print(f"\n-- BIO tag stats --")
    print(f"  rows with bio_tags: {total_with_bio}")
    print(f"  rows with any non-'O' tag: {bio_row_has_nonO}")
    print(f"  unique tags ({len(uniq_bio)}): {uniq_bio[:30]}{' ...' if len(uniq_bio) > 30 else ''}")
    if bio_counter:
        print("  top tag counts:")
        for t, n in bio_counter.most_common(15):
            print(f"    {t}: {n}")

    # Length sanity
    print("\n-- Length sanity (rough) --")
    print(f"  sum(word_count): {lengths['wc_total']}")
    print(f"  sum(bio_len):    {lengths['bc_total']}")
    print(f"  rows_with_bio:   {lengths['rows_with_bio']}")
    if mismatch_examples:
        print("  examples of big word/bio length mismatch:")
        for ex in mismatch_examples:
            print(f"    idx={ex['index']} words={ex['word_count']} bio_len={ex['bio_len']} text_sample={repr(ex['text_sample'])}")

    if text_none:
        print(f"\n[WARN] rows with missing `text`: {text_none}")

    # Optional CSV dump of a small sample for eyeballing
    if dump_samples and sample_csv_dir:
        os.makedirs(sample_csv_dir, exist_ok=True)
        out_csv = os.path.join(sample_csv_dir, f"{name}_sample.csv")
        k = min(dump_samples, len(rows))
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["index", "label", "doc_label", "derived_label", "bio_len", "unique_nonO", "text"])
            for i in range(k):
                r = rows[i]
                lbl = r.get("label")
                dl  = r.get("doc_label")
                der = derive_binary_from_spans(r.get("bio_tags"))
                arr = r.get("bio_tags", [])
                nonO = sorted(set(t for t in arr if isinstance(t,str) and t!="O"))
                txt = r.get("text","")
                w.writerow([i, lbl, dl, der, len(arr) if isinstance(arr,list) else 0, "|".join(nonO), txt.replace("\n"," ").replace("\t"," ")] )
        print(f"\n[sample saved] {out_csv}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="path to train jsonl")
    ap.add_argument("--dev",   required=True, help="path to dev jsonl")
    ap.add_argument("--test",  required=True, help="path to test jsonl")
    ap.add_argument("--dump_samples", type=int, default=10, help="write N-row CSV sample per split")
    ap.add_argument("--sample_dir", type=str, default="audit_samples", help="output dir for CSV samples")
    args = ap.parse_args()

    audit_split("train", args.train, args.dump_samples, args.sample_dir)
    audit_split("dev",   args.dev,   args.dump_samples, args.sample_dir)
    audit_split("test",  args.test,  args.dump_samples, args.sample_dir)

if __name__ == "__main__":
    main()
