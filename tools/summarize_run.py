#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Summarize an ABSA run directory:
- Reads metrics_dev.json / metrics_test.json
- Builds Markdown + LaTeX result tables (summary.md / summary.tex)
- Parses predictions_dev.csv / predictions_test.csv for doc-level confusion & examples
- Prints a concise console summary and points to thesis-ready artifacts

Usage:
  python tools/summarize_run.py --run_dir runs\\rbase_full5final_span

Assumes the training script created:
  metrics_dev.json, metrics_test.json,
  predictions_dev.csv, predictions_test.csv,
  loss.png, grad_norm.png, learning_rate.png,
  cm_dev.png, cm_test.png, pr_curves.png, roc_curves.png
"""

import argparse, json, os, csv, sys
from collections import Counter

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def read_preds_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        # expected header: index,pred_label_id,pred_label,true_label,text
        for r in reader:
            if not r:
                continue
            try:
                idx = int(r[0])
                pred_id = int(r[1])
                pred_lab = r[2]
                true_lab = r[3]
                txt = r[4] if len(r) > 4 else ""
            except Exception:
                # fallback if quoting or commas inside text confused the parser
                idx = int(r[0]) if r[0].isdigit() else -1
                pred_id = int(r[1]) if r[1].isdigit() else -1
                pred_lab = r[2] if len(r) > 2 else ""
                true_lab = r[3] if len(r) > 3 else ""
                txt = " ".join(r[4:]) if len(r) > 4 else ""
            rows.append({"index": idx, "pred_id": pred_id, "pred": pred_lab, "true": true_lab, "text": txt})
    return rows

def confusion_and_report(rows):
    # Compute confusion at doc level based on label strings in CSV (pred vs true)
    labels = sorted({r["pred"] for r in rows} | {r["true"] for r in rows})
    lab2idx = {l:i for i,l in enumerate(labels)}
    cm = [[0 for _ in labels] for _ in labels]  # [true][pred]
    for r in rows:
        if r["true"] in lab2idx and r["pred"] in lab2idx:
            cm[lab2idx[r["true"]]][lab2idx[r["pred"]]] += 1

    # per-class precision/recall/F1
    per_class = []
    for i, lab in enumerate(labels):
        tp = cm[i][i]
        fn = sum(cm[i]) - tp
        fp = sum(row[i] for row in cm) - tp
        tn = sum(sum(row) for row in cm) - tp - fn - fp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = (2*prec*rec)/(prec+rec) if (prec+rec) > 0 else 0.0
        per_class.append({"label": lab, "precision": prec, "recall": rec, "f1": f1, "support": tp+fn})
    return labels, cm, per_class

def write_markdown(run_dir, dev_metrics, test_metrics, per_class_test, plots):
    md = []
    md.append(f"# Run summary: `{os.path.basename(run_dir)}`\n")
    md.append("## Overall results\n")
    md.append("| Dataset | Accuracy | Macro F1 | Weighted F1 | Span F1 |")
    md.append("|---------|----------|----------|-------------|---------|")
    md.append(f"| DEV  | {dev_metrics.get('doc_accuracy',0):.4f} | {dev_metrics.get('doc_f1_macro',0):.4f} | {dev_metrics.get('doc_f1_weighted',0):.4f} | {dev_metrics.get('span_f1',0):.4f} |")
    md.append(f"| TEST | {test_metrics.get('doc_accuracy',0):.4f} | {test_metrics.get('doc_f1_macro',0):.4f} | {test_metrics.get('doc_f1_weighted',0):.4f} | {test_metrics.get('span_f1',0):.4f} |")
    md.append("\n")

    if per_class_test:
        md.append("## Document-level per-class metrics (TEST)\n")
        md.append("| Class | Precision | Recall | F1 | Support |")
        md.append("|-------|-----------|--------|----|---------|")
        for row in per_class_test:
            md.append(f"| {row['label']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |")
        md.append("\n")

    md.append("## Plots (files in this folder)\n")
    for name in plots:
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            md.append(f"- {name}")
    md.append("")
    out_path = os.path.join(run_dir, "summary.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return out_path

def write_latex(run_dir, dev_metrics, test_metrics, per_class_test):
    # compact IEEE-style table
    tex = []
    tex.append(r"\begin{table}[t]")
    tex.append(r"\centering")
    tex.append(r"\caption{Overall performance (document- and span-level).}")
    tex.append(r"\label{tab:overall}")
    tex.append(r"\begin{tabular}{lcccc}")
    tex.append(r"\toprule")
    tex.append(r"Dataset & Acc. & Macro F1 & Weighted F1 & Span F1 \\")
    tex.append(r"\midrule")
    tex.append(f"DEV  & {dev_metrics.get('doc_accuracy',0):.4f} & {dev_metrics.get('doc_f1_macro',0):.4f} & {dev_metrics.get('doc_f1_weighted',0):.4f} & {dev_metrics.get('span_f1',0):.4f} \\\\")
    tex.append(f"TEST & {test_metrics.get('doc_accuracy',0):.4f} & {test_metrics.get('doc_f1_macro',0):.4f} & {test_metrics.get('doc_f1_weighted',0):.4f} & {test_metrics.get('span_f1',0):.4f} \\\\")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")
    tex.append("")

    if per_class_test:
        tex.append(r"\begin{table}[t]")
        tex.append(r"\centering")
        tex.append(r"\caption{Document-level per-class metrics on TEST.}")
        tex.append(r"\label{tab:doc_per_class}")
        tex.append(r"\begin{tabular}{lcccc}")
        tex.append(r"\toprule")
        tex.append(r"Class & Precision & Recall & F1 & Support \\")
        tex.append(r"\midrule")
        for row in per_class_test:
            tex.append(f"{row['label']} & {row['precision']:.4f} & {row['recall']:.4f} & {row['f1']:.4f} & {row['support']} \\\\")
        tex.append(r"\bottomrule")
        tex.append(r"\end{tabular}")
        tex.append(r"\end{table}")
        tex.append("")
    out_path = os.path.join(run_dir, "summary.tex")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex))
    return out_path

def write_examples(run_dir, preds_rows, outname, limit=50):
    # Save up to N false positives and N false negatives for qualitative analysis
    fp = [r for r in preds_rows if r["pred"] != r["true"] and r["pred"] == "1"]
    fn = [r for r in preds_rows if r["pred"] != r["true"] and r["true"] == "1"]
    # Try also matching when labels are strings like "ABUSIVE"/"NEUTRAL"
    if not fp and not fn:
        fp = [r for r in preds_rows if r["pred"] != r["true"] and r["pred"].lower() in ("abusive","1")]
        fn = [r for r in preds_rows if r["pred"] != r["true"] and r["true"].lower() in ("abusive","1")]

    path = os.path.join(run_dir, outname)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["type","index","true","pred","text"])
        for r in fp[:limit]:
            w.writerow(["FP", r["index"], r["true"], r["pred"], r["text"]])
        for r in fn[:limit]:
            w.writerow(["FN", r["index"], r["true"], r["pred"], r["text"]])
    return path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="Path to the run directory (e.g., runs\\rbase_full5final_span)")
    args = ap.parse_args()

    rd = args.run_dir
    if not os.path.isdir(rd):
        print(f"[ERR] run_dir not found: {rd}", file=sys.stderr); sys.exit(1)

    dev_path = os.path.join(rd, "metrics_dev.json")
    test_path = os.path.join(rd, "metrics_test.json")
    if not (os.path.exists(dev_path) and os.path.exists(test_path)):
        print("[ERR] metrics_dev.json or metrics_test.json missing.", file=sys.stderr); sys.exit(1)

    dev = load_json(dev_path)
    test = load_json(test_path)

    # Predictions (optional but used for per-class doc metrics & examples)
    pdev_csv = os.path.join(rd, "predictions_dev.csv")
    ptest_csv = os.path.join(rd, "predictions_test.csv")
    preds_dev = read_preds_csv(pdev_csv) if os.path.exists(pdev_csv) else []
    preds_test = read_preds_csv(ptest_csv) if os.path.exists(ptest_csv) else []

    per_class_test = []
    if preds_test:
        labels, cm, per_class_test = confusion_and_report(preds_test)

    plots = [
        "loss.png", "grad_norm.png", "learning_rate.png",
        "cm_dev.png", "cm_test.png", "pr_curves.png", "roc_curves.png"
    ]

    md_path = write_markdown(rd, dev, test, per_class_test, plots)
    tex_path = write_latex(rd, dev, test, per_class_test)

    ex_test_path = ""
    if preds_test:
        ex_test_path = write_examples(rd, preds_test, "doc_misclass_examples_test.tsv", limit=50)

    # Console summary
    print("=== SUMMARY ===")
    print(f"Run dir: {rd}")
    print(f"DEV  -> Acc: {dev.get('doc_accuracy',0):.4f} | MacroF1: {dev.get('doc_f1_macro',0):.4f} | W-F1: {dev.get('doc_f1_weighted',0):.4f} | SpanF1: {dev.get('span_f1',0):.4f}")
    print(f"TEST -> Acc: {test.get('doc_accuracy',0):.4f} | MacroF1: {test.get('doc_f1_macro',0):.4f} | W-F1: {test.get('doc_f1_weighted',0):.4f} | SpanF1: {test.get('span_f1',0):.4f}")
    if per_class_test:
        print(f"Per-class doc metrics written into LaTeX/Markdown tables.")
    print(f"Wrote: {md_path}")
    print(f"Wrote: {tex_path}")
    if ex_test_path:
        print(f"Wrote: {ex_test_path}")
    print("Plots present (embed in thesis):")
    for p in plots:
        if os.path.exists(os.path.join(rd, p)):
            print(f" - {p}")

if __name__ == "__main__":
    main()
