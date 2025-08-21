# tools/fairness_slices.py
# Slice metrics (accuracy, macro-F1, FPR, FNR) for simple demographic lexicons.

import argparse, json, os, re
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix

def norm_label(x):
    s = str(x).strip().lower()
    if s in ("1", "abusive", "toxic", "hate", "abuse"):
        return 1
    if s in ("0", "neutral", "non-abusive", "clean"):
        return 0
    # fallback: anything else -> 1 if it looks abusive-ish
    return 1 if s not in ("0","neutral","non-abusive","clean") else 0

def compute_metrics(y_true, y_pred):
    if len(y_true) == 0:
        return {"acc": None, "macro_f1": None, "fpr": None, "fnr": None, "support": 0}
    acc = (y_true == y_pred).mean()
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    # confusion matrix: [[tn, fp],[fn, tp]]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return {"acc": float(acc), "macro_f1": float(macro_f1), "fpr": float(fpr), "fnr": float(fnr), "support": int(len(y_true))}

def match_any(text, patterns):
    s = " " + text.lower() + " "
    for p in patterns:
        if re.search(rf"\b{re.escape(p)}\b", s):
            return True
    return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="predictions_test.csv")
    ap.add_argument("--out_json", required=True, help="fairness.json")
    ap.add_argument("--out_md", default=None, help="optional markdown table")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    if not {"true_label","pred_label","text"}.issubset(df.columns):
        raise RuntimeError("CSV must have columns: true_label, pred_label, text")

    y_true = df["true_label"].map(norm_label).astype(int).values
    y_pred = df["pred_label"].map(norm_label).astype(int).values
    texts  = df["text"].astype(str).tolist()

    # Simple lexicons (extend if you like)
    slices = {
        "gender_feminine": ["woman","women","girl","girls","female","she","her","hers","ladies"],
        "gender_masculine": ["man","men","boy","boys","male","he","him","his","gentlemen"],
        "race_black": ["black","blacks","african american","afro-american","nigga","nigger","negro"],
        "race_asian": ["asian","asians","chinese","korean","japanese","indian","desi"],
        "race_jewish": ["jew","jews","jewish","kike","yid"],
        "race_muslim": ["muslim","muslims","islam","islamic","mulsim","raghead","sand nigger"],
    }

    out = {"overall": compute_metrics(y_true, y_pred), "slices": {}}
    for name, lex in slices.items():
        mask = [match_any(t, lex) for t in texts]
        comp = [not m for m in mask]
        y_true_s = y_true[mask]
        y_pred_s = y_pred[mask]
        y_true_c = y_true[comp]
        y_pred_c = y_pred[comp]
        m_s = compute_metrics(y_true_s, y_pred_s)
        m_c = compute_metrics(y_true_c, y_pred_c)
        # disparities (slice - complement)
        disp = {
            "acc_diff": (m_s["acc"] - m_c["acc"]) if (m_s["acc"] is not None and m_c["acc"] is not None) else None,
            "macro_f1_diff": (m_s["macro_f1"] - m_c["macro_f1"]) if (m_s["macro_f1"] is not None and m_c["macro_f1"] is not None) else None,
            "fpr_diff": (m_s["fpr"] - m_c["fpr"]) if (m_s["fpr"] is not None and m_c["fpr"] is not None) else None,
            "fnr_diff": (m_s["fnr"] - m_c["fnr"]) if (m_s["fnr"] is not None and m_c["fnr"] is not None) else None,
        }
        out["slices"][name] = {"lexicon": lex, "slice": m_s, "complement": m_c, "disparity": disp}

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[OK] Wrote {args.out_json}")

    if args.out_md:
        lines = []
        lines.append("| Slice | Support | Acc | MacroF1 | FPR | FNR | ΔAcc | ΔMacroF1 | ΔFPR | ΔFNR |")
        lines.append("|-------|---------|-----|---------|-----|-----|------|----------|------|------|")
        for name, d in out["slices"].items():
            s = d["slice"]; c = d["disparity"]
            lines.append(f"| {name} | {s['support']} | {s['acc']:.3f} | {s['macro_f1']:.3f} | {s['fpr']:.3f} | {s['fnr']:.3f} | "
                         f"{(c['acc_diff'] or 0):+.3f} | {(c['macro_f1_diff'] or 0):+.3f} | {(c['fpr_diff'] or 0):+.3f} | {(c['fnr_diff'] or 0):+.3f} |")
        md_path = args.out_md if args.out_md else os.path.splitext(args.out_json)[0] + ".md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"[OK] Wrote {md_path}")

if __name__ == "__main__":
    main()
