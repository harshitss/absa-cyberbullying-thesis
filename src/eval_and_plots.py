import os, json, csv, argparse, numpy as np
import torch, matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, accuracy_score, roc_curve, auc,
                             precision_recall_curve, average_precision_score,
                             brier_score_loss)
from datasets import Dataset
from transformers import AutoTokenizer
from train_absa_full_hybrid import Model, Collator, build_hf_dataset, bio_to_spans, strict_span_f1

def load_model(output_dir:str, base_model_name:str, use_gc:bool):
    model = Model(base_model_name,
                  num_tags=len(["O"]+[f"{p}-{t}" for t in ["TGT","INS","THR","SLR"] for p in ["B","I"]]),
                  gc=use_gc)
    state_path = os.path.join(output_dir, "pytorch_model.bin")
    sd = torch.load(state_path, map_location="cpu")
    model.load_state_dict(sd, strict=False)
    return model

def eval_and_dump(model, tokenizer, test_path:str, out_dir:str, device="cuda"):
    os.makedirs(out_dir, exist_ok=True)
    ds = build_hf_dataset(tokenizer, test_path, max_length=256)
    coll = Collator(tokenizer)
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, collate_fn=coll)

    model.to(device); model.eval()
    y_true_doc, y_prob_doc, y_pred_doc = [], [], []
    span_f1_sum=span_p_sum=span_r_sum=0.0; N=0
    preds_rows=[]

    with torch.no_grad():
        for batch in loader:
            ids=batch["input_ids"].to(device); attn=batch["attention_mask"].to(device)
            labs=batch["labels"].to(device); dlab=batch["doc_labels"].to(device)
            loss, out = model(ids, attn, labels=labs, doc_labels=dlab, span_attrs=batch["span_attrs"])
            paths = model.crf.decode(out["emissions"], mask=attn.bool())

            for i in range(len(paths)):
                mask = attn[i].bool().tolist()
                gold_sp = bio_to_spans(labs[i].tolist(), mask)
                pred_sp = bio_to_spans(paths[i], mask)
                p,r,f = strict_span_f1(pred_sp, gold_sp)
                span_p_sum+=p; span_r_sum+=r; span_f1_sum+=f; N+=1

                if dlab[i].item() != -100:
                    logit = out["doc_logits"][i].item()
                    prob = 1/(1+np.exp(-logit))
                    pred = int(prob>=0.5); true = int(dlab[i].item())
                    y_true_doc.append(true); y_prob_doc.append(prob); y_pred_doc.append(pred)

                preds_rows.append({
                    "doc_true": int(dlab[i].item()) if dlab[i].item()!=-100 else "",
                    "doc_prob": float(prob) if dlab[i].item()!=-100 else "",
                    "doc_pred": int(pred) if dlab[i].item()!=-100 else "",
                    "pred_spans": json.dumps(pred_sp)  # token-index spans
                })

    # span metrics
    span_p = span_p_sum/max(1,N); span_r=span_r_sum/max(1,N); span_f1=span_f1_sum/max(1,N)
    metrics = {"span_precision": span_p, "span_recall": span_r, "span_f1": span_f1}

    # doc-level metrics + plots
    if y_true_doc:
        y_true = np.array(y_true_doc); y_prob = np.array(y_prob_doc)
        y_pred = (y_prob>=0.5).astype(int)
        acc = accuracy_score(y_true, y_pred)
        f1m = f1_score(y_true, y_pred, average="macro")
        f1w = f1_score(y_true, y_pred, average="weighted")

        # ROC
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)

        # PR
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        auprc = average_precision_score(y_true, y_prob)

        # Confusion matrix at 0.5
        cm = confusion_matrix(y_true, y_pred, labels=[0,1])

        # Calibration (reliability)
        bins = np.linspace(0,1,11)
        digitized = np.digitize(y_prob, bins)-1
        bin_acc=[]; bin_conf=[]; bin_count=[]
        for b in range(10):
            m = digitized==b
            if m.sum()>0:
                bin_conf.append(y_prob[m].mean())
                bin_acc.append(y_true[m].mean())
                bin_count.append(int(m.sum()))
            else:
                bin_conf.append((bins[b]+bins[b+1])/2.0)
                bin_acc.append(np.nan); bin_count.append(0)
        ece = np.nansum([abs(a-c)*n for a,c,n in zip(bin_acc, bin_conf, bin_count)]) / max(1,sum(bin_count))
        brier = brier_score_loss(y_true, y_prob)

        # Threshold sweep (for best F1)
        ths = np.linspace(0.0,1.0,201)
        rows=[]
        best = {"f1_macro": -1, "threshold": 0.5}
        for t in ths:
            yp = (y_prob>=t).astype(int)
            f1_macro = f1_score(y_true, yp, average="macro", zero_division=0)
            f1_weighted = f1_score(y_true, yp, average="weighted", zero_division=0)
            acc_t = accuracy_score(y_true, yp)
            rows.append({"threshold": round(float(t),4),
                         "f1_macro": float(f1_macro),
                         "f1_weighted": float(f1_weighted),
                         "accuracy": float(acc_t)})
            if f1_macro > best["f1_macro"]:
                best = {"f1_macro": float(f1_macro), "threshold": float(t)}
        metrics.update({
            "doc_accuracy": acc, "doc_f1_macro": f1m, "doc_f1_weighted": f1w,
            "roc_auc": roc_auc, "auprc": auprc, "ece": float(ece), "brier": float(brier),
            "best_f1_macro": best["f1_macro"], "best_threshold": best["threshold"]
        })

        # Save tables
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "threshold_metrics.csv"), "w", newline="", encoding="utf-8") as f:
            import csv; w=csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

        # Save confusion matrix (counts + normalized)
        for norm, name in [(False,"confusion_matrix_doc.png"), (True,"confusion_matrix_doc_norm.png")]:
            mat = cm.astype(float)
            if norm:
                mat = (mat.T / mat.sum(axis=1)).T
            fig = plt.figure()
            plt.imshow(mat, interpolation="nearest"); plt.title("Confusion Matrix (Doc)")
            plt.xlabel("Predicted"); plt.ylabel("True")
            for (i,j), val in np.ndenumerate(mat):
                plt.text(j, i, f"{val:.2f}" if norm else str(int(val)), ha='center', va='center')
            plt.xticks([0,1],[0,1]); plt.yticks([0,1],[0,1]); plt.tight_layout()
            fig.savefig(os.path.join(out_dir, name), dpi=160); plt.close(fig)

        # ROC curve
        fig = plt.figure()
        plt.plot(fpr, tpr); plt.plot([0,1],[0,1],'--')
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        plt.title(f"ROC (AUC={roc_auc:.3f})"); plt.tight_layout()
        fig.savefig(os.path.join(out_dir, "roc_curve.png"), dpi=160); plt.close(fig)

        # PR curve
        fig = plt.figure()
        plt.plot(rec, prec)
        plt.xlabel("Recall"); plt.ylabel("Precision")
        plt.title(f"Precision–Recall (AP={auprc:.3f})"); plt.tight_layout()
        fig.savefig(os.path.join(out_dir, "pr_curve.png"), dpi=160); plt.close(fig)

        # Calibration curve
        fig = plt.figure()
        plt.plot(bin_conf, bin_acc, marker="o"); plt.plot([0,1],[0,1],'--')
        plt.xlabel("Predicted probability"); plt.ylabel("Empirical accuracy")
        plt.title(f"Reliability (ECE={ece:.3f}, Brier={brier:.3f})"); plt.tight_layout()
        fig.savefig(os.path.join(out_dir, "calibration_reliability.png"), dpi=160); plt.close(fig)

        # Classification report text
        clf = classification_report(y_true, y_pred, digits=4)
        with open(os.path.join(out_dir, "classification_report_doc.txt"), "w", encoding="utf-8") as f:
            f.write(clf)

    # Save metrics JSON
    with open(os.path.join(out_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save predictions CSV
    if preds_rows:
        with open(os.path.join(out_dir, "test_predictions.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(preds_rows[0].keys())); w.writeheader(); w.writerows(preds_rows)

    print("[OK] Saved to:", out_dir)
    for fn in ["test_metrics.json","test_predictions.csv","threshold_metrics.csv",
               "confusion_matrix_doc.png","confusion_matrix_doc_norm.png",
               "roc_curve.png","pr_curve.png","calibration_reliability.png",
               "classification_report_doc.txt"]:
        p = os.path.join(out_dir, fn)
        if os.path.exists(p): print(" -", p)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="runs/absa_deberta_v3_crf")
    ap.add_argument("--base_model_name", default="microsoft/deberta-v3-base")
    ap.add_argument("--test_jsonl", default="data/test.jsonl")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--use_gc", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        torch.set_float32_matmul_precision("high")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name, use_fast=True)
    model = load_model(args.model_dir, args.base_model_name, use_gc=args.use_gc)
    eval_and_dump(model, tokenizer, args.test_jsonl, args.out_dir, device=device)

if __name__ == "__main__":
    main()
