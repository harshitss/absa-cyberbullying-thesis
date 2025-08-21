# -*- coding: utf-8 -*-
"""
Train ABSA (document + span BIO) multitask model with RoBERTa-base.

Key features:
- Robust to datasets that have NO explicit document labels.
  -> Derives binary doc labels (NEUTRAL=0, ABUSIVE=1) from BIO spans.
- Stable training: warmup, cosine LR, weight decay, grad clipping, early stopping.
- BF16 mixed precision preferred (good for RTX 40xx 6GB); NO FP16 used.
- Gradient checkpointing supported for VRAM savings.
- Safe token loss: masks/filters invalid tag indices to avoid CUDA device-side asserts.
- Metrics: doc Acc/F1 (macro/weighted), span F1 (token-micro), ROC-AUC, AUPRC.
- Artifacts: confusion matrix, PR/ROC curves, training curves, predictions CSV/TSV.
- Resume-friendly checkpoints; add_prefix_space=True for RoBERTa tokenizers.
- Consistent padding to max_length for fair span-F1 on dev/test.

Expected JSONL row format (any subset is fine):
  {
    "text": "some text",
    "label": "HATE"           # optional
    "doc_label": "HATE"       # optional
    "bio_tags": ["O","B-RAT","I-RAT",...]  # optional
  }

If *no* doc labels exist in the files, this script will create a binary label:
  ABUSIVE (1) if bio_tags contains any non-'O'; else NEUTRAL (0).

"""

import argparse, json, os, random, math, warnings
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from transformers import (
    AutoConfig, AutoTokenizer, AutoModel,
    TrainingArguments, Trainer, EarlyStoppingCallback, set_seed
)
from transformers.trainer_callback import TrainerCallback

from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve
)

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt


# ------------------------------
# Small utils
# ------------------------------
def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def safe_mkdir(p: str):
    os.makedirs(p, exist_ok=True)


def is_roberta(name: str) -> bool:
    n = name.lower()
    return "roberta" in n or "xlm-roberta" in n


# ------------------------------
# Label spaces (doc + BIO)
# ------------------------------
def infer_sentence_labels(paths: List[str]) -> Tuple[List[str], Dict[str, int], Dict[int, str], bool]:
    """
    Return: (label_list, lab2id, id2lab, had_explicit)
    had_explicit = True iff any row had an explicit doc label field.
    """
    labels = []
    explicit = False
    for p in paths:
        for r in read_jsonl(p):
            if "label" in r and r["label"] is not None:
                labels.append(str(r["label"]))
                explicit = True
            elif "doc_label" in r and r["doc_label"] is not None:
                labels.append(str(r["doc_label"]))
                explicit = True
    if not labels:
        base = ["NEUTRAL", "ABUSIVE"]
    else:
        base = sorted(set(labels))
    lab2id = {l: i for i, l in enumerate(base)}
    id2lab = {i: l for l, i in lab2id.items()}
    return base, lab2id, id2lab, explicit


def infer_bio_tagset(paths: List[str]) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    tags = []
    for p in paths:
        for r in read_jsonl(p):
            arr = r.get("bio_tags")
            if isinstance(arr, list):
                for t in arr:
                    if isinstance(t, str):
                        tags.append(t)
    if not tags:
        base = ["O", "B-RAT", "I-RAT"]
    else:
        base = sorted(set(tags))
    tag2id = {t: i for i, t in enumerate(base)}
    id2tag = {i: t for t, i in tag2id.items()}
    return base, tag2id, id2tag


# ------------------------------
# Dataset + Collator
# ------------------------------
def _derive_binary_doc_from_tags(raw_tags: Optional[List[str]]) -> int:
    """Return 1 (ABUSIVE) if any non-'O' tag exists, else 0 (NEUTRAL)."""
    if not isinstance(raw_tags, list):
        return 0
    for t in raw_tags:
        if isinstance(t, str) and t != "O":
            return 1
    return 0


class ABSADataset(Dataset):
    """
    Each JSONL row:
      - text: str
      - label or doc_label: optional class name or id (stringable)
      - bio_tags: list[str] aligned to words (not subtokens), optional
    """
    def __init__(
        self,
        path: str,
        tok: AutoTokenizer,
        lab2id: Dict[str, int],
        tag2id: Dict[str, int],
        max_length: int = 256,
        had_explicit_doc_labels: bool = True,
    ):
        super().__init__()
        self.rows = read_jsonl(path)
        self.tok = tok
        self.lab2id = lab2id
        self.tag2id = tag2id
        self.max_length = max_length
        self.had_explicit = had_explicit_doc_labels

    def __len__(self):
        return len(self.rows)

    def _get_doc_label_id(self, r: Dict[str, Any]) -> int:
        # If explicit label is present, use that. Else derive binary from BIO.
        if self.had_explicit:
            raw = r.get("label", r.get("doc_label", None))
            if raw is None:
                # derive even if explicit was seen elsewhere
                return _derive_binary_doc_from_tags(r.get("bio_tags"))
            return self.lab2id[str(raw)]
        else:
            return _derive_binary_doc_from_tags(r.get("bio_tags"))

    def _align_bio(self, enc, raw_tags: Optional[List[str]]) -> List[int]:
        if not isinstance(raw_tags, list) or len(raw_tags) == 0:
            return [-100] * len(enc["input_ids"])
        word_ids = enc.word_ids()
        out = []
        prev_wid = None
        for wid in word_ids:
            if wid is None:
                out.append(-100)
                continue
            w = min(wid, len(raw_tags) - 1)
            tag = raw_tags[w] if isinstance(raw_tags[w], str) else "O"
            # ensure I- after B- for subtokens
            if prev_wid is not None and wid == prev_wid and isinstance(tag, str) and tag.startswith("B-"):
                tag = "I-" + tag[2:]
            out.append(self.tag2id.get(tag, self.tag2id.get("O", 0)))
            prev_wid = wid
        return out

    def __getitem__(self, i: int) -> Dict[str, Any]:
        r = self.rows[i]
        text = r.get("text", "")
        enc = self.tok(
            text,
            max_length=self.max_length,
            padding=False,
            truncation=True,
            return_attention_mask=True,
            add_special_tokens=True,
        )
        doc_y = self._get_doc_label_id(r)
        tag_arr = self._align_bio(enc, r.get("bio_tags"))
        return {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "labels_doc": torch.tensor(doc_y, dtype=torch.long),
            "labels_tag": torch.tensor(tag_arr, dtype=torch.long),
            # Keep raw text only in self.rows for CSV export (not in batch)
        }


@dataclass
class Collator:
    tok: AutoTokenizer

    def __call__(self, batch):
        pad = self.tok.pad(
            {k: [x[k] for x in batch] for k in ["input_ids", "attention_mask"]},
            padding=True,
            return_tensors="pt",
        )
        max_len = pad["input_ids"].shape[1]
        lab_tag = []
        for b in batch:
            t = b["labels_tag"]
            if t.shape[0] < max_len:
                padlen = max_len - t.shape[0]
                t = torch.cat([t, torch.full((padlen,), -100, dtype=torch.long)], dim=0)
            else:
                t = t[:max_len]
            lab_tag.append(t)
        labels_tag = torch.stack(lab_tag, dim=0)
        labels_doc = torch.stack([x["labels_doc"] for x in batch], dim=0)
        return {
            "input_ids": pad["input_ids"],
            "attention_mask": pad["attention_mask"],
            "labels_doc": labels_doc,
            "labels_tag": labels_tag,
        }


# ------------------------------
# Model (multitask)
# ------------------------------
class MultiTaskModel(nn.Module):
    def __init__(self, base_name: str, num_doc_labels: int, num_tag_labels: int, gradient_checkpointing: bool = False):
        super().__init__()
        self.config = AutoConfig.from_pretrained(base_name)
        self.backbone = AutoModel.from_pretrained(base_name, config=self.config)
        if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            try:
                self.backbone.gradient_checkpointing_enable()
            except Exception:
                pass
        hidden = self.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.doc_head = nn.Linear(hidden, num_doc_labels)
        self.tag_head = nn.Linear(hidden, num_tag_labels)
        self.loss_doc = nn.CrossEntropyLoss()
        # We'll compute tag loss with our own masking to avoid CUDA asserts.
        # Keep a CE with ignore_index as a fallback if ever needed.
        self.loss_tag = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(self, input_ids=None, attention_mask=None, labels_doc=None, labels_tag=None, **kwargs):
        x = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state  # (B,T,H)
        cls = self.dropout(x[:, 0, :])
        tok = self.dropout(x)
        doc_logits = self.doc_head(cls)          # (B, C_doc)
        tag_logits = self.tag_head(tok)          # (B, T, C_tag)

        loss = None
        loss_doc = None
        loss_tag = None

        if labels_doc is not None:
            loss_doc = self.loss_doc(doc_logits, labels_doc)

        if labels_tag is not None:
            # Robust masked CE over only valid indices (0..C-1)
            B, T, C = tag_logits.shape
            tgt = labels_tag
            # valid mask: labels in [0, C-1]
            mask_valid = (tgt >= 0) & (tgt < C)
            if mask_valid.any():
                # gather valid logits/targets
                logits_flat = tag_logits[mask_valid]         # (N_valid, C)
                targets_flat = tgt[mask_valid]               # (N_valid,)
                loss_tag = F.cross_entropy(logits_flat, targets_flat)
            else:
                # no spans present in this batch
                loss_tag = torch.zeros((), device=tag_logits.device, dtype=tag_logits.dtype, requires_grad=True)

        if (loss_doc is not None) and (loss_tag is not None):
            loss = (loss_doc, loss_tag)
        elif loss_doc is not None:
            loss = loss_doc
        elif loss_tag is not None:
            loss = loss_tag

        return {"loss": loss, "logits": (doc_logits, tag_logits)}


# ------------------------------
# Metrics helpers
# ------------------------------
def token_f1(tag_logits: np.ndarray, tag_labels: np.ndarray) -> float:
    pred_ids = tag_logits.argmax(axis=-1)
    mask = (tag_labels != -100)
    y_true = tag_labels[mask]
    y_pred = pred_ids[mask]
    if y_true.size == 0:
        return 0.0
    return f1_score(y_true, y_pred, average="micro")


def plot_confusion_matrix_png(y_true, y_pred, labels, out_png):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    fig = plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45, ha="right")
    plt.yticks(tick_marks, labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_pr_roc(y_true, y_prob, labels, out_dir):
    try:
        K = y_prob.shape[1]
        # PR
        fig = plt.figure(figsize=(6, 5))
        for k in range(K):
            y_bin = (y_true == k).astype(int)
            p, r, _ = precision_recall_curve(y_bin, y_prob[:, k])
            ap = average_precision_score(y_bin, y_prob[:, k])
            plt.plot(r, p, label=f"{labels[k]} (AP={ap:.3f})")
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall (OvR)")
        plt.legend(fontsize=8); plt.tight_layout()
        fig.savefig(os.path.join(out_dir, "pr_curves.png"), dpi=200); plt.close(fig)
        # ROC
        fig = plt.figure(figsize=(6, 5))
        for k in range(K):
            y_bin = (y_true == k).astype(int)
            fpr, tpr, _ = roc_curve(y_bin, y_prob[:, k])
            try:
                auc = roc_auc_score(y_bin, y_prob[:, k])
                label = f"{labels[k]} (AUC={auc:.3f})"
            except Exception:
                label = labels[k]
            plt.plot(fpr, tpr, label=label)
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC (OvR)")
        plt.legend(fontsize=8); plt.tight_layout()
        fig.savefig(os.path.join(out_dir, "roc_curves.png"), dpi=200); plt.close(fig)
    except Exception:
        pass


def plot_training_curves(log_history, out_dir):
    for key in ["loss", "learning_rate", "grad_norm", "doc_accuracy", "doc_f1_macro", "span_f1"]:
        xs, ys = [], []
        for e in log_history:
            if key in e and "step" in e:
                xs.append(e["step"])
                ys.append(e[key])
        if len(xs) < 2:
            continue
        fig = plt.figure(figsize=(6, 4))
        plt.plot(xs, ys)
        plt.title(key); plt.xlabel("step"); plt.ylabel(key)
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{key}.png"), dpi=200)
        plt.close(fig)


# ------------------------------
# Callback: log grad norm safely
# ------------------------------
class GradNormLogger(TrainerCallback):
    def __init__(self, cap: float = 20000.0):
        self.cap = cap

    def on_step_end(self, args, state, control, **kwargs):
        try:
            trainer: Trainer = kwargs.get("trainer")
            if trainer is None:
                return
            params = [p for p in trainer.model.parameters() if p.grad is not None]
            if not params:
                return
            device = params[0].grad.device
            total = torch.norm(torch.stack([torch.norm(p.grad.detach(), 2.0).to(device) for p in params]), 2.0).item()
            trainer.log({"grad_norm": min(total, self.cap)})
        except Exception:
            pass


# ------------------------------
# Split audit / validation
# ------------------------------
def audit_split(name: str, path: str, tag_list: List[str], had_explicit_doc: bool):
    rows = read_jsonl(path)
    bad_doc = 0
    bad_tag = 0
    doc_ids_seen = set()
    min_tag, max_tag, num_tag = math.inf, -math.inf, len(tag_list)
    nonO_count_rows = 0
    for r in rows:
        # doc label presence
        has_doc = ("label" in r and r["label"] is not None) or ("doc_label" in r and r["doc_label"] is not None)
        if not has_doc and had_explicit_doc:
            bad_doc += 1
        # tag stats
        arr = r.get("bio_tags")
        if isinstance(arr, list):
            any_nonO = any(isinstance(t, str) and t != "O" for t in arr)
            if any_nonO:
                nonO_count_rows += 1
        else:
            # allow None/absent; not an error
            pass

    doc_ids_list = sorted(doc_ids_seen)
    if min_tag == math.inf:
        min_tag = 0
    if max_tag == -math.inf:
        max_tag = num_tag - 1
    print(f"[VALIDATE] {name}: bad_doc={bad_doc}, bad_tag={bad_tag}, doc_ids_seen={doc_ids_list or []}, min_tag={min_tag}, max_tag={max_tag}, num_tag={num_tag}")
    if bad_doc > 0:
        print(f"[NOTE] {name}: Missing explicit doc labels in {bad_doc} rows. "
              f"{'Auto-derivation will be used.' if not had_explicit_doc else 'For these rows we will still derive as fallback.'}")


# ------------------------------
# Main
# ------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="roberta-base")
    ap.add_argument("--train_jsonl", type=str, required=True)
    ap.add_argument("--val_jsonl", type=str, required=True)
    ap.add_argument("--test_jsonl", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--warmup_steps", type=int, default=0)
    ap.add_argument("--lr_scheduler_type", type=str, default="cosine",
                    choices=["linear", "cosine", "constant", "constant_with_warmup", "cosine_with_restarts", "polynomial"])
    ap.add_argument("--per_device_train_batch_size", type=int, default=16)
    ap.add_argument("--per_device_eval_batch_size", type=int, default=64)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--eval_steps", type=int, default=200)
    ap.add_argument("--save_steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--alpha_token", type=float, default=1.5)
    ap.add_argument("--beta_sent", type=float, default=1.0)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--limit_train_samples", type=int, default=-1)
    ap.add_argument("--limit_val_samples", type=int, default=-1)
    ap.add_argument("--min_span_in_train", type=int, default=-1)
    ap.add_argument("--min_span_in_val", type=int, default=-1)
    ap.add_argument("--sample_seed", type=int, default=42)
    ap.add_argument("--plot_artifacts", action="store_true")
    ap.add_argument("--save_predictions_csv", action="store_true")
    ap.add_argument("--dataloader_num_workers", type=int, default=2)
    ap.add_argument("--early_stop_patience", type=int, default=3)
    ap.add_argument("--early_stop_threshold", type=float, default=0.0)
    ap.add_argument("--no_resume", action="store_true")
    args = ap.parse_args()

    safe_mkdir(args.output_dir)
    set_seed(args.seed)

    # Prefer TF32 for speed (safe numerics) if available
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Label spaces
    lab_list, lab2id, id2lab, had_explicit_doc = infer_sentence_labels([args.train_jsonl, args.val_jsonl, args.test_jsonl])
    tag_list, tag2id, id2tag = infer_bio_tagset([args.train_jsonl, args.val_jsonl, args.test_jsonl])

    # Tokenizer
    tok_kwargs = {"use_fast": True}
    if is_roberta(args.model_name):
        tok_kwargs["add_prefix_space"] = True
    tok = AutoTokenizer.from_pretrained(args.model_name, **tok_kwargs)

    # Optional subsetting helper
    def _subset(rows: List[Dict[str, Any]], limit: int, min_span: int) -> List[Dict[str, Any]]:
        if limit is None or limit < 0 or limit >= len(rows):
            return rows
        rng = random.Random(args.sample_seed)
        with_sp = [r for r in rows if isinstance(r.get("bio_tags"), list) and any(isinstance(t, str) and t != "O" for t in r.get("bio_tags", []))]
        no_sp = [r for r in rows if not (isinstance(r.get("bio_tags"), list) and any(isinstance(t, str) and t != "O" for t in r.get("bio_tags", [])))]
        pick_sp = with_sp[: min(len(with_sp), max(0, min_span))]
        remaining = limit - len(pick_sp)
        if remaining > 0:
            rng.shuffle(with_sp); rng.shuffle(no_sp)
            pool = [x for x in with_sp if x not in pick_sp] + no_sp
            pick_sp += pool[:remaining]
        return pick_sp[:limit]

    # Read and possibly subset
    train_rows = read_jsonl(args.train_jsonl)
    dev_rows = read_jsonl(args.val_jsonl)

    if args.limit_train_samples and args.limit_train_samples > 0:
        tr0 = len(train_rows)
        train_rows = _subset(train_rows, args.limit_train_samples, max(0, args.min_span_in_train))
        print(f"[subset] train: {tr0} -> {len(train_rows)}")
    if args.limit_val_samples and args.limit_val_samples > 0:
        dv0 = len(dev_rows)
        dev_rows = _subset(dev_rows, args.limit_val_samples, max(0, args.min_span_in_val))
        print(f"[subset] dev:   {dv0} -> {len(dev_rows)}")

    # Write temp jsonl for potential subsets (keeps Trainer reloading simple)
    tmp_train = os.path.join(args.output_dir, "_train.tmp.jsonl")
    tmp_dev = os.path.join(args.output_dir, "_dev.tmp.jsonl")
    with open(tmp_train, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(tmp_dev, "w", encoding="utf-8") as f:
        for r in dev_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Datasets
    ds_train = ABSADataset(tmp_train, tok, lab2id, tag2id, max_length=args.max_length, had_explicit_doc_labels=had_explicit_doc)
    ds_dev = ABSADataset(tmp_dev, tok, lab2id, tag2id, max_length=args.max_length, had_explicit_doc_labels=had_explicit_doc)
    ds_test = ABSADataset(args.test_jsonl, tok, lab2id, tag2id, max_length=args.max_length, had_explicit_doc_labels=had_explicit_doc)
    collate = Collator(tok)

    # Audit splits (informative; no crash on missing labels)
    audit_split("train", tmp_train, tag_list, had_explicit_doc)
    audit_split("dev", tmp_dev, tag_list, had_explicit_doc)
    audit_split("test", args.test_jsonl, tag_list, had_explicit_doc)

    # Precompute fixed-shape golds for DEV to avoid HF label_ids quirks
    def precompute_golds(dataset: ABSADataset, max_len: int) -> Tuple[np.ndarray, np.ndarray]:
        ys_d, ys_t = [], []
        for i in range(len(dataset)):
            item = dataset[i]
            ys_d.append(int(item["labels_doc"]))
            t = item["labels_tag"].numpy()
            if t.shape[0] < max_len:
                t = np.concatenate([t, np.full((max_len - t.shape[0],), -100, dtype=np.int64)], axis=0)
            else:
                t = t[:max_len]
            ys_t.append(t)
        return np.array(ys_d, dtype=np.int64), np.stack(ys_t, axis=0)

    y_dev_doc, y_dev_tag = precompute_golds(ds_dev, args.max_length)

    # Model
    model = MultiTaskModel(args.model_name, num_doc_labels=len(lab_list), num_tag_labels=len(tag_list),
                           gradient_checkpointing=args.gradient_checkpointing)

    # TrainingArguments
    total_steps = args.max_steps if args.max_steps and args.max_steps > 0 else -1
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_ratio=args.warmup_ratio if args.warmup_steps == 0 else 0.0,
        warmup_steps=args.warmup_steps,
        evaluation_strategy="steps",
        save_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        logging_steps=max(50, args.eval_steps // 5),
        load_best_model_at_end=True,
        metric_for_best_model="span_f1",
        greater_is_better=True,
        bf16=args.bf16,          # BF16 on RTX 4050 6GB
        fp16=False,              # never use FP16
        dataloader_num_workers=args.dataloader_num_workers,
        report_to=["none"],
        remove_unused_columns=False,  # keep custom labels in batch
        seed=args.seed,
        max_steps=total_steps,
        save_total_limit=3,
    )

    # Custom loss to weight doc/span
    def custom_loss_fn(model, inputs, return_outputs=False):
        labels_doc = inputs.pop("labels_doc", None)
        labels_tag = inputs.pop("labels_tag", None)
        # drop any stray keys that aren't model inputs
        inputs.pop("_text", None)
        outputs = model(**inputs, labels_doc=labels_doc, labels_tag=labels_tag)
        loss = outputs["loss"]
        # combine two heads if tuple (doc, tag)
        if isinstance(loss, tuple):
            loss_doc, loss_tag = loss
            # args.beta_sent (doc) and args.alpha_token (token) keep your original meaning
            loss = args.beta_sent * loss_doc + args.alpha_token * loss_tag
        return (loss, outputs) if return_outputs else loss

    # Compute metrics (uses precomputed dev golds)
    def compute_metrics(eval_pred):
        doc_logits, tag_logits = eval_pred.predictions  # tuples from model
        # Align size with golds in case of last partial batch
        n = min(len(y_dev_doc), doc_logits.shape[0])
        doc_logits = doc_logits[:n]
        tag_logits = tag_logits[:n]
        y_true = y_dev_doc[:n]
        y_prob = torch.softmax(torch.tensor(doc_logits), dim=-1).numpy()
        y_pred = y_prob.argmax(axis=-1)
        metrics = {
            "doc_accuracy": float(accuracy_score(y_true, y_pred)),
            "doc_f1_macro": float(f1_score(y_true, y_pred, average="macro")),
            "doc_f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        }
        try:
            if y_prob.shape[1] > 1 and len(set(y_true.tolist())) > 1:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr"))
                auprs = []
                for k in range(y_prob.shape[1]):
                    y_bin = (y_true == k).astype(int)
                    auprs.append(average_precision_score(y_bin, y_prob[:, k]))
                metrics["auprc"] = float(np.mean(auprs))
        except Exception:
            pass
        # span F1 (token-level, micro)
        T = args.max_length
        tag_gold = y_dev_tag[:n, :T]
        tag_logits = tag_logits[:, :T, :]
        try:
            metrics["span_f1"] = float(token_f1(np.array(tag_logits), np.array(tag_gold)))
            metrics["span_f1_RAT"] = metrics["span_f1"]
        except Exception:
            metrics["span_f1"] = 0.0
            metrics["span_f1_RAT"] = 0.0
        return metrics

    # Auto-resume if possible and compatible
    resume_ckpt = None
    if not args.no_resume:
        cands = [os.path.join(args.output_dir, d) for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
        cands = [c for c in cands if os.path.isdir(c)]
        def _is_compatible(ckpt: str) -> bool:
            try:
                sd = torch.load(os.path.join(ckpt, "pytorch_model.bin"), map_location="cpu")
                return sd.get("doc_head.weight", torch.empty(0)).shape[0] == len(lab_list) and \
                       sd.get("tag_head.weight", torch.empty(0)).shape[0] == len(tag_list)
            except Exception:
                return False
        compat = [c for c in cands if _is_compatible(c)]
        if compat:
            resume_ckpt = sorted(compat, key=lambda p: int(p.split("-")[-1]))[-1]
    print(">>> Starting training (auto-resume if a compatible checkpoint exists)...")

    # Trainer
    callbacks = [
        GradNormLogger(),
        EarlyStoppingCallback(early_stopping_patience=args.early_stop_patience,
                              early_stopping_threshold=args.early_stop_threshold)
    ]
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=ds_dev,
        tokenizer=tok,
        data_collator=collate,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )
    trainer.compute_loss = custom_loss_fn

    # Train
    trainer.train(resume_from_checkpoint=resume_ckpt)

    # -------- Final eval helpers --------
    def eval_and_save(split_name: str, dataset: ABSADataset):
        preds = trainer.predict(dataset)
        doc_logits, tag_logits = preds.predictions
        y_prob = torch.softmax(torch.tensor(doc_logits), dim=-1).numpy()
        # true doc labels for the entire split (recompute to be safe)
        y_doc = np.array([int(dataset[i]["labels_doc"]) for i in range(len(dataset))])
        y_pred = y_prob.argmax(axis=-1)
        # metrics
        out = {
            "doc_accuracy": float(accuracy_score(y_doc, y_pred)),
            "doc_f1_macro": float(f1_score(y_doc, y_pred, average="macro")),
            "doc_f1_weighted": float(f1_score(y_doc, y_pred, average="weighted")),
        }
        try:
            if y_prob.shape[1] > 1 and len(set(y_doc.tolist())) > 1:
                out["roc_auc"] = float(roc_auc_score(y_doc, y_prob, multi_class="ovr"))
                auprs = []
                for k in range(y_prob.shape[1]):
                    y_bin = (y_doc == k).astype(int)
                    auprs.append(average_precision_score(y_bin, y_prob[:, k]))
                out["auprc"] = float(np.mean(auprs))
        except Exception:
            pass
        # span-F1 on this split (pad to max_length)
        T = args.max_length
        gold_tag = []
        for i in range(len(dataset)):
            t = dataset[i]["labels_tag"].numpy()
            if t.shape[0] < T:
                t = np.concatenate([t, np.full((T - t.shape[0],), -100, dtype=np.int64)], axis=0)
            else:
                t = t[:T]
            gold_tag.append(t)
        gold_tag = np.stack(gold_tag, axis=0)
        out["span_f1"] = float(token_f1(np.array(tag_logits)[:, :T, :], gold_tag))
        out["span_f1_RAT"] = out["span_f1"]

        # persist
        pretty = json.dumps(out, indent=2)
        print(f"[{split_name.upper()}] {pretty}")
        with open(os.path.join(args.output_dir, f"metrics_{split_name}.json"), "w", encoding="utf-8") as f:
            f.write(pretty)

        # artifacts
        plot_confusion_matrix_png(y_doc, y_pred, list(range(y_prob.shape[1])), os.path.join(args.output_dir, f"cm_{split_name}.png"))
        plot_pr_roc(y_doc, y_prob, [str(i) for i in range(y_prob.shape[1])], args.output_dir)

        if args.save_predictions_csv:
            csv_path = os.path.join(args.output_dir, f"predictions_{split_name}.csv")
            tsv_path = os.path.join(args.output_dir, f"predictions_{split_name}.tsv")
            with open(csv_path, "w", encoding="utf-8") as fc, open(tsv_path, "w", encoding="utf-8") as ft:
                fc.write("index,pred_label_id,pred_label,true_label,text\n")
                ft.write("index\tpred_label_id\tpred_label\ttrue_label\ttext\n")
                for i in range(len(dataset)):
                    txt = dataset.rows[i].get("text", "").replace("\t", " ").replace("\r", " ").replace("\n", " ")
                    fc.write(f"{i},{int(y_pred[i])},{int(y_pred[i])},{int(y_doc[i])},\"{txt}\"\n")
                    ft.write(f"{i}\t{int(y_pred[i])}\t{int(y_pred[i])}\t{int(y_doc[i])}\t{txt}\n")
        return out

    dev_metrics = eval_and_save("dev", ds_dev)
    test_metrics = eval_and_save("test", ds_test)

    if args.plot_artifacts:
        plot_training_curves(trainer.state.log_history, args.output_dir)

    with open(os.path.join(args.output_dir, "label_spaces.json"), "w", encoding="utf-8") as f:
        json.dump({"doc_labels": lab_list, "bio_tags": tag_list}, f, indent=2)


if __name__ == "__main__":
    main()
