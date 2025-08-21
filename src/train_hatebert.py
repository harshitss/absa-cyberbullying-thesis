# src/train_hatebert.py
import os, gc, multiprocessing as mp
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import Dataset
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, EarlyStoppingCallback,
    DataCollatorWithPadding, TrainerCallback
)


if os.name == "nt":
    mp.freeze_support()
    try:
        torch.multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

# ------------------------------- Utility -------------------------------
def load_split(name: str) -> Dataset:
    df = pd.read_csv(f"data/processed/merged/{name}.csv")[["text", "label"]]
    return Dataset.from_pandas(df)

def tokenize_fn(batch, tok, maxlen: int):
    return tok(batch["text"], padding=False, truncation=True, max_length=maxlen)

def compute_metrics(eval_pred):
    preds = eval_pred.predictions.argmax(-1)
    labels = eval_pred.label_ids
    acc = accuracy_score(labels, preds)
    P, R, F1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {"accuracy": acc, "macro_f1": F1, "macro_precision": P, "macro_recall": R}

class GpuStatsCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step and state.global_step % 300 == 0 and torch.cuda.is_available():
            mem_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
            print(f"[Step {state.global_step}] GPU memory: {mem_mb:.1f} MB")
            gc.collect()
            torch.cuda.empty_cache()

    def on_epoch_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            mem_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
            print(f"[Epoch {int(state.epoch)} end] GPU memory: {mem_mb:.1f} MB")

def main():
    # ------------------------------- Fast + Stable GPU setup -------------------------------
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"    # avoid OpenMP duplicate DLL crash on Windows
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"        # use first GPU

    if not torch.cuda.is_available():
        raise SystemExit("❌ CUDA not available — aborting to avoid long CPU training.")

    device = torch.device("cuda")
    # Ada/Lovelace best practices
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    print("🔥 Training on:", device)

    # ------------------------------- Config -------------------------------
    MODEL_NAME = "GroNLP/hateBERT"
    MAXLEN = 256  # bump from 192 for better utilization (reduce if OOM)
    ART_DIR = "artifacts/docclf_hatebert_fast"
    os.makedirs(ART_DIR, exist_ok=True)

    # ------------------------------- Data -------------------------------
    train = load_split("train")
    dev   = load_split("dev")
    test  = load_split("test")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    train = train.map(lambda b: tokenize_fn(b, tok, MAXLEN), batched=True, desc="Tokenize train")
    dev   = dev.map(  lambda b: tokenize_fn(b, tok, MAXLEN), batched=True, desc="Tokenize dev")
    test  = test.map(  lambda b: tokenize_fn(b, tok, MAXLEN), batched=True, desc="Tokenize test")

    cols = ["input_ids", "attention_mask", "label"]
    for ds in (train, dev, test):
        ds.set_format("torch", columns=cols)

    # dynamic padding to multiple of 8 → better kernel efficiency
    collator = DataCollatorWithPadding(tokenizer=tok, pad_to_multiple_of=8)

    # ------------------------------- Model + Loss -------------------------------
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3).to(device)
    print("🔥 Model is on device:", next(model.parameters()).device)

    # class weights for imbalance (computed from TRAIN)
    labels_np = np.array(train["label"])
    counts = np.bincount(labels_np, minlength=3).astype(np.float32)
    weights = torch.tensor(counts.sum() / (counts + 1e-9), dtype=torch.float, device=device)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.CrossEntropyLoss(weight=weights)(outputs.logits, labels)
            return (loss, outputs) if return_outputs else loss

        # print GPU memory every 300 steps (quieter)
        def training_step(self, model, inputs):
            loss = super().training_step(model, inputs)
            if self.state.global_step and self.state.global_step % 300 == 0 and torch.cuda.is_available():
                mem_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
                print(f"[Step {self.state.global_step}] GPU memory: {mem_mb:.1f} MB")
                gc.collect()
                torch.cuda.empty_cache()
            return loss

    # ------------------------------- Training arguments (speed-optimized) -------------------------------
    args = TrainingArguments(
        output_dir=ART_DIR,
        learning_rate=2e-5,
        per_device_train_batch_size=32,      # ↑ bigger batch => fewer steps (reduce if OOM)
        per_device_eval_batch_size=64,       # ↑ faster eval
        gradient_accumulation_steps=1,
        num_train_epochs=3,                  # ↓ fewer epochs; early stopping keeps best
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        seed=42,

        # stability / regularization
        max_grad_norm=1.0,
        weight_decay=0.01,
        label_smoothing_factor=0.05,
        warmup_ratio=0.10,

        # utilization / throughput
        bf16=True, fp16=False,               # prefer bf16 on RTX 40xx
        group_by_length=True,                # less padding → better throughput
        dataloader_num_workers=4,            # Windows-safe with spawn guard
        dataloader_pin_memory=True,
        gradient_checkpointing=True,         # trades tiny compute for much lower mem
        torch_compile=False,                 # set True for extra speed; first epoch slower

        # housekeeping
        logging_steps=100,
        save_total_limit=2,
        report_to=[],                        # no TB overhead; use ["tensorboard"] if desired
    )

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train,
        eval_dataset=dev,
        tokenizer=tok,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[GpuStatsCallback(), EarlyStoppingCallback(early_stopping_patience=1)],
    )

    # ------------------------------- Train & Evaluate -------------------------------
    trainer.train()
    print("DEV:", trainer.evaluate())
    print("TEST:", trainer.evaluate(test))

    trainer.save_model(os.path.join(ART_DIR, "best"))
    tok.save_pretrained(os.path.join(ART_DIR, "best"))

    # ------------------------------- Detailed Test Report + Confusion Matrix -------------------------------
    preds_test = trainer.predict(test)
    y_true = preds_test.label_ids
    y_pred = preds_test.predictions.argmax(-1)

    target_names = ["normal", "offensive", "hate"]
    report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    print("\nClassification Report:\n", report)

    with open(os.path.join(ART_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion Matrix - HateBERT")
    plt.tight_layout()
    plt.savefig(os.path.join(ART_DIR, "confusion_matrix.png"))
    plt.close()

    # ------------------------------- Save logits for threshold tuning (optional) -------------------------------
    # Dev logits
    preds_dev = trainer.predict(dev)
    np.save(os.path.join(ART_DIR, "dev_logits.npy"), preds_dev.predictions)
    np.save(os.path.join(ART_DIR, "dev_labels.npy"), preds_dev.label_ids)
    # Test logits
    np.save(os.path.join(ART_DIR, "test_logits.npy"), preds_test.predictions)
    np.save(os.path.join(ART_DIR, "test_labels.npy"), y_true)


if __name__ == "__main__":
    main()
