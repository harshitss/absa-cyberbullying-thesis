import os, torch, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          Trainer, TrainingArguments, EarlyStoppingCallback)
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)


if not torch.cuda.is_available():
    raise SystemExit("❌ CUDA not available — training aborted. Please check drivers/CUDA install.")

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # only use first GPU
device = torch.device("cuda")
print("🔥 Training on:", device)


MODEL = os.getenv("MODEL_NAME", "roberta-base")
MAXLEN = 192

def load_split(name):
    df = pd.read_csv(f"data/processed/merged/{name}.csv")[["text","label"]]
    return Dataset.from_pandas(df)

def tokenize(ex, tok):
    return tok(ex["text"], padding="max_length", truncation=True, max_length=MAXLEN)

def compute_metrics(p):
    y_pred = p.predictions.argmax(-1); y_true = p.label_ids
    acc = accuracy_score(y_true, y_pred)
    P,R,F1,_ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy":acc, "macro_f1":F1, "macro_precision":P, "macro_recall":R}

train = load_split("train"); dev = load_split("dev"); test = load_split("test")

tok = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
train = train.map(lambda b: tokenize(b, tok), batched=True)
dev   = dev.map(lambda b: tokenize(b, tok), batched=True)
test  = test.map(lambda b: tokenize(b, tok), batched=True)
for ds in (train,dev,test): 
    ds.set_format("torch", columns=["input_ids","attention_mask","label"])


model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3).to(device)
print("🔥 Model is on device:", next(model.parameters()).device)

labels = np.array(train["label"])
counts = np.bincount(labels, minlength=3)
weights = torch.tensor(counts.sum()/(counts+1e-9), dtype=torch.float).to(device)

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        labs = inputs.pop("labels")
        out = model(**inputs)
        loss = torch.nn.CrossEntropyLoss(weight=weights)(out.logits, labs)
        return (loss, out) if return_outputs else loss

    def training_step(self, model, inputs):  
        # override to show GPU memory live
        loss = super().training_step(model, inputs)
        if self.state.global_step % 50 == 0 and torch.cuda.is_available():
            mem = torch.cuda.memory_allocated() / (1024**2)
            print(f"[Step {self.state.global_step}] GPU memory: {mem:.1f} MB")
        return loss

# ------------------------------------------------------------------
# Training arguments
# ------------------------------------------------------------------
args = TrainingArguments(
    output_dir="artifacts/docclf_roberta",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=5,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    seed=42,
    fp16=True,                # mixed precision for speed
    report_to=["tensorboard"],
)

trainer = WeightedTrainer(model=model, args=args,
                          train_dataset=train, eval_dataset=dev,
                          tokenizer=tok, compute_metrics=compute_metrics,
                          callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])

# ------------------------------------------------------------------
# Train & evaluate
# ------------------------------------------------------------------
trainer.train()
print("DEV:", trainer.evaluate())
print("TEST:", trainer.evaluate(test))
trainer.save_model("artifacts/docclf_roberta/best")
tok.save_pretrained("artifacts/docclf_roberta/best")

# ------------------------------------------------------------------
# Detailed evaluation on test set
# ------------------------------------------------------------------
preds = trainer.predict(test)
y_true = preds.label_ids
y_pred = preds.predictions.argmax(-1)

target_names = ["normal","offensive","hate"]
report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
print("\nClassification Report:\n", report)

with open("artifacts/docclf_roberta/classification_report.txt","w") as f:
    f.write(report)

cm = confusion_matrix(y_true, y_pred, labels=[0,1,2])
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=target_names, yticklabels=target_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - RoBERTa Baseline")
plt.tight_layout()
plt.savefig("artifacts/docclf_roberta/confusion_matrix.png")
plt.close()
