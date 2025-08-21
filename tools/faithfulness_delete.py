# tools/faithfulness_delete.py
# Faithfulness via deletion of predicted abusive spans using your custom multitask model.

import argparse, os, json, ast, math
from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from transformers import AutoTokenizer, AutoConfig, AutoModel

def is_roberta(name: str) -> bool:
    n = name.lower()
    return "roberta" in n or "xlm-roberta" in n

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

    def forward(self, input_ids=None, attention_mask=None):
        x = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state  # (B,T,H)
        cls = self.dropout(x[:, 0, :])
        tok = self.dropout(x)
        doc_logits = self.doc_head(cls)      # (B, C_doc)
        tag_logits = self.tag_head(tok)      # (B, T, C_tag)
        return doc_logits, tag_logits

def load_ckpt_into_model(model: nn.Module, ckpt_dir: str):
    st_path = os.path.join(ckpt_dir, "model.safetensors")
    bin_path = os.path.join(ckpt_dir, "pytorch_model.bin")
    state_dict = None
    if os.path.exists(st_path):
        from safetensors.torch import load_file
        state_dict = load_file(st_path)
    elif os.path.exists(bin_path):
        try:
            state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
        except TypeError:
            state_dict = torch.load(bin_path, map_location="cpu")
    else:
        raise RuntimeError(f"No model.safetensors or pytorch_model.bin found in {ckpt_dir}")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # Not fatal if missing/unused keys; we only need backbone + doc_head/tag_head
    if missing:
        print(f"[WARN] Missing keys: {len(missing)} (ok if irrelevant).")
    if unexpected:
        print(f"[WARN] Unexpected keys: {len(unexpected)} (ok if extra).")

def contiguous_spans_from_tags(tag_ids: List[int], id2tag: List[str], offsets: List[Tuple[int,int]]) -> List[Tuple[int,int]]:
    spans = []
    current = None
    for i, tid in enumerate(tag_ids):
        if i >= len(offsets): break
        s, e = offsets[i]
        if s == e:  # specials/pad
            continue
        tag = id2tag[tid] if 0 <= tid < len(id2tag) else "O"
        is_abuse = (tag != "O")
        if is_abuse:
            if current is None:
                current = [s, e]
            else:
                current[1] = e
        else:
            if current is not None:
                spans.append(tuple(current)); current = None
    if current is not None:
        spans.append(tuple(current))
    if not spans: return []
    spans.sort()
    merged = [list(spans[0])]
    for s,e in spans[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s,e])
    return [tuple(x) for x in merged]

def mask_by_spans(text: str, spans: List[Tuple[int,int]], token="…") -> str:
    if not spans: return text
    chars = list(text)
    n = len(chars)
    for s,e in spans:
        s = max(0, min(n, s)); e = max(0, min(n, e))
        for i in range(s, e):
            chars[i] = token
    return "".join(chars)

@torch.no_grad()
def score_doc(model, tok, text, device, max_length=128, use_bf16=False):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_length)
    enc = {k: v.to(device) for k,v in enc.items()}
    if use_bf16 and device == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            doc_logits, _ = model(**enc)
    else:
        doc_logits, _ = model(**enc)
    # cast to float32 before softmax (fixes bf16 TypeError)
    p = torch.softmax(doc_logits.float(), dim=-1).squeeze(0)
    return p

@torch.no_grad()
def predict_spans(model, tok, text, id2tag, device, max_length=128, use_bf16=False):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_length, return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping").squeeze(0).tolist()
    enc = {k: v.to(device) for k,v in enc.items()}
    if use_bf16 and device == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, tag_logits = model(**enc)
    else:
        _, tag_logits = model(**enc)
    tag_ids = tag_logits.argmax(dim=-1).squeeze(0).tolist()
    return contiguous_spans_from_tags(tag_ids, id2tag, offsets)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="runs\\rbase_full5final_span")
    ap.add_argument("--checkpoint_dir", required=True, help="runs\\...\\checkpoint-3000")
    ap.add_argument("--pred_csv", required=True, help="runs\\...\\predictions_test.csv (used to read texts)")
    ap.add_argument("--base_model", default="roberta-base")
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    # label spaces from training run
    with open(os.path.join(args.run_dir, "label_spaces.json"), "r", encoding="utf-8") as f:
        spaces = json.load(f)
    doc_labels = spaces["doc_labels"]
    bio_tags = spaces["bio_tags"]
    id2tag = list(bio_tags)

    # tokenizer
    tok_kwargs = {"use_fast": True}
    if is_roberta(args.base_model):
        tok_kwargs["add_prefix_space"] = True
    tok = AutoTokenizer.from_pretrained(args.base_model, **tok_kwargs)

    # model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultiTaskModel(args.base_model, num_doc_labels=len(doc_labels), num_tag_labels=len(bio_tags))
    load_ckpt_into_model(model, args.checkpoint_dir)
    model.to(device).eval()

    # read predictions CSV for texts
    sep = "\t" if args.pred_csv.lower().endswith(".tsv") else ","
    df = pd.read_csv(args.pred_csv, sep=sep)
    text_col = next((c for c in ["text","raw_text","content","tweet"] if c in df.columns), None)
    if text_col is None:
        raise RuntimeError("predictions CSV must contain a text column (tried: text/raw_text/content/tweet)")
    texts = df[text_col].astype(str).tolist()

    use_bf16 = bool(args.bf16 and device == "cuda")

    p_orig_list, p_mask_list, deltas, span_counts, span_char_ranges = [], [], [], [], []
    # choose abusive class index; your doc labels are binary 0/1 in practice
    abusive_idx = 1 if len(doc_labels) >= 2 else 0

    for t in texts:
        # score original
        p = score_doc(model, tok, t, device, args.max_length, use_bf16)
        p_abuse = float(p[abusive_idx].item())
        p_orig_list.append(p_abuse)

        # predict spans, mask, rescore
        spans = predict_spans(model, tok, t, id2tag, device, args.max_length, use_bf16)
        span_counts.append(len(spans))
        span_char_ranges.append(str(spans))
        masked = mask_by_spans(t, spans, "…")

        p_m = score_doc(model, tok, masked, device, args.max_length, use_bf16)
        p_mask = float(p_m[abusive_idx].item())
        p_mask_list.append(p_mask)
        deltas.append(p_abuse - p_mask)

    out = df.copy()
    out["p_doc_orig"] = p_orig_list
    out["p_doc_masked"] = p_mask_list
    out["faithfulness_delta"] = deltas
    out["predicted_span_count"] = span_counts
    out["predicted_span_char_ranges"] = span_char_ranges

    out.to_csv(args.out_csv, index=False)
    print(f"[OK] Wrote faithfulness CSV → {args.out_csv}")
    print(f"Mean Δp: {np.mean(deltas):.4f} | % with Δp ≥ 0.20: {100.0*np.mean(np.array(deltas)>=0.20):.2f}% (N={len(deltas)})")

if __name__ == "__main__":
    main()
