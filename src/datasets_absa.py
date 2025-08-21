import json, torch
from transformers import AutoTokenizer

class ABSADataset(torch.utils.data.Dataset):
    def __init__(self, jsonl_path, tokenizer_name, tag2id, lab2id, max_length=256):
        self.tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
        self.samples=[]
        with open(jsonl_path,"r",encoding="utf-8") as f:
            for l in f:
                d=json.loads(l)
                self.samples.append({
                    "text": d["text"],
                    "label": d.get("label_str"),
                    "bio_tags": d.get("bio_tags"),
                })
        self.tag2id=tag2id; self.lab2id=lab2id; self.max_length=max_length

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        s=self.samples[i]
        enc=self.tok(s["text"], return_offsets_mapping=True,
                     truncation=True, max_length=self.max_length, add_special_tokens=True)
        # token labels
        has_spans = bool(s["bio_tags"]) and any(t!="O" for t in s["bio_tags"])
        if has_spans:
            bio_ids=[self.tag2id[t] for t in s["bio_tags"]]
            L=len(enc["input_ids"])
            if len(bio_ids)>=L:
                bio_ids = bio_ids[:L]
            else:
                bio_ids = bio_ids + [-100]*(L-len(bio_ids))
        else:
            bio_ids = [-100]*len(enc["input_ids"])

        sent_id = self.lab2id[str(s["label"])]

        item = {k: torch.tensor(v) for k,v in enc.items() if k!="offset_mapping"}
        item["labels_token"] = torch.tensor(bio_ids)
        item["labels_sent"]  = torch.tensor(sent_id)
        item["has_spans"]    = torch.tensor(1 if has_spans else 0)
        return item

class Collator:
    def __init__(self, pad_token_id): self.pad = pad_token_id
    def __call__(self, batch):
        keys=["input_ids","token_type_ids","attention_mask"]
        out={}
        for k in keys:
            if k in batch[0]:
                L=max(len(b[k]) for b in batch)
                pad_val=0 if k!="input_ids" else self.pad
                out[k]=torch.stack([ torch.nn.functional.pad(b[k], (0,L-len(b[k])), value=pad_val) for b in batch ])
        def pad_list(tname, padv):
            L=max(len(b[tname]) for b in batch)
            return torch.stack([ torch.nn.functional.pad(b[tname], (0,L-len(b[tname])), value=padv) for b in batch ])
        out["labels_token"]=pad_list("labels_token",-100)
        out["labels_sent"]=torch.stack([b["labels_sent"] for b in batch])
        out["has_spans"]=torch.stack([b["has_spans"] for b in batch])
        return out
