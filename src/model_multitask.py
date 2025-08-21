import torch
from torch import nn
from transformers import AutoModel

class MultiTaskABSA(nn.Module):
    def __init__(self, backbone_name, num_token_labels, num_sent_labels):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone_name)
        hid = self.backbone.config.hidden_size
        self.token_head = nn.Linear(hid, num_token_labels)
        self.sent_head  = nn.Linear(hid, num_sent_labels)
        self.ce_tok = nn.CrossEntropyLoss(ignore_index=-100)
        self.ce_cls = nn.CrossEntropyLoss()

    def forward(self, input_ids, attention_mask, labels_token=None, labels_sent=None, has_spans=None, alpha_token=1.0, beta_sent=1.0, **_):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state
        cls = seq[:,0]
        logits_tok = self.token_head(seq)
        logits_cls = self.sent_head(cls)

        loss = None
        if labels_sent is not None:
            loss_sent = self.ce_cls(logits_cls, labels_sent)
            loss = beta_sent*loss_sent
        if labels_token is not None and has_spans is not None and has_spans.sum()>0:
            mask = has_spans.bool()
            loss_tok = self.ce_tok(logits_tok[mask], labels_token[mask])
            loss = loss + alpha_token*loss_tok if loss is not None else alpha_token*loss_tok
        return {"logits_tok": logits_tok, "logits_cls": logits_cls, "loss": loss}
