import json

def infer_tags(jsonl_path, max_scan=5000):
    tags=set()
    with open(jsonl_path,"r",encoding="utf-8") as f:
        for i,l in enumerate(f):
            d=json.loads(l); t=d.get("bio_tags")
            if t: tags.update(t)
            if i>=max_scan and tags: break
    # default to RAT schema if nothing found
    tag_list = (["O"] + sorted([t for t in tags if t!="O"])) if tags else ["O","B-RAT","I-RAT"]
    return {t:i for i,t in enumerate(tag_list)}, {i:t for i,t in enumerate(tag_list)}

def infer_sentence_labels(jsonl_path, max_scan=200000):
    labs=set()
    with open(jsonl_path,"r",encoding="utf-8") as f:
        for i,l in enumerate(f):
            d=json.loads(l); lab=d.get("label_str")
            if lab is not None: labs.add(str(lab))
            if i>=max_scan and labs: break
    lab_list = sorted(labs) or ["offensive","not-offensive"]
    return {t:i for i,t in enumerate(lab_list)}, {i:t for i,t in enumerate(lab_list)}
