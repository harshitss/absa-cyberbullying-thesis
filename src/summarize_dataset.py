import io, json, argparse, collections

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    args = ap.parse_args()

    n = 0
    src = collections.Counter()
    labels = collections.Counter()
    spans = 0
    with io.open(args.jsonl, encoding="utf-8") as f:
        for l in f:
            d = json.loads(l)
            n += 1
            src.update([d.get("source","?")])
            labels.update([str(d.get("label_str"))])
            bt = d.get("bio_tags") or []
            if any(t != "O" for t in bt):
                spans += 1
    print(f"[{args.jsonl}] rows={n}")
    print("  sources:", dict(src))
    print("  labels :", dict(labels))
    print("  rows with spans:", spans)

if __name__ == "__main__":
    main()
