# Data

This project uses three primary datasets for Aspect-Based Sentiment Analysis (ABSA) in the context of cyberbullying and hate speech detection:

- **Hatexplain** ([Mathew et al., 2021](https://arxiv.org/abs/2012.10289))  
- **OLID** (Offensive Language Identification Dataset; [Zampieri et al., 2019](https://sites.google.com/site/offensevalsharedtask/))  
- **Wikipedia Toxic Comments** subset (from [Jigsaw Toxic Comment Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge))  

⚠️ Due to licensing and file size constraints, **the full datasets are not included in this repository**.  
Instead, we provide **small sample files** under [`data/sample/`](../data/sample) so you can run the pipeline end-to-end without downloading gigabytes of data.

---

## 📂 Repository structure
data/
├── raw/ # Place original raw datasets here (not tracked by Git)
├── processed/ # Processed/cleaned JSONL files (generated locally)
├── sample/ # ✅ Small sample files (included in GitHub)
└── README.md # This file


---

## 🔽 Download instructions

1. **Hatexplain**  
   - Download from: [https://github.com/hate-alert/Hatexplain](https://github.com/hate-alert/Hatexplain)  
   - Place the raw JSON file into `data/raw/hatexplain/`

2. **OLID**  
   - Download from: [https://sites.google.com/site/offensevalsharedtask/](https://sites.google.com/site/offensevalsharedtask/)  
   - Place the TSV into `data/raw/olid/`

3. **Wikipedia Toxic Comments**  
   - Download from Kaggle: [https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data)  
   - Place into `data/raw/wiki/`

---

## ⚙️ Preprocessing

After placing the raw files, run the preprocessing pipeline to create processed JSONL files:

```bash
# Example: Hatexplain
python src/process_hatexplain_to_standard.py \
    --in data/raw/hatexplain/hatexplain.json \
    --out data/processed/hatexplain_bio.jsonl

# Example: OLID
python src/process_olid.py \
    --in data/raw/olid/olid-training-v1.0.tsv \
    --out data/processed/olid_bio.jsonl

# Example: Merge + Split
python src/merge_and_split.py \
    --inputs data/processed/hatexplain_bio.jsonl data/processed/olid_bio.jsonl data/processed/wiki_bio.jsonl \
    --out_prefix data/processed/combined

