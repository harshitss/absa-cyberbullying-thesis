"""
Central place for paths and constants.
Edit here if you move folders or rename files.
"""
from dataclasses import dataclass
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

@dataclass(frozen=True)
class DataPaths:
    raw_dir: str = os.path.join(PROJECT_ROOT, "data", "raw")
    processed_dir: str = os.path.join(PROJECT_ROOT, "data", "processed")

    hatexplain_zip: str = os.path.join(raw_dir, "HateXplain.zip")
    hatexplain_dir: str = os.path.join(raw_dir, "HateXplain")
    hatexplain_train_json: str = os.path.join(hatexplain_dir, "data", "hatexplain_train.json")

    olid_in: str = os.path.join(raw_dir, "OLID", "olid_annotated_subset.json")
    wiki_in: str = os.path.join(raw_dir, "Wikipedia", "wiki_annotated_subset.json")

    olid_cleaned: str = os.path.join(processed_dir, "olid_subset_cleaned.json")
    wiki_cleaned: str = os.path.join(processed_dir, "wiki_subset_cleaned.json")
    hatexplain_cleaned: str = os.path.join(processed_dir, "hatexplain_train_cleaned.json")

    train_jsonl: str = os.path.join(processed_dir, "train.jsonl")
    dev_jsonl: str = os.path.join(processed_dir, "dev.jsonl")
    test_jsonl: str = os.path.join(processed_dir, "test.jsonl")

PATHS = DataPaths()
