import re, unicodedata, json
from pathlib import Path
import pandas as pd
import emoji

USER_RE = re.compile(r"@\w+")
URL_RE  = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE= re.compile(r"[\w\.-]+@[\w\.-]+\.\w+")
WS_RE   = re.compile(r"\s+")

def clean_text(x: str) -> str:
    if not isinstance(x, str): return ""
    x = unicodedata.normalize("NFKC", x)
    x = USER_RE.sub("@USER", x)
    x = EMAIL_RE.sub("<EMAIL>", x)
    x = URL_RE.sub("<URL>", x)
    x = emoji.demojize(x, language="en")
    x = WS_RE.sub(" ", x).strip()
    return x

def ensure_dir(p: str | Path):
    Path(p).mkdir(parents=True, exist_ok=True)

def standardize_cols(df: pd.DataFrame, source: str) -> pd.DataFrame:
    out = df.copy()
    out["text"] = out["text"].astype(str)
    out["label_str"] = out["label_str"].astype(str)
    out["abusive"] = out["abusive"].astype(int)
    out["source"] = source
    return out[["text","label_str","abusive","source"]]
