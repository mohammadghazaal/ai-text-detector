"""Dataset download and tokenization."""
import glob
import os

import pandas as pd
from datasets import Dataset


def load_data(repo_url: str) -> pd.DataFrame:
    if not os.path.isdir("./Gpt-vs-Human-Text-Classification"):
        os.system(f"git clone {repo_url} 2>/dev/null || true")
    csv_files = glob.glob("./Gpt-vs-Human-Text-Classification/**/*.csv", recursive=True)
    if not csv_files:
        raise FileNotFoundError("Dataset CSV not found after clone.")
    df = pd.read_csv(csv_files[0])
    text_col = next(c for c in df.columns if c.lower() in ["data", "text", "content", "sentence"])
    label_col = next(c for c in df.columns if c.lower() in ["labels", "label", "target", "class"])
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"}).dropna()
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def tokenize_df(df: pd.DataFrame, tokenizer, max_length: int) -> Dataset:
    ds = Dataset.from_pandas(df[["text", "label"]].reset_index(drop=True))
    return ds.map(
        lambda ex: tokenizer(ex["text"], padding="max_length", truncation=True, max_length=max_length),
        batched=True, remove_columns=["text"],
    )
