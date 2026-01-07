from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

COLUMNS = [
    "specific_dialogue_content",
    "interaction_strategy",
    "call_type",
    "is_fraud",
    "fraud_type",
]


def _parse_bool(value: object) -> int:
    if isinstance(value, bool):
        return int(value)
    if value is None:
        return 0
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return 1
    return 0


def normalize_dialogue(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\*+", "", text)
    text = re.sub(r"(?m)^\s*音频内容：\s*$", "", text)
    text = re.sub(r"(?m)^\s*(left|right):\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8", engine="python")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df[COLUMNS].copy()
    df["text"] = df["specific_dialogue_content"].map(normalize_dialogue)
    df["label"] = df["is_fraud"].map(_parse_bool).astype(int)
    return df


def sample_df(df: pd.DataFrame, limit: int | None, seed: int = 7) -> pd.DataFrame:
    if limit is None or limit <= 0 or limit >= len(df):
        return df
    return df.sample(limit, random_state=seed).reset_index(drop=True)


def build_texts(df: pd.DataFrame) -> Iterable[str]:
    return df["text"].fillna("").astype(str).tolist()
