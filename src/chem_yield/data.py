"""Data loading, fixed splits and prompt formatting for the Buchwald-Hartwig dataset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["Ligand", "Additive", "Base", "Aryl halide"]
TARGET = "Output"  # yield in %


def load_bh(path: str | Path, sheet: int | str = 0) -> pd.DataFrame:
    """Load the Ahneman et al. (2018) Buchwald-Hartwig HTE data (3,955 reactions)."""
    df = pd.read_excel(path, sheet_name=sheet)
    missing = set(COLUMNS + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df


def random_split_mask(n: int, test_fraction: float = 0.1, seed: int = 42) -> np.ndarray:
    """Boolean mask, True = test. Same seed gives the same split on every machine."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(n, dtype=bool)
    mask[rng.permutation(n)[: int(test_fraction * n)]] = True
    return mask


def load_or_create_split(n: int, path: str | Path, test_fraction: float = 0.1, seed: int = 42) -> np.ndarray:
    """Reuse a saved split so every experiment is evaluated on identical test reactions."""
    path = Path(path)
    if path.exists():
        mask = pd.read_csv(path)["is_test"].to_numpy(dtype=bool)
        if len(mask) != n:
            raise ValueError(f"Saved split has {len(mask)} rows, dataset has {n}")
        return mask
    mask = random_split_mask(n, test_fraction, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"is_test": mask}).to_csv(path, index=False)
    return mask


def make_prompt(row: pd.Series | dict) -> str:
    """Text prompt for the LLM; the model completes it with the yield."""
    return (
        f"Ligand: {row['Ligand']}\nAdditive: {row['Additive']}\n"
        f"Base: {row['Base']}\nAryl halide: {row['Aryl halide']}\nYield:"
    )


def make_target(row: pd.Series | dict) -> str:
    return f" {round(row[TARGET])}"


def encode(row, tokenizer, max_len: int = 384) -> dict:
    """Tokenise prompt + target; prompt tokens get label -100 so loss is only on the yield."""
    p = tokenizer(make_prompt(row), add_special_tokens=False)["input_ids"]
    a = tokenizer(make_target(row), add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    ids = (p + a)[:max_len]
    labels = ([-100] * len(p) + a)[:max_len]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}
