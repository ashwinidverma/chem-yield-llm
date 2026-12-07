import numpy as np
import pandas as pd
import pytest

from chem_yield.data import encode, load_or_create_split, make_prompt, make_target, random_split_mask

ROW = {"Ligand": "L", "Additive": "A", "Base": "B", "Aryl halide": "X", "Output": 70.4}


def test_split_is_reproducible():
    assert np.array_equal(random_split_mask(100, 0.1, 42), random_split_mask(100, 0.1, 42))


def test_split_size():
    assert random_split_mask(3955, 0.1, 42).sum() == 395


def test_saved_split_reused(tmp_path):
    p = tmp_path / "split.csv"
    first = load_or_create_split(50, p)
    assert np.array_equal(first, load_or_create_split(50, p))
    with pytest.raises(ValueError):
        load_or_create_split(60, p)


def test_prompt_and_target():
    assert make_prompt(ROW).endswith("Yield:")
    assert make_target(ROW) == " 70"


class CharTokenizer:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_encode_masks_prompt():
    out = encode(ROW, CharTokenizer())
    n_prompt = len(make_prompt(ROW))
    assert out["labels"][:n_prompt] == [-100] * n_prompt
    assert out["labels"][n_prompt:] == [ord(c) for c in " 70"] + [0]
    assert len(out["input_ids"]) == len(out["labels"]) == len(out["attention_mask"])
