"""Dataset splitting helpers."""

from __future__ import annotations

from sklearn.model_selection import train_test_split


def split_indices(indices: list[int], train_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    train_indices, val_indices = train_test_split(
        indices,
        train_size=train_fraction,
        random_state=seed,
        shuffle=True,
    )
    return list(train_indices), list(val_indices)
