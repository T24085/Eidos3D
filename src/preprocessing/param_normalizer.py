"""Shared parameter vector normalization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.schemas.metadata_schema import NormalizationArtifact
from src.utils.file_utils import write_json


@dataclass
class ParamNormalizer:
    minimums: np.ndarray | None = None
    maximums: np.ndarray | None = None
    method: str = "minmax"

    def fit(self, values: np.ndarray) -> "ParamNormalizer":
        self.minimums = values.min(axis=0)
        self.maximums = values.max(axis=0)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.minimums is None or self.maximums is None:
            raise RuntimeError("Normalizer must be fit before transform")
        scale = np.where((self.maximums - self.minimums) == 0.0, 1.0, self.maximums - self.minimums)
        return (values - self.minimums) / scale

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        if self.minimums is None or self.maximums is None:
            raise RuntimeError("Normalizer must be fit before inverse_transform")
        scale = np.where((self.maximums - self.minimums) == 0.0, 1.0, self.maximums - self.minimums)
        return values * scale + self.minimums

    def to_artifact(self, param_order: list[str]) -> NormalizationArtifact:
        if self.minimums is None or self.maximums is None:
            raise RuntimeError("Normalizer must be fit before serialization")
        return NormalizationArtifact(
            method=self.method,
            param_order=param_order,
            minimums=self.minimums.tolist(),
            maximums=self.maximums.tolist(),
        )

    @classmethod
    def from_artifact(cls, artifact: dict) -> "ParamNormalizer":
        instance = cls(method=artifact.get("method", "minmax"))
        instance.minimums = np.asarray(artifact["minimums"], dtype=float)
        instance.maximums = np.asarray(artifact["maximums"], dtype=float)
        return instance

    def save(self, path: str | Path, param_order: list[str]) -> None:
        artifact = self.to_artifact(param_order)
        write_json(path, artifact.model_dump())
