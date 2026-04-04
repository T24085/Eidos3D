"""Simple tokenizer and text encoder for prompts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


TOKEN_PATTERN = re.compile(r"[a-zA-Z_]+")
LEXICAL_FEATURE_TOKENS = [
    "short",
    "tall",
    "wide",
    "narrow",
    "small",
    "large",
    "thin",
    "thick",
    "cube",
    "rectangular",
    "prism",
    "block",
    "box",
    "cylinder",
    "cone",
    "sphere",
    "ball",
    "torus",
    "ring",
    "pyramid",
    "wedge",
    "ramp",
    "left",
    "right",
    "front",
    "back",
    "rear",
    "center",
    "centered",
    "positioned",
    "placed",
    "offset",
    "shifted",
    "pair",
    "twin",
    "bridge",
    "beam",
]


@dataclass
class VocabularyEncoder:
    token_to_id: dict[str, int] = field(default_factory=lambda: {"<pad>": 0, "<unk>": 1})
    id_to_token: dict[int, str] = field(default_factory=lambda: {0: "<pad>", 1: "<unk>"})

    def fit(self, texts: list[str]) -> "VocabularyEncoder":
        for text in texts:
            for token in self.tokenize(text):
                if token not in self.token_to_id:
                    index = len(self.token_to_id)
                    self.token_to_id[token] = index
                    self.id_to_token[index] = token
        return self

    def tokenize(self, text: str) -> list[str]:
        return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]

    def encode(self, text: str, max_length: int) -> list[int]:
        tokens = self.tokenize(text)
        encoded = [self.token_to_id.get(token, self.token_to_id["<unk>"]) for token in tokens[:max_length]]
        padded = encoded + [self.token_to_id["<pad>"]] * max(0, max_length - len(encoded))
        return padded[:max_length]

    def encode_lexical_features(self, text: str) -> list[float]:
        token_set = set(self.tokenize(text))
        return [1.0 if token in token_set else 0.0 for token in LEXICAL_FEATURE_TOKENS]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.id_to_token.get(index, "<unk>") for index in ids]

    def to_dict(self) -> dict:
        return {"token_to_id": self.token_to_id, "lexical_feature_tokens": LEXICAL_FEATURE_TOKENS}

    @classmethod
    def from_dict(cls, payload: dict) -> "VocabularyEncoder":
        token_to_id = {str(key): int(value) for key, value in payload["token_to_id"].items()}
        id_to_token = {value: key for key, value in token_to_id.items()}
        return cls(token_to_id=token_to_id, id_to_token=id_to_token)
