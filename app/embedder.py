"""Singleton embedding model loader used across upload and retrieval flows."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
	"""Load the MiniLM model once per process."""
	return SentenceTransformer(MODEL_NAME)


def encode_text(text: str) -> np.ndarray:
	"""Encode one string into a normalized 384-dimensional vector."""
	return encode_texts([text])[0]


def encode_texts(texts: list[str]) -> np.ndarray:
	"""Encode many strings into a float32 matrix for FAISS."""
	if not texts:
		return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)

	embeddings = get_model().encode(
		texts,
		convert_to_numpy=True,
		normalize_embeddings=True,
	)
	return np.asarray(embeddings, dtype=np.float32)
