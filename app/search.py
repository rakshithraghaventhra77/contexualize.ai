"""Hybrid search helpers that combine FAISS semantic search with BM25 keyword scoring."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
	"""Lightweight tokenization for keyword search."""
	return re.findall(r"[A-Za-z0-9']+", text.lower())


def _min_max_normalize(values: list[float]) -> list[float]:
	if not values:
		return []
	min_value = min(values)
	max_value = max(values)
	if max_value - min_value == 0:
		if max_value == 0:
			return [0.0 for _ in values]
		return [1.0 for _ in values]
	return [(value - min_value) / (max_value - min_value) for value in values]


class HybridSearcher:
	"""Search documents using semantic FAISS, BM25 keyword, or weighted hybrid ranking."""

	def __init__(self, faiss_index: Any, chunks: list[str], doc_ids: list[str], metadata: list[dict[str, Any]] | None = None):
		self.faiss_index = faiss_index
		self.chunks = chunks
		self.doc_ids = doc_ids
		self.metadata = metadata or [{} for _ in chunks]
		self._bm25 = BM25Okapi([_tokenize(chunk) for chunk in chunks]) if chunks else None

	def _semantic_lookup(self, query_vector: np.ndarray, top_k: int) -> list[dict[str, Any]]:
		if self.faiss_index.ntotal == 0 or not self.chunks:
			return []

		query_vector = np.asarray(query_vector, dtype=np.float32)
		if query_vector.ndim == 1:
			query_vector = np.expand_dims(query_vector, axis=0)

		top_k = min(top_k, len(self.chunks))
		distances, indices = self.faiss_index.search(query_vector, top_k)

		semantic_scores: list[float] = []
		valid_rows: list[dict[str, Any]] = []
		for distance, index in zip(distances[0].tolist(), indices[0].tolist()):
			if index == -1 or index >= len(self.chunks):
				continue
			similarity = 1.0 / (1.0 + float(distance))
			semantic_scores.append(similarity)
			valid_rows.append({
				"chunk": self.chunks[index],
				"doc_id": self.doc_ids[index],
				"source": self.metadata[index].get("source", ""),
			})

		normalized = _min_max_normalize(semantic_scores)
		for row, score in zip(valid_rows, normalized):
			row["score"] = score
		return valid_rows

	def semantic_search(self, query_vector: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
		results = self._semantic_lookup(query_vector, top_k)
		for rank, result in enumerate(results, start=1):
			result["rank"] = rank
		return results

	def keyword_search(self, query_text: str, top_k: int = 5) -> list[dict[str, Any]]:
		if not self._bm25 or not self.chunks:
			return []

		query_tokens = _tokenize(query_text)
		raw_scores = self._bm25.get_scores(query_tokens).tolist()
		indices = np.argsort(raw_scores)[::-1][: min(top_k, len(self.chunks))]
		selected_scores = [float(raw_scores[index]) for index in indices]
		normalized_scores = _min_max_normalize(selected_scores)

		results: list[dict[str, Any]] = []
		for rank, (index, score) in enumerate(zip(indices.tolist(), normalized_scores), start=1):
			results.append(
				{
					"chunk": self.chunks[index],
					"doc_id": self.doc_ids[index],
					"source": self.metadata[index].get("source", ""),
					"score": score,
					"rank": rank,
				}
			)
		return results

	def hybrid_search(self, query_text: str, query_vector: np.ndarray, top_k: int = 5, alpha: float = 0.7) -> list[dict[str, Any]]:
		semantic_results = self._semantic_lookup(query_vector, top_k=max(top_k * 4, 20))
		keyword_results = self.keyword_search(query_text, top_k=max(top_k * 4, 20))

		combined: dict[str, dict[str, Any]] = {}
		for result in semantic_results:
			key = str(result["doc_id"])
			combined[key] = {
				"chunk": result["chunk"],
				"doc_id": result["doc_id"],
				"source": result.get("source", ""),
				"semantic": float(result["score"]),
				"keyword": 0.0,
			}

		for result in keyword_results:
			key = str(result["doc_id"])
			entry = combined.setdefault(
				key,
				{
					"chunk": result["chunk"],
					"doc_id": result["doc_id"],
					"source": result.get("source", ""),
					"semantic": 0.0,
					"keyword": 0.0,
				},
			)
			entry["keyword"] = float(result["score"])

		final_results: list[dict[str, Any]] = []
		for entry in combined.values():
			semantic_score = float(entry["semantic"])
			keyword_score = float(entry["keyword"])
			combined_score = (alpha * semantic_score) + ((1.0 - alpha) * keyword_score)
			final_results.append(
				{
					"chunk": entry["chunk"],
					"doc_id": entry["doc_id"],
					"source": entry.get("source", ""),
					"score": combined_score,
					"breakdown": {
						"semantic": round(semantic_score, 4),
						"keyword": round(keyword_score, 4),
						"combined": round(combined_score, 4),
					},
				}
			)

		final_results.sort(key=lambda item: item["score"], reverse=True)
		return final_results[:top_k]


def search_relevant_context(searcher: HybridSearcher, question: str, mode: str = "hybrid", top_k: int = 5, alpha: float = 0.7, query_vector: np.ndarray | None = None) -> list[dict[str, Any]]:
	"""Convenience wrapper that dispatches to the requested retrieval mode."""
	if mode == "keyword":
		return searcher.keyword_search(question, top_k=top_k)
	if mode == "semantic":
		if query_vector is None:
			raise ValueError("query_vector is required for semantic search.")
		return searcher.semantic_search(query_vector, top_k=top_k)
	if query_vector is None:
		raise ValueError("query_vector is required for hybrid search.")
	return searcher.hybrid_search(question, query_vector, top_k=top_k, alpha=alpha)
