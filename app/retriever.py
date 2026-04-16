"""Persistent FAISS index and document store for ContextRAG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss

from app.embedder import EMBEDDING_DIMENSION, encode_text, encode_texts
from app.search import HybridSearcher, search_relevant_context


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
INDEX_PATH = DATA_DIR / "index.faiss"
DOCS_PATH = DATA_DIR / "docs.json"


def _ensure_data_dir() -> None:
	DATA_DIR.mkdir(parents=True, exist_ok=True)


def _new_index() -> faiss.IndexFlatL2:
	return faiss.IndexFlatL2(EMBEDDING_DIMENSION)


def _normalize_documents(raw_documents: Any) -> list[dict[str, Any]]:
	"""Support both legacy string docs.json files and the newer structured format."""
	if not isinstance(raw_documents, list):
		return []

	structured: list[dict[str, Any]] = []
	for index, item in enumerate(raw_documents):
		if isinstance(item, str):
			structured.append(
				{
					"doc_id": index,
					"chunk": item,
					"source": "legacy",
					"chunk_index": index,
				}
			)
		elif isinstance(item, dict):
			structured.append(
				{
					"doc_id": int(item.get("doc_id", index)),
					"chunk": str(item.get("chunk", item.get("text", ""))),
					"source": str(item.get("source", item.get("filename", ""))),
					"chunk_index": int(item.get("chunk_index", index)),
				}
			)
	return [doc for doc in structured if doc["chunk"]]


def _read_documents() -> list[dict[str, Any]]:
	if not DOCS_PATH.exists():
		return []

	try:
		raw_documents = json.loads(DOCS_PATH.read_text(encoding="utf-8"))
	except json.JSONDecodeError:
		return []
	return _normalize_documents(raw_documents)


def _write_documents(documents: list[dict[str, Any]]) -> None:
	DATA_DIR.mkdir(parents=True, exist_ok=True)
	DOCS_PATH.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_index() -> faiss.IndexFlatL2:
	if INDEX_PATH.exists():
		return faiss.read_index(str(INDEX_PATH))
	return _new_index()


class VectorStore:
	"""Disk-backed FAISS store that persists both vectors and chunk metadata."""

	def __init__(self, index_path: Path | str = INDEX_PATH, doc_path: Path | str = DOCS_PATH, dimension: int = EMBEDDING_DIMENSION) -> None:
		self.index_path = Path(index_path)
		self.doc_path = Path(doc_path)
		self.dimension = dimension
		self.index = _new_index()
		self.documents: list[dict[str, Any]] = []
		self.searcher: HybridSearcher | None = None

	def _rebuild_searcher(self) -> None:
		chunks = [document["chunk"] for document in self.documents]
		doc_ids = [str(document["doc_id"]) for document in self.documents]
		self.searcher = HybridSearcher(self.index, chunks=chunks, doc_ids=doc_ids, metadata=self.documents)

	def load(self) -> None:
		"""Load the current FAISS index and documents from disk."""
		if self.index_path.exists() and self.doc_path.exists():
			self.index = faiss.read_index(str(self.index_path))
			with self.doc_path.open("r", encoding="utf-8") as handle:
				raw_documents = json.load(handle)
			self.documents = _normalize_documents(raw_documents)
			if self.index.d != self.dimension:
				raise ValueError(f"FAISS dimension mismatch: expected {self.dimension}, got {self.index.d}.")
			if self.index.ntotal != len(self.documents):
				raise ValueError("FAISS index and docs.json are out of sync.")
			self._rebuild_searcher()
			return

		self.index = _new_index()
		self.documents = []
		self._rebuild_searcher()

	def save(self) -> None:
		"""Persist the FAISS index and docs.json to disk."""
		_ensure_data_dir()
		faiss.write_index(self.index, str(self.index_path))
		_write_documents(self.documents)

	def add_chunks(self, chunks: list[str], source: str) -> int:
		"""Add a new document's chunks to the persistent vector store."""
		if not chunks:
			raise ValueError("No chunks were generated from the uploaded file.")

		if self.index_path.exists() and self.doc_path.exists() and not self.documents:
			self.load()

		vectors = encode_texts(chunks)
		if vectors.size == 0:
			raise ValueError("Unable to generate embeddings for the uploaded document.")
		if vectors.shape[1] != self.dimension:
			raise ValueError(f"Embedding dimension mismatch: expected {self.dimension}, got {vectors.shape[1]}.")

		starting_id = len(self.documents)
		self.index.add(vectors)
		for chunk_index, chunk in enumerate(chunks):
			self.documents.append(
				{
					"doc_id": starting_id + chunk_index,
					"chunk": chunk,
					"source": source,
					"chunk_index": chunk_index,
				}
			)

		self._rebuild_searcher()
		self.save()
		return len(chunks)

	def retrieve(self, question: str, mode: str = "hybrid", top_k: int = 5, alpha: float = 0.7) -> list[dict[str, Any]]:
		"""Retrieve the most relevant chunks for a question."""
		if not self.searcher:
			self.load()
		if not self.searcher:
			return []

		query_vector = encode_text(question)
		return search_relevant_context(
			self.searcher,
			question=question,
			mode=mode,
			top_k=top_k,
			alpha=alpha,
			query_vector=query_vector,
		)


def save_index(chunks: list[str], source: str) -> int:
	"""Convenience wrapper used by the upload endpoint."""
	store = VectorStore()
	store.load()
	return store.add_chunks(chunks, source=source)


def retrieve_chunks(question: str, mode: str = "hybrid", top_k: int = 5, alpha: float = 0.7) -> list[dict[str, Any]]:
	"""Convenience wrapper for querying the persistent store."""
	store = VectorStore()
	store.load()
	return store.retrieve(question=question, mode=mode, top_k=top_k, alpha=alpha)
