"""In-memory query cache keyed by question and recent conversation context."""

from __future__ import annotations

import hashlib
import json
from typing import Any


class QueryCache:
	def __init__(self) -> None:
		self._cache: dict[str, dict[str, Any]] = {}

	@staticmethod
	def _normalize_history(history: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
		recent_history = (history or [])[-4:]
		return [
			{
				"role": message.get("role", ""),
				"content": message.get("content", ""),
			}
			for message in recent_history
		]

	def generate_key(self, question: str, history: list[dict[str, Any]] | None = None) -> str:
		payload = {
			"question": question.strip().lower(),
			"history": self._normalize_history(history),
		}
		serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
		return hashlib.md5(serialized.encode("utf-8")).hexdigest()

	@staticmethod
	def generate_session_key(session_id: str, question: str) -> str:
		payload = {
			"session_id": session_id.strip().lower(),
			"question": question.strip().lower(),
		}
		serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
		return hashlib.md5(serialized.encode("utf-8")).hexdigest()

	def get(
		self,
		question: str,
		history: list[dict[str, Any]] | None = None,
		session_id: str | None = None,
	) -> dict[str, Any] | None:
		primary_key = self.generate_key(question, history)
		cached_response = self._cache.get(primary_key)
		if cached_response is not None:
			return cached_response
		if session_id:
			return self._cache.get(self.generate_session_key(session_id, question))
		return None

	def set(
		self,
		question: str,
		history: list[dict[str, Any]] | None,
		payload: dict[str, Any],
		session_id: str | None = None,
	) -> None:
		self._cache[self.generate_key(question, history)] = payload
		if session_id:
			self._cache[self.generate_session_key(session_id, question)] = payload

	def clear(self) -> None:
		self._cache.clear()


query_cache = QueryCache()


def get_cached_response(
	question: str,
	history: list[dict[str, Any]] | None = None,
	session_id: str | None = None,
) -> dict[str, Any] | None:
	return query_cache.get(question, history, session_id=session_id)


def set_cached_response(
	question: str,
	history: list[dict[str, Any]] | None,
	payload: dict[str, Any],
	session_id: str | None = None,
) -> None:
	query_cache.set(question, history, payload, session_id=session_id)


def clear_cache() -> None:
	query_cache.clear()
