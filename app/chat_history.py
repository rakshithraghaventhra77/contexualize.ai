"""Persistent conversational memory stored as JSON on disk."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
HISTORY_FILE = DATA_DIR / "chat_history.json"


def _load_history() -> dict[str, list[dict[str, Any]]]:
	if not HISTORY_FILE.exists():
		return {}

	try:
		payload = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
	except json.JSONDecodeError:
		return {}

	if not isinstance(payload, dict):
		return {}

	cleaned: dict[str, list[dict[str, Any]]] = {}
	for session_id, messages in payload.items():
		if isinstance(messages, list):
			cleaned[session_id] = [message for message in messages if isinstance(message, dict)]
	return cleaned


def _save_history(history: dict[str, list[dict[str, Any]]]) -> None:
	DATA_DIR.mkdir(parents=True, exist_ok=True)
	HISTORY_FILE.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def store_turn(session_id: str, question: str, answer: str, sources: list[dict[str, Any]]) -> None:
	history = _load_history()
	session_history = history.setdefault(session_id, [])
	session_history.append({"role": "user", "content": question})
	session_history.append({"role": "assistant", "content": answer, "sources": sources})
	_save_history(history)


def get_recent_turns(session_id: str, n: int = 4) -> list[dict[str, Any]]:
	history = _load_history()
	session_history = history.get(session_id, [])
	# n turns = n user/assistant pairs = 2n messages.
	message_count = max(0, n) * 2
	return session_history[-message_count:] if message_count else []


def clear_memory(session_id: str) -> None:
	history = _load_history()
	if session_id in history:
		del history[session_id]
		_save_history(history)
