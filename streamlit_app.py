"""Streamlit front end for ContextRAG / contexualize.ai."""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st


API_URL = os.getenv("CONTEXTRAG_API_URL", "http://localhost:8000")
DEFAULT_SESSION_ID = "default_user_session"


def _display_sources(sources: list[dict[str, Any]]) -> None:
	if not sources:
		return

	with st.expander("View sources", expanded=False):
		for index, source in enumerate(sources, start=1):
			st.markdown(f"**Source {index}:**")
			st.write(source.get("chunk", ""))
			breakdown = source.get("breakdown") or {}
			if breakdown:
				st.caption(
					"Semantic: {semantic} | Keyword: {keyword} | Combined: {combined}".format(
						semantic=breakdown.get("semantic", 0),
						keyword=breakdown.get("keyword", 0),
						combined=breakdown.get("combined", 0),
					)
				)
			elif source.get("score") is not None:
				st.caption(f"Score: {source.get('score')}")
			st.divider()


def _process_upload(uploaded_file: Any) -> None:
	if uploaded_file is None:
		st.warning("Please upload a PDF or TXT file first.")
		return

	files = {
		"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "application/octet-stream"),
	}
	response = requests.post(f"{API_URL}/upload", files=files, timeout=240)
	if response.status_code != 200:
		st.error(response.json().get("detail", "Upload failed."))
		return

	data = response.json()
	st.success(f"{data['message']} ({data['chunks_indexed']} chunks indexed)")


def _query_backend(question: str, session_id: str, mode: str) -> dict[str, Any]:
	payload = {
		"question": question,
		"session_id": session_id,
		"mode": mode,
	}
	response = requests.post(f"{API_URL}/query", json=payload, timeout=300)
	if response.status_code != 200:
		raise RuntimeError(response.json().get("detail", "Query failed."))
	return response.json()


def main() -> None:
	st.set_page_config(page_title="ContextRAG", page_icon="🧱", layout="wide")
	st.title("ContextRAG")
	st.caption("FastAPI + Streamlit + Gemini + FAISS + BM25")

	if "messages" not in st.session_state:
		st.session_state.messages = []

	with st.sidebar:
		st.header("Document Upload")
		uploaded_file = st.file_uploader("Upload a PDF or TXT file", type=["pdf", "txt"])
		if st.button("Process Document", use_container_width=True):
			try:
				_process_upload(uploaded_file)
			except Exception as exc:
				st.error(str(exc))

		st.divider()
		st.header("Search Mode")
		mode = st.radio("Mode", ["hybrid", "semantic", "keyword"], horizontal=True)

		st.divider()
		st.header("Session")
		session_id = st.text_input("Session ID", value=DEFAULT_SESSION_ID)

	for message in st.session_state.messages:
		with st.chat_message(message["role"]):
			st.markdown(message["content"])
			_display_sources(message.get("sources", []))

	question = st.chat_input("Ask a question about your uploaded documents...")
	if not question:
		return

	st.session_state.messages.append({"role": "user", "content": question})
	with st.chat_message("user"):
		st.markdown(question)

	with st.chat_message("assistant"):
		with st.spinner("Searching and generating an answer..."):
			try:
				data = _query_backend(question, session_id=session_id, mode=mode)
			except Exception as exc:
				st.error(str(exc))
				return

			answer = data.get("answer", "No answer returned.")
			st.markdown(answer)
			if data.get("cached"):
				st.caption("Cache hit")
			if data.get("warning"):
				st.warning(data["warning"])
			_display_sources(data.get("sources", []))
			st.session_state.messages.append({
				"role": "assistant",
				"content": answer,
				"sources": data.get("sources", []),
			})


if __name__ == "__main__":
	main()
