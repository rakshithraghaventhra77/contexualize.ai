"""FastAPI backend for the ContextRAG retrieval-augmented generation system."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from app.cache import clear_cache, get_cached_response, set_cached_response
from app.chat_history import get_recent_turns, store_turn
from app.chunker import process_document
from app.embedder import EMBEDDING_DIMENSION
from app.retriever import VectorStore


load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

vector_store = VectorStore()
llm: ChatGoogleGenerativeAI | None = None


class QueryRequest(BaseModel):
	question: str = Field(..., min_length=1, description="User question to answer from the indexed documents.")
	session_id: str = Field(..., min_length=1, description="Conversation/session identifier.")
	mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"


def _get_llm() -> ChatGoogleGenerativeAI:
	"""Initialize Gemini only once per process."""
	global llm
	api_key = os.getenv("GEMINI_API_KEY", "").strip()
	if not api_key:
		raise HTTPException(status_code=500, detail="GEMINI_API_KEY is missing from the environment.")

	if llm is None:
		llm = ChatGoogleGenerativeAI(
			model=DEFAULT_MODEL,
			google_api_key=api_key,
			temperature=0.0,
		)
	return llm


def _message_text(response: object) -> str:
	content = getattr(response, "content", "")
	if isinstance(content, str):
		return content.strip()
	return str(content).strip()


def _format_history(history: list[dict]) -> str:
	if not history:
		return ""

	lines = ["Conversation history:"]
	for message in history:
		role = message.get("role", "user").capitalize()
		content = message.get("content", "")
		lines.append(f"{role}: {content}")
	return "\n".join(lines)


def _format_sources(sources: list[dict]) -> str:
	if not sources:
		return "No retrieved context was available."

	parts: list[str] = []
	for index, source in enumerate(sources, start=1):
		parts.append(f"[{index}] {source.get('chunk', '')}")
	return "\n\n".join(parts)


def _build_prompt(question: str, history: list[dict], sources: list[dict]) -> str:
	history_block = _format_history(history)
	context_block = _format_sources(sources)
	return (
		"You are a strict Retrieval-Augmented Generation assistant.\n"
		"Rules:\n"
		"- Use only the provided context.\n"
		"- Do not hallucinate or use outside knowledge.\n"
		"- If the answer is missing, respond exactly with: Not found in context\n"
		"- Keep the answer concise and grounded.\n\n"
		f"{history_block}\n\n"
		f"Retrieved context:\n{context_block}\n\n"
		f"Question: {question}\n"
		"Answer:"
	)


def _fallback_answer(sources: list[dict]) -> str:
	if not sources:
		return "Not found in context"
	return sources[0].get("chunk", "Not found in context")[:600]


app = FastAPI(title="contexualize.ai API")

app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)


@app.on_event("startup")
def startup_event() -> None:
	"""Load any previously persisted vector store into memory."""
	vector_store.load()


@app.get("/")
def root() -> dict[str, str]:
	return {"message": "contexualize.ai API is running"}


@app.get("/health")
def health() -> dict[str, str]:
	return {"status": "ok"}


@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> dict[str, object]:
	"""Accept a PDF/TXT, chunk it, embed it, persist it, and clear the query cache."""
	filename = file.filename or "uploaded.txt"
	suffix = Path(filename).suffix.lower()
	if suffix not in {".pdf", ".txt"}:
		raise HTTPException(status_code=400, detail="Only PDF and TXT files are supported.")

	UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
	raw_bytes = await file.read()
	if not raw_bytes:
		raise HTTPException(status_code=400, detail="Uploaded file is empty.")

	temp_path = UPLOADS_DIR / f"{uuid4().hex}{suffix}"
	temp_path.write_bytes(raw_bytes)

	chunks = process_document(raw_bytes, filename)
	if not chunks:
		raise HTTPException(status_code=400, detail="No readable text found in document.")

	indexed = vector_store.add_chunks(chunks, source=filename)
	clear_cache()

	return {
		"message": "Document processed successfully",
		"chunks_indexed": indexed,
		"embedding_dimension": EMBEDDING_DIMENSION,
	}


@app.post("/query")
def query(payload: QueryRequest) -> dict[str, object]:
	"""Retrieve relevant chunks, call Gemini, save memory, and cache the response."""
	question = payload.question.strip()
	if not question:
		raise HTTPException(status_code=400, detail="Query cannot be empty.")

	if not vector_store.documents:
		raise HTTPException(status_code=400, detail="No documents uploaded yet.")

	history = get_recent_turns(payload.session_id, n=4)
	cached_response = get_cached_response(question, history, session_id=payload.session_id)
	if cached_response is not None:
		return {**cached_response, "cached": True}

	try:
		retrieved_sources = vector_store.retrieve(question, mode=payload.mode, top_k=5, alpha=0.7)
	except (FileNotFoundError, ValueError) as exc:
		raise HTTPException(status_code=400, detail=str(exc)) from exc

	if not retrieved_sources:
		response = {
			"answer": "Not found in context",
			"sources": [],
		}
		set_cached_response(question, history, response, session_id=payload.session_id)
		store_turn(payload.session_id, question, response["answer"], response["sources"])
		return response

	prompt = _build_prompt(question, history, retrieved_sources)
	answer = ""
	warning: str | None = None

	try:
		model = _get_llm()
		result = model.invoke(prompt)
		answer = _message_text(result)
		if not answer:
			answer = "Not found in context"
	except HTTPException:
		raise
	except Exception as exc:
		answer = _fallback_answer(retrieved_sources)
		warning = f"Gemini unavailable ({type(exc).__name__}). Returned context-only fallback."

	response = {
		"answer": answer,
		"sources": retrieved_sources,
	}
	if warning is not None:
		response["warning"] = warning

	set_cached_response(question, history, response, session_id=payload.session_id)
	store_turn(payload.session_id, question, answer, retrieved_sources)
	return response
