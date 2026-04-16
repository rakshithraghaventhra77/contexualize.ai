"""PDF/TXT extraction and chunking utilities used by the upload pipeline."""

from __future__ import annotations

import io
from pathlib import Path

import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter


def extract_text_from_txt(file_content: bytes) -> str:
	"""Decode TXT bytes using UTF-8 and ignore malformed characters."""
	return file_content.decode("utf-8", errors="ignore").strip()


def extract_text_from_pdf(file_content: bytes) -> str:
	"""Extract text from every PDF page using pdfplumber."""
	pages: list[str] = []
	with pdfplumber.open(io.BytesIO(file_content)) as pdf:
		for page in pdf.pages:
			page_text = page.extract_text() or ""
			if page_text.strip():
				pages.append(page_text)
	return "\n".join(pages).strip()


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
	"""Split text into overlapping chunks using LangChain's recursive splitter."""
	splitter = RecursiveCharacterTextSplitter(
		chunk_size=chunk_size,
		chunk_overlap=chunk_overlap,
		length_function=len,
		separators=["\n\n", "\n", " ", ""],
	)
	return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]


def process_document(file_content: bytes, filename: str) -> list[str]:
	"""Extract the supported file type and convert it into indexed chunks."""
	suffix = Path(filename).suffix.lower()
	if suffix == ".pdf":
		text = extract_text_from_pdf(file_content)
	elif suffix == ".txt":
		text = extract_text_from_txt(file_content)
	else:
		raise ValueError("Unsupported file format. Please upload a PDF or TXT file.")

	if not text:
		return []
	return chunk_text(text)
