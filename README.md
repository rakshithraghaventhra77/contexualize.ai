ContextRAG
==========

Production-ready Retrieval-Augmented Generation app built with FastAPI, Streamlit, FAISS, BM25, and Google Gemini.

Run locally
-----------

1. Create and activate a virtual environment.
2. Install dependencies: `python -m pip install -r requirements.txt`
3. Add `GEMINI_API_KEY=...` to `.env`
4. Start the API: `python -m uvicorn app.main:app --reload --port 8000`
5. Start the UI: `streamlit run streamlit_app.py`

API endpoints
-------------

- `GET /health`
- `POST /upload`
- `POST /query`
