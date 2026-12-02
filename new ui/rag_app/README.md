# RAG Document Q&A Assistant (`rag_app`)

## Architecture

- **Backend (`backend/main.py`, `backend/schemas.py`)**: FastAPI service exposing ingestion, document management, stats, and Q&A endpoints.
- **RAG Pipeline (`rag_pipeline.py`)**:
  1. `document_loader.py` — Extracts text from `.pdf`, `.txt`, `.md`, and `.docx` files.
  2. `text_processor.py` — Normalizes extracted text.
  3. `chunker.py` — Paragraph/sentence-aware chunking with overlap and metadata.
  4. `embeddings.py` — Unit-normalized `sentence-transformers` embeddings.
  5. `vector_store.py` — FAISS `IndexFlatIP` cosine similarity store.
  6. `retriever.py` — Query embedding + similarity retrieval + trace metadata.
  7. `context_builder.py` — Builds bounded, source-tagged prompt context.
  8. `llm.py` — Supports **OpenRouter**, **Anthropic Claude**, and local **Ollama**.
- **Frontend (`app.py`, `pipeline_client.py`)**: Streamlit UI communicating with the FastAPI backend.

## Running Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your API key if using a cloud provider.
3. Start the FastAPI backend:
   ```bash
   python -m uvicorn backend.main:app --port 8000
   ```
4. Start the Streamlit UI in a second terminal:
   ```bash
   streamlit run app.py
   ```
