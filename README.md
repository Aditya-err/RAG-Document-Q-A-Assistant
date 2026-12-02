# RAG Document Q&A Assistant (Document Intelligence)

A full-stack **Retrieval-Augmented Generation (RAG)** application built with **FastAPI**, **FAISS**, **SentenceTransformers**, and **Streamlit**. Upload your own documents, ask questions in natural language, and receive grounded answers with page-level source citations and an interactive **Developer Mode (RAG Trace)** inspector.

---

## Features

* **Multi-Format Document Ingestion**: Supports `.pdf`, `.docx`, `.txt`, and `.md` files (including `+` attachment uploads directly from the chat bar).
* **Persistent Vector Store**: Uses `FAISS` (`IndexFlatIP`) with atomic disk persistence (`vector_store_data/`), surviving backend restarts without losing indexed documents.
* **Smart Document Replacement & Safe Re-Indexing**: Re-uploading a file with the same name replaces its old chunks cleanly without duplicates; `POST /api/reindex` safely rebuilds chunks when `Chunk Size` or `Chunk Overlap` changes.
* **Flexible LLM Providers**:
  * **OpenRouter** (cloud models such as Llama 3.1, Gemini, GPT)
  * **Anthropic Claude** (cloud models via `anthropic` SDK)
  * **Ollama** (100% local, private inference)
* **Per-Request Parameter Tuning**: Adjust `Top-K` (`1–30`), `Similarity Threshold`, `Temperature`, `Chunk Size`, and `Chunk Overlap` from Settings.
* **Developer Mode (RAG Trace)**: Inspect real millisecond timings (embedding, retrieval, context building, LLM generation), retrieved chunks with cosine similarity scores, and the exact context sent to the LLM.
* **Modern Light & Dark UI**: Includes Claude-inspired warm Light Mode and Dark Mode persisted without resetting chat history, plus Like, Dislike, Copy, and Regenerate actions.

---

## System Architecture

![Document Intelligence — System Architecture](docs/diagrams/document-intelligence-system.webp)

> **Interactive Architecture Diagrams (Archify):**
> * [System Architecture](docs/diagrams/system-architecture.html) — Frontend, FastAPI, FAISS, and Multi-Provider LLM routing
> * [Document Ingestion & Re-Indexing Flow](docs/diagrams/ingestion-dataflow.html) — Upload, parsing, chunking, embedding, and atomic disk persistence
> * [Q&A & RAG Trace Sequence](docs/diagrams/qa-sequence.html) — Request lifecycle, follow-up enrichment, context building, and trace metrics

---

## RAG Pipeline Workflow

### A. Document Ingestion Flow

```mermaid
flowchart TD
    A["Upload Document (.pdf, .docx, .txt, .md)"] --> B["Document Loading (document_loader.py)"]
    B --> C["Text Extraction & Cleaning (text_processor.py)"]
    C --> D["Text Chunking in Characters (chunker.py)"]
    D --> E["Embedding Generation (all-MiniLM-L6-v2, L2 Normalized)"]
    E --> F["FAISS Vector Store (IndexFlatIP)"]
    F --> G["Persistent Disk Storage (index.faiss + chunks.pkl + sources/)"]
```

### B. Question Answering Flow

```mermaid
flowchart TD
    A["User Question"] --> B["Follow-Up Enrichment & Question Embedding"]
    B --> C["FAISS Similarity Search (Top-K & Threshold)"]
    C --> D["Relevant Chunks Retrieval"]
    D --> E["Context Builder (Source-Tagged Prompt) + Question"]
    E --> F["Selected LLM Provider (OpenRouter / Claude / Ollama)"]
    F --> G["Generated Grounded Answer + Sources + RAG Trace"]
```

---

## Technology Stack

* **Backend API**: FastAPI, Uvicorn, Pydantic
* **Frontend UI**: Streamlit
* **Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim unit-normalized vectors)
* **Vector Database**: `faiss-cpu` (`IndexFlatIP` for cosine similarity)
* **Document Parsers**: `pypdf` (PDF), `python-docx` (Word), built-in UTF-8 decoding (TXT/MD)
* **Testing**: `pytest`, FastAPI `TestClient`, Streamlit `AppTest`

---

## Installation & Setup (Windows)

### Prerequisites
* **Python 3.10+** (tested on Python 3.13)
* *(Optional)* **Ollama** installed locally if you want offline models
* *(Optional)* **OpenRouter** or **Anthropic** API key for cloud models

### 1. Install Dependencies

```powershell
git clone https://github.com/Aditya-err/RAG-Document-Q-A-Assistant.git
cd "RAG-Document-Q-A-Assistant\RAG_app"

# Create and activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Environment Configuration

Copy `.env.example` to `.env` inside `RAG_app/` and add your key(s) if using cloud providers:

```powershell
copy .env.example .env
```

```env
# OpenRouter (default cloud provider)
OPENROUTER_API_KEY=your_openrouter_api_key_here

# Optional: Anthropic Claude (when llm_provider="claude")
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

*(Never commit `.env` to Git; it is excluded in `.gitignore`.)*

### 3. Run the Application

Open **two terminals** in `RAG_app`:

1. **Start the FastAPI Backend** (wait for `Pipeline ready.`):
   ```powershell
   python -m uvicorn backend.main:app --port 8000
   ```
2. **Start the Streamlit UI**:
   ```powershell
   streamlit run app.py
   ```

Open `http://localhost:8501` in your browser.

### Supported Document Formats & LLM Providers

| Format | Extension | Extraction |
| :--- | :--- | :--- |
| PDF | `.pdf` | Page-by-page text via `pypdf` (preserves page numbers) |
| Word | `.docx` | Paragraphs and table rows via `python-docx` |
| Plain Text | `.txt` | UTF-8 text |
| Markdown | `.md`, `.markdown` | UTF-8 preserving headings for chunk boundaries |

* **OpenRouter**: Set `sk-or-...` key and model (e.g., `meta-llama/llama-3.1-8b-instruct`).
* **Claude**: Set `sk-ant-...` key and model (e.g., `claude-3-5-sonnet-latest`).
* **Ollama**: Run Ollama locally (`http://localhost:11434`) and set model (e.g., `qwen2:0.5b`, `llama3.2`).

---

## Screenshots & Demo

### Demo Video
* [Watch Full App Walkthrough (MP4)](RAG_app/assets/RAG%20Q%26A%20assitant.mp4)

### Chat View (Grounded Answers, Sources & `+` Attachment Bar)
![Chat View](RAG_app/assets/chat.png)

### Developer Mode (RAG Trace, Stage Timings & Context Inspector)
![Developer Mode](RAG_app/assets/Developer%20mode.png)

### Document Library (Multi-Format Upload, Chunk Counts & Delete Controls)
![Document Library](RAG_app/assets/Library.png)

### Settings (Providers, Top-K 1–30, Chunk Size/Overlap & Light Mode)
![Settings View](RAG_app/assets/settings.png)

---

## API Documentation

Base URL: `http://localhost:8000` (interactive Swagger docs available at `/docs`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns backend status, document/chunk counts, and embedding model |
| `POST` | `/api/ingest` | Uploads and indexes a `.pdf`, `.docx`, `.txt`, or `.md` file (replaces duplicates) |
| `GET` | `/api/documents` | Lists all indexed document filenames |
| `DELETE` | `/api/documents/{filename}` | Removes a document's chunks, vectors, and saved source file |
| `DELETE` | `/api/documents` | Clears the entire vector store and saved source files |
| `GET` | `/api/stats` | Returns total documents, total chunks, and per-document chunk counts |
| `POST` | `/api/ask` | Runs retrieval + LLM generation with per-request overrides and returns `answer`, `sources`, and `trace` |
| `POST` | `/api/reindex` | Re-chunks and re-embeds all stored documents with updated `chunk_size` and `chunk_overlap` |

---

## Testing Results

Run the automated test suite (uses deterministic fake embeddings, mocked LLM HTTP calls, FastAPI `TestClient`, and Streamlit `AppTest`—no API keys required):

```powershell
python -m pytest "RAG_app/tests" -v
```

* **Latest Verified Run:** **25 passed** across:
  * `test_unit_pipeline.py` (7 tests): loader, text processor, chunker, embeddings, vector store, retriever, context builder
  * `test_llm_providers.py` (6 tests): OpenRouter, Claude, Ollama, error/timeout handling, and secret-leak checks
  * `test_phase2.py` (6 tests): disk persistence, corrupted index recovery, duplicate replacement, multi-doc retrieval, concurrency isolation, API validation
  * `test_phase3.py` (2 tests): RAG trace completeness and client deserialization
  * `test_ux_and_rag_upgrades.py` (4 tests): safe re-indexing, `Top-K=30`, follow-up retrieval, Light/Dark theme persistence, and UI navigation
