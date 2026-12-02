# RAG Document Q&A Assistant

A full-stack **Retrieval-Augmented Generation (RAG)** application built with **FastAPI**, **FAISS**, **SentenceTransformers**, and **Streamlit**. Upload your own documents, ask questions in natural language, and get grounded answers with source citations and an interactive **Developer Mode (RAG Trace)** inspector.

---

## Features

* **Multi-Format Document Ingestion**: Supports `.pdf`, `.docx`, `.txt`, and `.md` files.
* **Persistent Vector Store**: Uses `FAISS` (`IndexFlatIP`) with atomic disk persistence (`vector_store_data/`), surviving backend restarts without losing indexed documents.
* **Smart Document Replacement**: Re-uploading a file with the same name replaces its old chunks cleanly without creating duplicates.
* **Flexible LLM Providers**:
  * **OpenRouter** (cloud models such as Llama 3.1, Gemini, GPT)
  * **Anthropic Claude** (cloud models via `anthropic` SDK)
  * **Ollama** (100% local, private inference)
* **Per-Request Parameter Tuning**: Adjust `Top-K`, `Similarity Threshold`, and `Temperature` live from the UI.
* **Developer Mode (RAG Trace)**: Inspect real millisecond timings (embedding, retrieval, context building, LLM generation), retrieved chunks with cosine similarity scores, and the exact context sent to the LLM.
* **Document Library Management**: View chunk counts per document, delete individual files, or clear the library with confirmation.

---

## Technology Stack

* **Backend API**: FastAPI, Uvicorn, Pydantic
* **Frontend UI**: Streamlit
* **Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim unit-normalized vectors)
* **Vector Database**: `faiss-cpu` (`IndexFlatIP` for cosine similarity)
* **Document Parsers**: `pypdf` (PDF), `python-docx` (Word), built-in UTF-8 decoding (TXT/MD)
* **Testing**: `pytest`, FastAPI `TestClient`, Streamlit `AppTest`

---

## Architecture

```text
+----------------------------------+        HTTP / JSON        +-----------------------------------+
|        Streamlit Frontend        | <-----------------------> |          FastAPI Backend          |
|  RAG_app/app.py                   |                           |  RAG_app/backend/main.py          |
|  - Chat + Source Citations       |                           |  - /api/health, /api/ingest       |
|  - Document Library              |                           |  - /api/documents, /api/stats     |
|  - Settings & Developer Mode     |                           |  - /api/ask (thread-safe config)  |
+----------------------------------+                           +-----------------+-----------------+
                                                                                 |
                                                                                 v
                                                               +-----------------------------------+
                                                               |           RAGPipeline             |
                                                               |  RAG_app/rag_pipeline.py          |
                                                               +-----------------+-----------------+
                                                                                 |
        +------------------------------------------------------------------------+
        v
[1. document_loader.py] -> [2. text_processor.py] -> [3. chunker.py] -> [4. embeddings.py] -> [5. vector_store.py (FAISS)]
        |
        v (on /api/ask)
[6. retriever.py] -> [7. context_builder.py] -> [8. llm.py (OpenRouter / Claude / Ollama)] -> Answer + Sources + Trace
```

> **Interactive Architecture Diagrams (Archify):**
> * [System Architecture](docs/diagrams/system-architecture.html) — Frontend, FastAPI, FAISS, and Multi-Provider LLM routing
> * [Document Ingestion & Re-Indexing Flow](docs/diagrams/ingestion-dataflow.html) — Upload, parsing, chunking, embedding, and atomic disk persistence
> * [Q&A & RAG Trace Sequence](docs/diagrams/qa-sequence.html) — Request lifecycle, follow-up enrichment, context building, and trace metrics

---

## RAG Workflow

1. **Ingest**: Uploaded files are parsed into text + page metadata, normalized (`clean_text`), split into overlapping paragraph/sentence-aware chunks, embedded into unit vectors, and stored in FAISS + persisted to disk.
2. **Retrieve**: Incoming questions are embedded with the same model and matched against FAISS using cosine similarity, filtering by `top_k` and `similarity_threshold`.
3. **Augment & Generate**: Retrieved chunks are formatted with `[Source i: filename | similarity=...]` headers (bounded by `max_context_chars`) and sent with chat history to the selected LLM.
4. **Trace**: Every response returns genuine stage timings, chunk scores, and context metadata for **Developer Mode**.

---

## Installation (Windows)

### Prerequisites
* **Python 3.10+** (tested on Python 3.13)
* *(Optional)* **Ollama** installed locally if you want offline models
* *(Optional)* **OpenRouter** or **Anthropic** API key for cloud models

### Setup Steps

```powershell
git clone https://github.com/Aditya-err/RAG-Document-Q-A-Assistant.git
cd "RAG-Document-Q-A-Assistant\RAG_app"

# Create and activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### Environment Configuration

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

*(Never commit `.env` to Git; it is already listed in `.gitignore`.)*

---

## Running the Application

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

---

## Supported Document Formats

| Format | Extension | Notes |
| :--- | :--- | :--- |
| PDF | `.pdf` | Page-by-page extraction preserving page numbers for citations |
| Word | `.docx` | Extracts paragraphs and table rows via `python-docx` |
| Plain Text | `.txt` | UTF-8 text extraction |
| Markdown | `.md`, `.markdown` | Preserves headings for cleaner chunk boundaries |

---

## LLM Provider Configuration

Configure your provider anytime from the **Settings** page in the UI:
* **OpenRouter**: Enter your `sk-or-...` key and model (e.g., `meta-llama/llama-3.1-8b-instruct`).
* **Claude**: Enter your `sk-ant-...` key and model (e.g., `claude-3-5-sonnet-latest`).
* **Ollama**: Ensure Ollama is running locally (`http://localhost:11434`) and enter your pulled model name (e.g., `qwen2:0.5b`, `llama3.2`).

---

## UI Overview & Screenshots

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

## Running Tests

Run the offline automated test suite (uses deterministic fake embeddings and mocked LLM HTTP calls—no API keys or downloads required):

```powershell
python -m pytest "RAG_app/tests" -v
```
