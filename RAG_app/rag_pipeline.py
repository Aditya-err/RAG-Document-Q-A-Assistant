"""
rag_pipeline.py
----------------
ORCHESTRATOR — wires together every stage:

    Document Loader -> Text Processor -> Chunker -> Embedding Model
    -> Vector Store -> Retriever -> Context Builder -> LLM -> Answer + Sources

This is the ONLY module the Streamlit UI (app.py) should import from for
actual RAG behavior. The UI should never call document_loader, chunker,
vector_store, etc. directly — it goes through RAGPipeline. That's what
lets the UI be redesigned later without touching pipeline internals.

Also assembles `AnswerTrace`, the full record of what happened for one
question — this is what a future "Developer / RAG Trace mode" panel in the
UI would render:

    User Query
       v
    Query Embedding
       v
    Similarity Retrieval
       v
    Top-K Chunks
       v
    Context Construction
       v
    LLM
       v
    Grounded Answer
"""

from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import List, Dict, Optional

from config import RAGConfig
from document_loader import load_document, UnsupportedFileTypeError
from text_processor import clean_text  # noqa: F401 (used inside chunker; re-exported for clarity)
from chunker import chunk_document, Chunk
from embeddings import EmbeddingModel
from vector_store import VectorStore, RetrievedChunk, VectorStoreLoadError
from retriever import Retriever, RetrievalTrace
from context_builder import build_context
from llm import LLMClient, GenerationTrace


@dataclass
class IngestResult:
    filename: str
    success: bool
    num_chunks: int = 0
    num_pages: int = 0
    error: Optional[str] = None


@dataclass
class SourceInfo:
    """What the UI needs to render one citation."""
    source: str            # e.g. "handbook.pdf (p. 4)"
    document_name: str
    page_number: Optional[int]
    text: str
    score: float


@dataclass
class AnswerTrace:
    """Full record of one question -> answer cycle, for RAG Trace/Debug UI."""
    query: str
    retrieval_trace: RetrievalTrace
    generation_trace: Optional[GenerationTrace]
    context_text: str
    sources: List[SourceInfo]
    
    # Timings
    time_query_embedding: float = 0.0
    time_retrieval: float = 0.0
    time_context_building: float = 0.0
    time_llm_generation: float = 0.0
    time_total: float = 0.0


@dataclass
class AnswerResult:
    answer: str
    sources: List[SourceInfo]
    trace: AnswerTrace


class RAGPipeline:
    def __init__(
        self,
        config: RAGConfig,
        embedding_model: EmbeddingModel,
        persist_dir: Optional[str] = None,
    ):
        self.config = config
        self.embedding_model = embedding_model
        self.persist_dir = persist_dir
        self._lock = threading.RLock()
        self._api_key = ""
        self._raw_docs: Dict[str, bytes] = {}

        if persist_dir:
            self.vector_store = VectorStore.load(persist_dir, dimension=embedding_model.dimension)
            self._load_sources_from_disk()
        else:
            self.vector_store = VectorStore(dimension=embedding_model.dimension)

        self.retriever = Retriever(embedding_model, self.vector_store)
        if config.llm_provider == "ollama":
            self._llm_client = LLMClient(api_key="", config=config)
        else:
            self._llm_client: Optional[LLMClient] = None

    def _sources_dir(self) -> Optional[Path]:
        if not self.persist_dir:
            return None
        return Path(self.persist_dir) / "sources"

    def _source_disk_path(self, filename: str) -> Optional[Path]:
        sdir = self._sources_dir()
        if not sdir:
            return None
        digest = hashlib.sha256(filename.encode("utf-8")).hexdigest()[:16]
        safe_name = Path(filename).name.replace("/", "_").replace("\\", "_")
        return sdir / f"{digest}_{safe_name}"

    def _manifest_path(self) -> Optional[Path]:
        sdir = self._sources_dir()
        return (sdir / "manifest.json") if sdir else None

    def _load_sources_from_disk(self) -> None:
        mpath = self._manifest_path()
        if not mpath or not mpath.exists():
            return
        try:
            mapping = json.loads(mpath.read_text(encoding="utf-8"))
            for fname, disk_name in mapping.items():
                fpath = self._sources_dir() / disk_name
                if fpath.exists():
                    self._raw_docs[fname] = fpath.read_bytes()
        except Exception:
            pass

    def _save_source_file(self, filename: str, file_bytes: bytes) -> None:
        self._raw_docs[filename] = file_bytes
        sdir = self._sources_dir()
        if not sdir:
            return
        sdir.mkdir(parents=True, exist_ok=True)
        fpath = self._source_disk_path(filename)
        fpath.write_bytes(file_bytes)
        mpath = self._manifest_path()
        mapping = {}
        if mpath.exists():
            try:
                mapping = json.loads(mpath.read_text(encoding="utf-8"))
            except Exception:
                mapping = {}
        mapping[filename] = fpath.name
        mpath.write_text(json.dumps(mapping, indent=2), encoding="utf-8")

    def _delete_source_file(self, filename: str) -> None:
        self._raw_docs.pop(filename, None)
        mpath = self._manifest_path()
        if not mpath or not mpath.exists():
            return
        try:
            mapping = json.loads(mpath.read_text(encoding="utf-8"))
            disk_name = mapping.pop(filename, None)
            if disk_name:
                fpath = self._sources_dir() / disk_name
                if fpath.exists():
                    fpath.unlink()
            mpath.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _clear_source_files(self) -> None:
        self._raw_docs.clear()
        sdir = self._sources_dir()
        if not sdir or not sdir.exists():
            return
        for item in sdir.iterdir():
            if item.is_file():
                item.unlink()

    def _save_store(self) -> None:
        if self.persist_dir:
            self.vector_store.save(self.persist_dir)

    # ------------------------------------------------------------- setup
    def set_api_key(self, api_key: str) -> None:
        self._api_key = api_key
        self._llm_client = LLMClient(api_key=api_key, config=self.config)

    @property
    def is_ready_to_answer(self) -> bool:
        return self._llm_client is not None or self.config.llm_provider == "ollama"

    # ----------------------------------------------------------- ingest
    def ingest_file(self, file_bytes: bytes, filename: str) -> IngestResult:
        """Runs stages 1-4 for a single uploaded file and adds it to the
        vector store. If `filename` already exists, its old chunks are replaced
        atomically after the new document is processed."""
        try:
            doc = load_document(file_bytes, filename)
        except UnsupportedFileTypeError as e:
            return IngestResult(filename=filename, success=False, error=str(e))
        except Exception as e:
            return IngestResult(
                filename=filename, success=False,
                error=f"Failed to parse document: {e}",
            )

        if doc.total_chars == 0:
            return IngestResult(
                filename=filename, success=False,
                error="No extractable text found (file may be empty, scanned, or image-only).",
            )

        chunks: List[Chunk] = chunk_document(
            doc,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        if not chunks:
            return IngestResult(
                filename=filename, success=False,
                error="Text extracted but produced zero chunks.",
            )

        texts = [c.text for c in chunks]
        vectors = self.embedding_model.embed_texts(texts)

        with self._lock:
            if filename in self.vector_store.list_documents():
                self.vector_store.remove_document(filename)
            self.vector_store.add(vectors, chunks)
            self._save_source_file(filename, file_bytes)
            self._save_store()

        return IngestResult(
            filename=filename, success=True,
            num_chunks=len(chunks), num_pages=len(doc.pages),
        )

    # --------------------------------------------------------- kb manage
    def list_documents(self) -> List[str]:
        with self._lock:
            return self.vector_store.list_documents()

    def remove_document(self, filename: str) -> int:
        with self._lock:
            removed = self.vector_store.remove_document(filename)
            if removed > 0:
                self._delete_source_file(filename)
                self._save_store()
            return removed

    def clear_knowledge_base(self) -> None:
        with self._lock:
            self.vector_store.clear()
            self._clear_source_files()
            self._save_store()

    def reindex_all(self, chunk_size: int, chunk_overlap: int) -> dict:
        """Rebuild the vector store from saved source files with new chunking
        settings. Preserves the previous index if anything fails."""
        if chunk_size < 100:
            raise ValueError("chunk_size must be at least 100 characters.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

        with self._lock:
            docs_snapshot = dict(self._raw_docs)
            existing_docs = self.vector_store.list_documents()

        if existing_docs and not docs_snapshot:
            raise RuntimeError(
                "Original document files are not available for re-indexing. "
                "Please re-upload the documents."
            )

        new_store = VectorStore(dimension=self.embedding_model.dimension)
        reindexed_count = 0

        # Build the new index completely before touching self.vector_store
        for fname, raw_bytes in docs_snapshot.items():
            doc = load_document(raw_bytes, fname)
            chunks = chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            if chunks:
                vectors = self.embedding_model.embed_texts([c.text for c in chunks])
                new_store.add(vectors, chunks)
            reindexed_count += 1

        with self._lock:
            self.vector_store = new_store
            self.retriever.vector_store = new_store
            self.config.chunk_size = chunk_size
            self.config.chunk_overlap = chunk_overlap
            self._save_store()
            total_chunks = self.vector_store.stats()["total_chunks"]

        return {
            "documents_reindexed": reindexed_count,
            "total_chunks": total_chunks,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        }

    def stats(self) -> dict:
        with self._lock:
            return self.vector_store.stats()

    @staticmethod
    def _build_retrieval_query(query: str, chat_history: List[Dict[str, str]]) -> str:
        """Enrich short or referential follow-up questions with the previous user
        turn so retrieval finds relevant chunks without altering the LLM prompt."""
        if not chat_history:
            return query
        words = query.strip().split()
        referential_tokens = {"it", "its", "they", "them", "this", "that", "those", "these", "above", "more", "second", "first"}
        is_short_or_ref = len(words) <= 7 or any(w.lower().strip("?.,!") in referential_tokens for w in words)
        if not is_short_or_ref:
            return query
        for turn in reversed(chat_history):
            if turn.get("role") == "user" and turn.get("content", "").strip():
                return f"{turn['content'].strip()} {query}".strip()
        return query

    # ------------------------------------------------------------- ask
    def ask(
        self,
        query: str,
        chat_history: List[Dict[str, str]],
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        temperature: Optional[float] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> AnswerResult:
        """Runs stages 5-8 for one user question using isolated per-request
        configuration (never mutating shared `self.config`)."""
        t_start_total = time.perf_counter()

        req_config = replace(
            self.config,
            top_k=top_k if top_k is not None else self.config.top_k,
            similarity_threshold=(
                similarity_threshold
                if similarity_threshold is not None
                else self.config.similarity_threshold
            ),
            temperature=temperature if temperature is not None else self.config.temperature,
            llm_provider=llm_provider if llm_provider is not None else self.config.llm_provider,
            llm_model=llm_model if llm_model is not None else self.config.llm_model,
        )

        effective_key = api_key if api_key else self._api_key
        if req_config.llm_provider.lower().strip() != "ollama" and not effective_key:
            raise RuntimeError("LLM client not configured — provide an API key first.")

        llm_client = LLMClient(api_key=effective_key, config=req_config)

        retrieval_query = self._build_retrieval_query(query, chat_history)
        with self._lock:
            retrieval = self.retriever.retrieve(
                retrieval_query, top_k=req_config.top_k, min_score=req_config.similarity_threshold
            )

        # Scale context budget sensibly when Top-K is raised, capped at 24,000 chars
        effective_max_chars = min(
            24000,
            max(req_config.max_context_chars, req_config.top_k * req_config.chunk_size),
        )
        t0 = time.perf_counter()
        built = build_context(retrieval.results, max_context_chars=effective_max_chars)
        final_context = built.context_text
        t_context_building = time.perf_counter() - t0

        t0 = time.perf_counter()
        generation = llm_client.generate_answer(
            query=query, context_text=final_context, chat_history=chat_history
        )
        t_llm_generation = time.perf_counter() - t0

        sources = [
            SourceInfo(
                source=item.chunk.source,
                document_name=item.chunk.document_name,
                page_number=item.chunk.page_number,
                text=item.chunk.text,
                score=item.score,
            )
            for item in built.used_chunks
        ]

        t_total = time.perf_counter() - t_start_total

        trace = AnswerTrace(
            query=query,
            retrieval_trace=retrieval.trace,
            generation_trace=generation.trace,
            context_text=built.context_text,
            sources=sources,
            time_query_embedding=retrieval.time_query_embedding,
            time_retrieval=retrieval.time_retrieval,
            time_context_building=t_context_building,
            time_llm_generation=t_llm_generation,
            time_total=t_total,
        )

        return AnswerResult(answer=generation.answer, sources=sources, trace=trace)
