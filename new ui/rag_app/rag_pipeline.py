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

        if persist_dir:
            self.vector_store = VectorStore.load(persist_dir, dimension=embedding_model.dimension)
        else:
            self.vector_store = VectorStore(dimension=embedding_model.dimension)

        self.retriever = Retriever(embedding_model, self.vector_store)
        if config.llm_provider == "ollama":
            self._llm_client = LLMClient(api_key="", config=config)
        else:
            self._llm_client: Optional[LLMClient] = None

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
                self._save_store()
            return removed

    def clear_knowledge_base(self) -> None:
        with self._lock:
            self.vector_store.clear()
            self._save_store()

    def stats(self) -> dict:
        with self._lock:
            return self.vector_store.stats()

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

        with self._lock:
            retrieval = self.retriever.retrieve(
                query, top_k=req_config.top_k, min_score=req_config.similarity_threshold
            )

        t0 = time.perf_counter()
        built = build_context(retrieval.results, max_context_chars=req_config.max_context_chars)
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
