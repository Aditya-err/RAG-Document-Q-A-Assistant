import sys
import os
from pathlib import Path

# Add parent dir to path so we can import config, rag_pipeline, etc.
APP_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(APP_DIR))

from fastapi import FastAPI, File, UploadFile, HTTPException
from typing import List
from backend.schemas import (
    HealthResponse, IngestResponse, ReindexRequest, ReindexResponse,
    AskRequest, AskResponse, RetrievedChunkSchema, 
    RetrievalTraceSchema, GenerationTraceSchema, FullTraceSchema
)
from config import RAGConfig
from embeddings import EmbeddingModel
from rag_pipeline import RAGPipeline
from vector_store import VectorStoreLoadError
from dotenv import load_dotenv

load_dotenv(APP_DIR / ".env")

app = FastAPI(title="Document Intelligence API")

# Global pipeline state
pipeline: RAGPipeline = None
vector_store_load_error: str | None = None


def get_vector_store_dir() -> Path:
    return Path(os.environ.get("VECTOR_STORE_DIR", str(APP_DIR / "vector_store_data")))


@app.on_event("startup")
def startup_event():
    global pipeline, vector_store_load_error
    print("Initializing ML models...")
    config = RAGConfig()
    embed_model = EmbeddingModel(config.embedding_model_name)
    persist_dir = str(get_vector_store_dir())
    vector_store_load_error = None
    try:
        pipeline = RAGPipeline(
            config=config, embedding_model=embed_model, persist_dir=persist_dir
        )
    except VectorStoreLoadError as e:
        # Preserve existing files on disk without overwriting; run in-memory until resolved.
        vector_store_load_error = str(e)
        print(f"WARNING: {e}")
        pipeline = RAGPipeline(config=config, embedding_model=embed_model, persist_dir=None)

    if config.llm_provider == "openrouter" and os.environ.get("OPENROUTER_API_KEY"):
        pipeline.set_api_key(os.environ["OPENROUTER_API_KEY"])
    elif config.llm_provider == "claude" and os.environ.get("ANTHROPIC_API_KEY"):
        pipeline.set_api_key(os.environ["ANTHROPIC_API_KEY"])
    print("Pipeline ready.")


@app.get("/api/health", response_model=HealthResponse)
def health_check():
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    stats = pipeline.stats()
    return HealthResponse(
        status="degraded" if vector_store_load_error else "ok",
        documents=stats.get("total_documents", 0),
        total_chunks=stats.get("total_chunks", 0),
        embedding_model=pipeline.embedding_model.model_name,
        vector_store_error=vector_store_load_error,
    )


@app.post("/api/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")
    contents = await file.read()
    result = pipeline.ingest_file(contents, file.filename)
    return IngestResponse(
        filename=result.filename,
        success=result.success,
        num_chunks=result.num_chunks,
        num_pages=result.num_pages,
        error=result.error
    )

@app.get("/api/documents", response_model=List[str])
def list_documents():
    return pipeline.list_documents()

@app.delete("/api/documents/{filename}")
def delete_document(filename: str):
    removed = pipeline.remove_document(filename)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"message": "Document removed"}

@app.delete("/api/documents")
def clear_knowledge_base():
    pipeline.clear_knowledge_base()
    return {"message": "Knowledge base cleared"}


@app.post("/api/reindex", response_model=ReindexResponse)
def reindex_documents(req: ReindexRequest):
    if req.chunk_overlap >= req.chunk_size:
        raise HTTPException(
            status_code=400,
            detail="chunk_overlap must be smaller than chunk_size.",
        )
    try:
        info = pipeline.reindex_all(
            chunk_size=req.chunk_size,
            chunk_overlap=req.chunk_overlap,
        )
        return ReindexResponse(success=True, **info)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Re-indexing failed: {e}")

@app.get("/api/stats")
def get_stats():
    return pipeline.stats()

@app.post("/api/ask", response_model=AskResponse)
def ask_question(req: AskRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    try:
        result = pipeline.ask(
            query=query,
            chat_history=req.chat_history,
            top_k=req.top_k,
            similarity_threshold=req.similarity_threshold,
            temperature=req.temperature,
            llm_provider=req.llm_provider,
            llm_model=req.llm_model,
            api_key=req.api_key or None,
        )
        
        # Map to schemas
        sources = [
            RetrievedChunkSchema(
                source=c.source,
                document_name=c.document_name,
                page_number=c.page_number,
                text=c.text,
                score=c.score
            ) for c in result.sources
        ]
        
        rt_data = result.trace.retrieval_trace
        retrieval_trace = RetrievalTraceSchema(
            query=rt_data.query,
            query_embedding_dim=rt_data.query_embedding_dim,
            query_embedding_norm=rt_data.query_embedding_norm,
            top_k_requested=rt_data.top_k_requested,
            num_candidates_in_store=rt_data.num_candidates_in_store,
            num_results_returned=rt_data.num_results_returned
        )
        
        gt = result.trace.generation_trace
        generation_trace = None
        if gt:
            generation_trace = GenerationTraceSchema(
                system_prompt=gt.system_prompt,
                context_char_count=gt.context_char_count,
                num_history_turns=gt.num_history_turns,
                model=gt.model,
                temperature=gt.temperature,
                max_tokens=gt.max_tokens,
                provider=gt.provider,
            )
            
        full_trace = FullTraceSchema(
            query=result.trace.query,
            retrieval_trace=retrieval_trace,
            generation_trace=generation_trace,
            context_text=result.trace.context_text,
            time_query_embedding=result.trace.time_query_embedding,
            time_retrieval=result.trace.time_retrieval,
            time_context_building=result.trace.time_context_building,
            time_llm_generation=result.trace.time_llm_generation,
            time_total=result.trace.time_total
        )
        
        return AskResponse(
            answer=result.answer,
            sources=sources,
            trace=full_trace
        )
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
