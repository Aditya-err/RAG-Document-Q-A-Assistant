from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any


class HealthResponse(BaseModel):
    status: str
    documents: int
    total_chunks: int
    embedding_model: str
    vector_store_error: Optional[str] = None

class IngestResponse(BaseModel):
    filename: str
    success: bool
    num_chunks: int = 0
    num_pages: int = 0
    error: Optional[str] = None


class ReindexRequest(BaseModel):
    chunk_size: int = Field(..., ge=100, le=4000)
    chunk_overlap: int = Field(..., ge=0, le=1000)


class ReindexResponse(BaseModel):
    success: bool
    documents_reindexed: int = 0
    total_chunks: int = 0
    chunk_size: int
    chunk_overlap: int
    error: Optional[str] = None

class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    chat_history: List[Dict[str, str]] = Field(default_factory=list)
    api_key: Optional[str] = None
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=50)
    similarity_threshold: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)

class RetrievedChunkSchema(BaseModel):
    source: str
    document_name: str
    page_number: Optional[int] = None
    text: str
    score: float

class RetrievalTraceSchema(BaseModel):
    query: str
    query_embedding_dim: int
    query_embedding_norm: float
    top_k_requested: int
    num_candidates_in_store: int
    num_results_returned: int

class GenerationTraceSchema(BaseModel):
    system_prompt: str
    context_char_count: int
    num_history_turns: int
    model: str
    temperature: float
    max_tokens: int
    provider: str = ""

class FullTraceSchema(BaseModel):
    query: str
    retrieval_trace: RetrievalTraceSchema
    generation_trace: Optional[GenerationTraceSchema] = None
    context_text: str
    
    # Timings
    time_query_embedding: float = 0.0
    time_retrieval: float = 0.0
    time_context_building: float = 0.0
    time_llm_generation: float = 0.0
    time_total: float = 0.0

class GenerationResultSchema(BaseModel):
    answer: str
    trace: GenerationTraceSchema

class AskResponse(BaseModel):
    answer: str
    sources: List[RetrievedChunkSchema]
    trace: FullTraceSchema
