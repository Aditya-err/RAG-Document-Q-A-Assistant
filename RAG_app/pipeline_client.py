import requests
from dataclasses import dataclass
from typing import List, Dict, Optional, Any
from urllib.parse import quote

@dataclass
class IngestResult:
    filename: str
    success: bool
    num_chunks: int = 0
    num_pages: int = 0
    error: str = ""

@dataclass
class RetrievedChunk:
    source: str
    document_name: str
    page_number: Optional[int]
    text: str
    score: float

@dataclass
class RetrievalTrace:
    query: str
    query_embedding_dim: int
    query_embedding_norm: float
    top_k_requested: int
    num_candidates_in_store: int
    num_results_returned: int

@dataclass
class GenerationTrace:
    system_prompt: str
    context_char_count: int
    num_history_turns: int
    model: str
    temperature: float
    max_tokens: int
    provider: str = ""

@dataclass
class FullTrace:
    query: str
    retrieval_trace: RetrievalTrace
    generation_trace: Optional[GenerationTrace]
    context_text: str
    
    # Timings
    time_query_embedding: float = 0.0
    time_retrieval: float = 0.0
    time_context_building: float = 0.0
    time_llm_generation: float = 0.0
    time_total: float = 0.0

@dataclass
class GenerationResult:
    answer: str
    sources: List[RetrievedChunk]
    trace: FullTrace

@dataclass
class ClientConfig:
    embedding_model_name: str = "all-MiniLM-L6-v2"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4
    similarity_threshold: float = 0.15
    llm_provider: str = "openrouter"
    llm_model: str = "meta-llama/llama-3.1-8b-instruct"
    temperature: float = 0.2
    max_tokens: int = 1024
    max_context_chars: int = 12000
    refusal_phrase: str = "This information was not found in the knowledge base."
    system_prompt_template: str = ""

class RAGPipelineClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.api_key = ""
        self.config = ClientConfig()
        # Bypass system HTTP_PROXY for local FastAPI calls
        self._proxies = (
            {"http": None, "https": None}
            if ("localhost" in base_url or "127.0.0.1" in base_url)
            else None
        )
        
    def set_api_key(self, api_key: str):
        self.api_key = api_key
        
    @property
    def is_ready_to_answer(self) -> bool:
        # In a real app we'd ask the backend, but for this fallback client
        # we'll say it's ready if either an API key is set, or we assume Ollama is active.
        return bool(self.api_key) or True
        
    def check_health(self) -> bool:
        try:
            response = requests.get(f"{self.base_url}/api/health", timeout=1.5, proxies=self._proxies)
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def ingest_file(self, file_bytes: bytes, filename: str) -> IngestResult:
        files = {"file": (filename, file_bytes)}
        try:
            response = requests.post(
                f"{self.base_url}/api/ingest", files=files, timeout=120, proxies=self._proxies
            )
            response.raise_for_status()
            data = response.json()
            return IngestResult(
                filename=data.get("filename", filename),
                success=data.get("success", True),
                num_chunks=data.get("num_chunks", 0),
                num_pages=data.get("num_pages", 0),
                error=data.get("error", "")
            )
        except ValueError as e:
            rt = RetrievalTrace("", 0, 0.0, 0, 0, 0)
            ft = FullTrace(query, rt, None, "")
            return GenerationResult(
                answer=f"⚠️ **Configuration / Request Error:** {e}",
                sources=[],
                trace=ft,
            )
        except requests.exceptions.RequestException:
            # We don't expose 'e' strictly to UI in typical flow, but return it in error string
            return IngestResult(
                filename=filename,
                success=False,
                error=f"Connection failed: unable to reach backend processing service."
            )
        
    def list_documents(self) -> List[str]:
        try:
            response = requests.get(f"{self.base_url}/api/documents", timeout=3, proxies=self._proxies)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException:
            return []
        
    def remove_document(self, filename: str) -> int:
        try:
            encoded = quote(filename, safe="")
            response = requests.delete(
                f"{self.base_url}/api/documents/{encoded}", timeout=10, proxies=self._proxies
            )
            return 1 if response.status_code == 200 else 0
        except requests.exceptions.RequestException:
            return 0
        
    def clear_knowledge_base(self) -> bool:
        try:
            response = requests.delete(f"{self.base_url}/api/documents", timeout=10, proxies=self._proxies)
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def reindex(self, chunk_size: int, chunk_overlap: int) -> Dict[str, Any]:
        payload = {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap}
        try:
            response = requests.post(
                f"{self.base_url}/api/reindex", json=payload, timeout=180, proxies=self._proxies
            )
            if response.status_code >= 400:
                try:
                    detail = response.json().get("detail", response.text)
                except Exception:
                    detail = response.text
                return {"success": False, "error": detail}
            return response.json()
        except requests.exceptions.RequestException:
            return {"success": False, "error": "Unable to reach backend processing service."}
        
    def stats(self) -> Dict[str, Any]:
        try:
            response = requests.get(f"{self.base_url}/api/stats", timeout=3, proxies=self._proxies)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException:
            return {}
        
    def ask(self, query: str, chat_history: List[Dict[str, str]] = None) -> GenerationResult:
        payload = {
            "query": query,
            "chat_history": chat_history or [],
            "api_key": self.api_key,
            "llm_provider": self.config.llm_provider,
            "llm_model": self.config.llm_model,
            "top_k": self.config.top_k,
            "similarity_threshold": self.config.similarity_threshold,
            "temperature": self.config.temperature,
        }
        try:
            response = requests.post(
                f"{self.base_url}/api/ask", json=payload, timeout=130, proxies=self._proxies
            )
            if response.status_code >= 400:
                try:
                    detail = response.json().get("detail", response.text)
                except Exception:
                    detail = response.text
                raise ValueError(detail)
            data = response.json()
            
            sources = [
                RetrievedChunk(
                    source=s["source"],
                    document_name=s["document_name"],
                    page_number=s.get("page_number"),
                    text=s["text"],
                    score=s["score"]
                ) for s in data.get("sources", [])
            ]
            
            rt_data = data["trace"]["retrieval_trace"]
            rt = RetrievalTrace(
                query=rt_data["query"],
                query_embedding_dim=rt_data.get("query_embedding_dim", 0),
                query_embedding_norm=rt_data.get("query_embedding_norm", 0.0),
                top_k_requested=rt_data.get("top_k_requested", 0),
                num_candidates_in_store=rt_data.get("num_candidates_in_store", 0),
                num_results_returned=rt_data.get("num_results_returned", 0)
            )
            
            gt_data = data["trace"].get("generation_trace")
            gt = None
            if gt_data:
                gt = GenerationTrace(
                    system_prompt=gt_data.get("system_prompt", ""),
                    context_char_count=gt_data.get("context_char_count", 0),
                    num_history_turns=gt_data.get("num_history_turns", 0),
                    model=gt_data.get("model", ""),
                    temperature=gt_data.get("temperature", 0.0),
                    max_tokens=gt_data.get("max_tokens", 0),
                    provider=gt_data.get("provider", ""),
                )
                
            full_trace = FullTrace(
                query=data["trace"].get("query", query),
                retrieval_trace=rt,
                generation_trace=gt,
                context_text=data["trace"].get("context_text", ""),
                time_query_embedding=data["trace"].get("time_query_embedding", 0.0),
                time_retrieval=data["trace"].get("time_retrieval", 0.0),
                time_context_building=data["trace"].get("time_context_building", 0.0),
                time_llm_generation=data["trace"].get("time_llm_generation", 0.0),
                time_total=data["trace"].get("time_total", 0.0)
            )
            
            return GenerationResult(
                answer=data.get("answer", "No answer generated."),
                sources=sources,
                trace=full_trace
            )
        except ValueError as e:
            rt = RetrievalTrace("", 0, 0.0, 0, 0, 0)
            ft = FullTrace(query, rt, None, "")
            return GenerationResult(
                answer=f"⚠️ **Configuration / Request Error:** {e}",
                sources=[],
                trace=ft,
            )
        except requests.exceptions.RequestException:
            # Create a dummy trace structure to satisfy the dataclass constraints
            rt = RetrievalTrace("", 0, 0.0, 0, 0, 0)
            ft = FullTrace(query, rt, None, "")
            return GenerationResult(
                answer="⚠️ **Document Processing Service Unavailable**\n\nWe couldn't connect to the document processing service. Please make sure the backend is running and try again.",
                sources=[],
                trace=ft
            )
