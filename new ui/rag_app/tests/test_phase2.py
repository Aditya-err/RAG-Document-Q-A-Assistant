import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from docx import Document
from fastapi.testclient import TestClient

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from config import RAGConfig
from document_loader import UnsupportedFileTypeError, load_document
from rag_pipeline import RAGPipeline
from vector_store import VectorStore, VectorStoreLoadError
import backend.main as backend_main


class FakeEmbeddingModel:
    """Deterministic lightweight embedding model for fast offline tests."""

    def __init__(self, model_name: str = "fake-minilm", dimension: int = 8):
        self.model_name = model_name
        self.dimension = dimension

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype="float32")
        lowered = text.lower()
        # Deterministic keyword-bucketed features + character hash fallback
        keywords = ["alpha", "beta", "python", "faiss", "updated", "original", "docx", "cloud"]
        for i, kw in enumerate(keywords):
            if kw in lowered:
                vec[i % self.dimension] += 2.0
        for ch in lowered.encode("utf-8"):
            vec[ch % self.dimension] += 0.05
        norm = np.linalg.norm(vec)
        if norm == 0:
            vec[0] = 1.0
        else:
            vec /= norm
        return vec

    def embed_texts(self, texts):
        if not texts:
            return np.zeros((0, self.dimension), dtype="float32")
        return np.vstack([self._encode_one(t) for t in texts]).astype("float32")

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


def test_persistence_across_restarts(tmp_path):
    embedder = FakeEmbeddingModel()
    cfg = RAGConfig(llm_provider="ollama", llm_model="qwen2:0.5b")

    p1 = RAGPipeline(config=cfg, embedding_model=embedder, persist_dir=str(tmp_path))
    res = p1.ingest_file(b"Alpha architecture uses FAISS for vector search.", "alpha.txt")
    assert res.success
    assert p1.list_documents() == ["alpha.txt"]

    # Simulate backend restart with a fresh RAGPipeline pointing at the same dir
    p2 = RAGPipeline(config=cfg, embedding_model=embedder, persist_dir=str(tmp_path))
    assert p2.list_documents() == ["alpha.txt"]
    assert p2.stats()["total_chunks"] == res.num_chunks

    with patch("requests.post") as mock_post:
        mock_post.return_value.json.return_value = {"message": {"content": "Uses FAISS."}}
        mock_post.return_value.raise_for_status.return_value = None
        ans = p2.ask("What does Alpha use?", chat_history=[])
        assert ans.answer == "Uses FAISS."
        assert len(ans.sources) == 1
        assert ans.sources[0].document_name == "alpha.txt"


def test_corrupted_and_incompatible_index_preserved(tmp_path):
    embedder8 = FakeEmbeddingModel(dimension=8)
    store = VectorStore(dimension=8)
    from chunker import Chunk

    vec = embedder8.embed_texts(["hello world"])
    store.add(vec, [Chunk("1", "doc.txt", None, 0, "hello world")])
    store.save(str(tmp_path))

    # 1. Dimension mismatch raises without deleting files
    with pytest.raises(VectorStoreLoadError, match="dimension"):
        VectorStore.load(str(tmp_path), dimension=16)
    assert (tmp_path / "index.faiss").exists()
    assert (tmp_path / "chunks.pkl").exists()

    # 2. Corrupted index.faiss raises without deleting files
    (tmp_path / "index.faiss").write_bytes(b"not a valid faiss index")
    with pytest.raises(VectorStoreLoadError):
        VectorStore.load(str(tmp_path), dimension=8)
    assert (tmp_path / "index.faiss").exists()

    # 3. Missing chunks.pkl raises without deleting index.faiss
    (tmp_path / "chunks.pkl").unlink()
    with pytest.raises(VectorStoreLoadError, match="Incomplete"):
        VectorStore.load(str(tmp_path), dimension=8)
    assert (tmp_path / "index.faiss").exists()


def test_document_replacement_no_duplicates_and_safe_failure(tmp_path):
    embedder = FakeEmbeddingModel()
    cfg = RAGConfig(llm_provider="ollama", llm_model="qwen2:0.5b")
    pipeline = RAGPipeline(config=cfg, embedding_model=embedder, persist_dir=str(tmp_path))

    r1 = pipeline.ingest_file(b"Original content about alpha.", "guide.txt")
    assert r1.success
    assert pipeline.stats()["total_chunks"] == 1

    # Re-upload same filename with updated content -> should replace, not duplicate
    r2 = pipeline.ingest_file(b"Updated content about beta.", "guide.txt")
    assert r2.success
    assert pipeline.list_documents() == ["guide.txt"]
    assert pipeline.stats()["total_chunks"] == 1

    # Failed re-upload (empty file) must NOT delete existing indexed document
    r3 = pipeline.ingest_file(b"   ", "guide.txt")
    assert not r3.success
    assert pipeline.list_documents() == ["guide.txt"]
    assert pipeline.stats()["total_chunks"] == 1


def test_multi_document_retrieval_and_docx(tmp_path):
    embedder = FakeEmbeddingModel()
    cfg = RAGConfig(llm_provider="ollama", llm_model="qwen2:0.5b", top_k=3, similarity_threshold=0.0)
    pipeline = RAGPipeline(config=cfg, embedding_model=embedder, persist_dir=str(tmp_path))

    # Build a real .docx in memory
    doc = Document()
    doc.add_paragraph("DOCX paragraph discussing cloud deployment.")
    buf = io.BytesIO()
    doc.save(buf)

    assert pipeline.ingest_file(b"Python backend with FastAPI.", "backend.txt").success
    assert pipeline.ingest_file(buf.getvalue(), "deploy.docx").success

    with patch("requests.post") as mock_post:
        mock_post.return_value.json.return_value = {"message": {"content": "Combined answer"}}
        mock_post.return_value.raise_for_status.return_value = None
        ans = pipeline.ask("cloud python", chat_history=[])

    doc_names = {s.document_name for s in ans.sources}
    assert doc_names == {"backend.txt", "deploy.docx"}
    assert ans.trace.time_query_embedding > 0
    assert ans.trace.time_retrieval >= 0
    assert ans.trace.time_context_building >= 0
    assert ans.trace.time_llm_generation >= 0
    assert ans.trace.time_total >= ans.trace.time_query_embedding


def test_concurrent_requests_config_isolation(tmp_path):
    embedder = FakeEmbeddingModel()
    cfg = RAGConfig(
        llm_provider="openrouter",
        llm_model="meta-llama/llama-3.1-8b-instruct",
        top_k=4,
        temperature=0.2,
    )
    pipeline = RAGPipeline(config=cfg, embedding_model=embedder, persist_dir=str(tmp_path))
    pipeline.set_api_key("default-key")
    for i in range(5):
        pipeline.ingest_file(f"Alpha document {i} content.".encode(), f"doc_{i}.txt")

    def fake_post(url, headers=None, json=None, timeout=None):
        class Resp:
            def raise_for_status(self):
                return None

            def json(self):
                if "openrouter.ai" in url:
                    return {"choices": [{"message": {"content": "or-ok"}}]}
                return {"message": {"content": "ol-ok"}}

        return Resp()

    def run_req(idx: int):
        if idx % 2 == 0:
            return pipeline.ask(
                "alpha",
                chat_history=[],
                top_k=2,
                temperature=0.7,
                llm_provider="openrouter",
                llm_model=f"model-{idx}",
            )
        return pipeline.ask(
            "alpha",
            chat_history=[],
            top_k=1,
            temperature=0.1,
            llm_provider="ollama",
            llm_model=f"local-{idx}",
        )

    with patch("requests.post", side_effect=fake_post):
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(run_req, range(8)))

    for idx, res in enumerate(results):
        if idx % 2 == 0:
            assert res.trace.retrieval_trace.top_k_requested == 2
            assert res.trace.generation_trace.temperature == 0.7
            assert res.trace.generation_trace.model == f"model-{idx}"
        else:
            assert res.trace.retrieval_trace.top_k_requested == 1
            assert res.trace.generation_trace.temperature == 0.1
            assert res.trace.generation_trace.model == f"local-{idx}"

    # Shared global config must remain untouched
    assert pipeline.config.llm_provider == "openrouter"
    assert pipeline.config.llm_model == "meta-llama/llama-3.1-8b-instruct"
    assert pipeline.config.top_k == 4
    assert pipeline.config.temperature == 0.2


def test_fastapi_endpoints_and_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("VECTOR_STORE_DIR", str(tmp_path / "vs"))
    monkeypatch.setattr(backend_main, "EmbeddingModel", lambda name: FakeEmbeddingModel(name))

    with TestClient(backend_main.app) as client:
        # 1. Health endpoint
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["documents"] == 0

        # 2. Ingest + list + stats
        r = client.post(
            "/api/ingest",
            files={"file": ("notes.txt", b"Alpha FAISS notes.", "text/plain")},
        )
        assert r.status_code == 200
        assert r.json()["success"] is True
        assert client.get("/api/documents").json() == ["notes.txt"]
        assert client.get("/api/stats").json()["total_chunks"] == 1

        # 3. Validation errors on /api/ask
        assert client.post("/api/ask", json={"query": "   ", "chat_history": []}).status_code == 400
        assert client.post("/api/ask", json={"query": "hi", "top_k": 0}).status_code == 422
        assert client.post("/api/ask", json={"query": "hi", "temperature": 9.0}).status_code == 422

        # 4. Ask with per-request overrides (ollama mocked)
        with patch("requests.post") as mock_post:
            mock_post.return_value.json.return_value = {"message": {"content": "Answer OK"}}
            mock_post.return_value.raise_for_status.return_value = None
            ask_resp = client.post(
                "/api/ask",
                json={
                    "query": "alpha",
                    "chat_history": [],
                    "llm_provider": "ollama",
                    "llm_model": "qwen2:0.5b",
                    "top_k": 2,
                    "similarity_threshold": 0.0,
                    "temperature": 0.4,
                },
            )
            assert ask_resp.status_code == 200
            body = ask_resp.json()
            assert body["answer"] == "Answer OK"
            assert body["trace"]["retrieval_trace"]["top_k_requested"] == 2
            assert body["trace"]["generation_trace"]["temperature"] == 0.4
            assert body["trace"]["time_query_embedding"] > 0

        # 5. Delete & 404 & clear
        assert client.delete("/api/documents/notes.txt").status_code == 200
        assert client.delete("/api/documents/notes.txt").status_code == 404
        assert client.delete("/api/documents").status_code == 200
