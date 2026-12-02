import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import backend.main as backend_main
from config import RAGConfig
from rag_pipeline import RAGPipeline
from tests.test_phase2 import FakeEmbeddingModel


def test_safe_reindexing_and_source_file_cleanup(tmp_path):
    embedder = FakeEmbeddingModel()
    cfg = RAGConfig(llm_provider="ollama", llm_model="qwen2:0.5b", chunk_size=1000, chunk_overlap=100)
    pipeline = RAGPipeline(config=cfg, embedding_model=embedder, persist_dir=str(tmp_path))

    long_text = ("Alpha sentence one. " * 30).encode("utf-8")
    res = pipeline.ingest_file(long_text, "handbook.txt")
    assert res.success
    initial_chunks = pipeline.stats()["total_chunks"]
    assert initial_chunks == 1

    sources_dir = tmp_path / "sources"
    assert sources_dir.exists()
    assert any(p.name.endswith("_handbook.txt") for p in sources_dir.iterdir())

    # Re-index with smaller chunk size -> should produce more chunks
    info = pipeline.reindex_all(chunk_size=200, chunk_overlap=50)
    assert info["documents_reindexed"] == 1
    assert info["total_chunks"] > initial_chunks
    chunks_after_reindex = info["total_chunks"]

    # Failed re-index (invalid overlap) must preserve existing index
    with pytest.raises(ValueError):
        pipeline.reindex_all(chunk_size=200, chunk_overlap=250)
    assert pipeline.stats()["total_chunks"] == chunks_after_reindex

    # Failed re-index (embedding error) must preserve existing index
    with patch.object(embedder, "embed_texts", side_effect=RuntimeError("embed fail")):
        with pytest.raises(RuntimeError, match="embed fail"):
            pipeline.reindex_all(chunk_size=300, chunk_overlap=50)
    assert pipeline.stats()["total_chunks"] == chunks_after_reindex

    # Deleting document removes its source file too
    assert pipeline.remove_document("handbook.txt") == chunks_after_reindex
    assert not any(p.name.endswith("_handbook.txt") for p in sources_dir.iterdir())

    # Clear removes everything
    pipeline.ingest_file(b"Beta doc.", "beta.txt")
    pipeline.clear_knowledge_base()
    assert pipeline.stats()["total_chunks"] == 0
    assert list(sources_dir.iterdir()) == []


def test_topk_30_and_followup_retrieval_and_grounding(tmp_path, monkeypatch):
    monkeypatch.setenv("VECTOR_STORE_DIR", str(tmp_path / "vs"))
    monkeypatch.setattr(backend_main, "EmbeddingModel", lambda name: FakeEmbeddingModel(name))

    with TestClient(backend_main.app) as client:
        # Ingest 12 distinct documents so Top-K=30 can return >6 chunks
        for i in range(12):
            content = f"Alpha topic item {i}: " + ("details " * 120)
            r = client.post("/api/ingest", files={"file": (f"doc_{i}.txt", content.encode(), "text/plain")})
            assert r.status_code == 200

        with patch("requests.post") as mock_post:
            mock_post.return_value.json.return_value = {"message": {"content": "Grounded answer."}}
            mock_post.return_value.raise_for_status.return_value = None

            resp = client.post(
                "/api/ask",
                json={
                    "query": "explain more about it",
                    "chat_history": [
                        {"role": "user", "content": "What is Alpha topic?"},
                        {"role": "assistant", "content": "Alpha topic covers items."},
                    ],
                    "llm_provider": "ollama",
                    "llm_model": "qwen2:0.5b",
                    "top_k": 30,
                    "similarity_threshold": 0.0,
                },
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["trace"]["retrieval_trace"]["top_k_requested"] == 30
        assert len(body["sources"]) == 12
        # Grounding prompt explicitly mentions partial-answer handling
        sys_prompt = body["trace"]["generation_trace"]["system_prompt"]
        assert "not found in the uploaded documents" in sys_prompt
        # Trace query remains the user's actual query
        assert body["trace"]["query"] == "explain more about it"

        # Test /api/reindex endpoint
        re_resp = client.post("/api/reindex", json={"chunk_size": 500, "chunk_overlap": 100})
        assert re_resp.status_code == 200
        assert re_resp.json()["success"] is True
        assert re_resp.json()["documents_reindexed"] == 12


def test_followup_query_builder():
    hist = [{"role": "user", "content": "What are the MCA 4th sem subjects?"}]
    enriched = RAGPipeline._build_retrieval_query("tell me more", hist)
    assert "MCA 4th sem subjects" in enriched
    assert "tell me more" in enriched

    standalone = RAGPipeline._build_retrieval_query(
        "Explain the grading policy and attendance rules in detail please", hist
    )
    assert standalone == "Explain the grading policy and attendance rules in detail please"


def test_streamlit_theme_persistence_chat_and_settings():
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # Seed a conversation and toggle Light Mode -> chat history must NOT reset
    at.session_state["messages"] = [
        {"role": "user", "content": "Hello"},
        {"id": "m1", "role": "assistant", "content": "Hi there!", "sources": [], "feedback": None},
    ]
    at.session_state["chat_history"] = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    at.sidebar.toggle(key="sidebar_theme_toggle").set_value(True).run()
    assert not at.exception
    assert at.session_state["theme"] == "light"
    assert "light" in at.query_params["theme"]
    assert len(at.session_state["messages"]) == 2

    # Navigate to Library and Settings
    at.sidebar.button(key="nav_lib").click().run()
    assert not at.exception
    at.sidebar.button(key="nav_set").click().run()
    assert not at.exception

    # Apply Top-K=30, Chunk Size=500, Chunk Overlap=100 in Settings form
    at.slider[0].set_value(30)
    at.slider[3].set_value(500)
    at.slider[4].set_value(100)
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["top_k"] == 30
    assert at.session_state["chunk_size"] == 500
    assert at.session_state["chunk_overlap"] == 100
