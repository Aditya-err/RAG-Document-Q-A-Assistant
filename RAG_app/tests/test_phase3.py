import json
import sys
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import backend.main as backend_main
from pipeline_client import RAGPipelineClient
from tests.test_phase2 import FakeEmbeddingModel


def test_trace_completeness_context_and_no_secret_leak(tmp_path, monkeypatch):
    monkeypatch.setenv("VECTOR_STORE_DIR", str(tmp_path / "vs"))
    monkeypatch.setattr(backend_main, "EmbeddingModel", lambda name: FakeEmbeddingModel(name))

    secret_key = "sk-or-very-secret-test-key-12345"
    captured_payload = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured_payload["json"] = json

        class Resp:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return {"choices": [{"message": {"content": "Python uses FAISS."}}]}

        return Resp()

    with TestClient(backend_main.app) as client:
        client.post(
            "/api/ingest",
            files={"file": ("arch.txt", b"Python RAG uses FAISS for retrieval.", "text/plain")},
        )

        with patch("requests.post", side_effect=fake_post):
            resp = client.post(
                "/api/ask",
                json={
                    "query": "What does Python RAG use?",
                    "chat_history": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "Hello"},
                    ],
                    "api_key": secret_key,
                    "llm_provider": "openrouter",
                    "llm_model": "meta-llama/llama-3.1-8b-instruct",
                    "top_k": 3,
                    "similarity_threshold": 0.0,
                    "temperature": 0.3,
                },
            )

    assert resp.status_code == 200
    raw_json = json.dumps(resp.json())
    assert secret_key not in raw_json

    data = resp.json()
    trace = data["trace"]
    rt = trace["retrieval_trace"]
    gt = trace["generation_trace"]

    # Timings are genuine non-negative floats
    assert trace["time_query_embedding"] > 0
    assert trace["time_retrieval"] >= 0
    assert trace["time_context_building"] >= 0
    assert trace["time_llm_generation"] >= 0
    assert trace["time_total"] >= trace["time_query_embedding"]

    # Retrieval stats match returned sources
    assert rt["top_k_requested"] == 3
    assert rt["num_results_returned"] == len(data["sources"]) == 1
    assert rt["num_candidates_in_store"] == 1
    assert 0.0 <= data["sources"][0]["score"] <= 1.0
    assert data["sources"][0]["document_name"] == "arch.txt"

    # Context inspector matches what was actually sent to the LLM
    sent_user_msg = captured_payload["json"]["messages"][-1]["content"]
    assert trace["context_text"] in sent_user_msg

    # Generation details include provider, model, temperature, history turns
    assert gt["provider"] == "openrouter"
    assert gt["model"] == "meta-llama/llama-3.1-8b-instruct"
    assert gt["temperature"] == 0.3
    assert gt["num_history_turns"] == 2


def test_pipeline_client_deserializes_provider_in_trace():
    client = RAGPipelineClient("http://localhost:8000")
    mock_api_response = {
        "answer": "Test answer",
        "sources": [
            {
                "source": "doc.pdf (p. 2)",
                "document_name": "doc.pdf",
                "page_number": 2,
                "text": "Sample chunk text",
                "score": 0.875,
            }
        ],
        "trace": {
            "query": "test",
            "retrieval_trace": {
                "query": "test",
                "query_embedding_dim": 384,
                "query_embedding_norm": 1.0,
                "top_k_requested": 4,
                "num_candidates_in_store": 10,
                "num_results_returned": 1,
            },
            "generation_trace": {
                "system_prompt": "sys",
                "context_char_count": 17,
                "num_history_turns": 0,
                "model": "qwen2:0.5b",
                "temperature": 0.2,
                "max_tokens": 1024,
                "provider": "ollama",
            },
            "context_text": "Sample chunk text",
            "time_query_embedding": 0.01,
            "time_retrieval": 0.002,
            "time_context_building": 0.001,
            "time_llm_generation": 0.5,
            "time_total": 0.513,
        },
    }

    with patch("requests.post") as mock_post:
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = mock_api_response
        res = client.ask("test")

    assert res.trace.generation_trace.provider == "ollama"
    assert res.trace.generation_trace.model == "qwen2:0.5b"
    assert res.sources[0].page_number == 2
    assert res.sources[0].score == 0.875
