import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests
from fastapi.testclient import TestClient

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import backend.main as backend_main
from config import RAGConfig
from llm import LLMClient
from tests.test_phase2 import FakeEmbeddingModel


# ── OpenRouter ────────────────────────────────────────────────────────────────
def test_openrouter_success_and_prefix_sanitization():
    cfg = RAGConfig(llm_provider="openrouter", llm_model="meta-llama/llama-3.1-8b-instruct")
    with patch("requests.post") as mock_post:
        mock_post.return_value.raise_for_status.return_value = None
        mock_post.return_value.json.return_value = {
            "choices": [{"message": {"content": "Answer: Grounded response."}}]
        }
        res = LLMClient("sk-or-test", cfg).generate_answer("q", "ctx", [])
    assert res.answer == "Grounded response."
    assert res.trace.provider == "openrouter"


def test_openrouter_errors_and_timeouts():
    cfg = RAGConfig(llm_provider="openrouter")
    with pytest.raises(ValueError, match="OpenRouter API key"):
        LLMClient("", cfg).generate_answer("q", "ctx", [])

    with patch("requests.post", side_effect=requests.Timeout("timed out")):
        with pytest.raises(requests.Timeout):
            LLMClient("sk-or-test", cfg).generate_answer("q", "ctx", [])

    with patch("requests.post") as mock_post:
        mock_post.return_value.raise_for_status.side_effect = requests.HTTPError("401 Unauthorized")
        with pytest.raises(requests.HTTPError):
            LLMClient("sk-or-test", cfg).generate_answer("q", "ctx", [])

    with patch("requests.post") as mock_post:
        mock_post.return_value.raise_for_status.return_value = None
        mock_post.return_value.json.return_value = {"unexpected": "shape"}
        with pytest.raises(KeyError):
            LLMClient("sk-or-test", cfg).generate_answer("q", "ctx", [])


# ── Claude ────────────────────────────────────────────────────────────────────
def test_claude_success_missing_key_and_errors():
    cfg = RAGConfig(llm_provider="claude", llm_model="claude-3-5-sonnet-latest")
    with pytest.raises(ValueError, match="Anthropic API key"):
        LLMClient("", cfg).generate_answer("q", "ctx", [])

    block = MagicMock(type="text", text="Claude grounded answer.")
    resp = MagicMock(content=[block])
    with patch("llm.anthropic.Anthropic") as mock_anth:
        mock_anth.return_value.messages.create.return_value = resp
        res = LLMClient("sk-ant-test", cfg).generate_answer("q", "ctx", [])
    assert res.answer == "Claude grounded answer."
    assert res.trace.provider == "claude"

    with patch("llm.anthropic.Anthropic") as mock_anth:
        mock_anth.return_value.messages.create.side_effect = TimeoutError("timeout")
        with pytest.raises(TimeoutError):
            LLMClient("sk-ant-test", cfg).generate_answer("q", "ctx", [])


# ── Ollama ────────────────────────────────────────────────────────────────────
def test_ollama_success_and_errors():
    cfg = RAGConfig(llm_provider="ollama", llm_model="qwen2:0.5b")
    with patch("requests.post") as mock_post:
        mock_post.return_value.raise_for_status.return_value = None
        mock_post.return_value.json.return_value = {"message": {"content": "Local answer."}}
        res = LLMClient("", cfg).generate_answer("q", "ctx", [])
    assert res.answer == "Local answer."
    assert res.trace.provider == "ollama"

    with patch("requests.post", side_effect=requests.Timeout("ollama timeout")):
        with pytest.raises(requests.Timeout):
            LLMClient("", cfg).generate_answer("q", "ctx", [])

    with patch("requests.post") as mock_post:
        mock_post.return_value.raise_for_status.return_value = None
        mock_post.return_value.json.return_value = {}
        res_empty = LLMClient("", cfg).generate_answer("q", "ctx", [])
    assert res_empty.answer == ""


def test_invalid_provider_raises():
    cfg = RAGConfig(llm_provider="nonexistent")
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        LLMClient("key", cfg).generate_answer("q", "ctx", [])


# ── Security & Filename Handling ──────────────────────────────────────────────
def test_api_errors_never_leak_secret_and_special_filenames(tmp_path, monkeypatch):
    monkeypatch.setenv("VECTOR_STORE_DIR", str(tmp_path / "vs"))
    monkeypatch.setattr(backend_main, "EmbeddingModel", lambda name: FakeEmbeddingModel(name))
    secret = "sk-or-top-secret-99999"

    with TestClient(backend_main.app) as client:
        # Invalid file type returns success=False with clear error, not 500
        bad = client.post(
            "/api/ingest",
            files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
        )
        assert bad.status_code == 200
        assert bad.json()["success"] is False
        assert "Unsupported file type" in bad.json()["error"]

        # Filename with spaces & parentheses works end-to-end
        ok = client.post(
            "/api/ingest",
            files={"file": ("my notes (1).txt", b"Alpha test content.", "text/plain")},
        )
        assert ok.status_code == 200
        assert ok.json()["success"] is True

        # Simulated upstream failure must never echo the API key in error detail
        with patch("requests.post", side_effect=requests.HTTPError("Upstream 502 error")):
            err = client.post(
                "/api/ask",
                json={
                    "query": "alpha",
                    "chat_history": [],
                    "api_key": secret,
                    "llm_provider": "openrouter",
                    "llm_model": "meta-llama/llama-3.1-8b-instruct",
                },
            )
        assert err.status_code == 500
        assert secret not in json.dumps(err.json())

        # Delete filename with spaces
        del_resp = client.delete("/api/documents/my%20notes%20(1).txt")
        assert del_resp.status_code == 200
