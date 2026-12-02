import io
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from docx import Document

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from chunker import Chunk, chunk_document
from context_builder import build_context
from document_loader import LoadedDocument, PageContent, UnsupportedFileTypeError, load_document
from embeddings import EmbeddingModel
from retriever import Retriever
from text_processor import clean_text
from vector_store import RetrievedChunk, VectorStore


# ── document_loader.py ────────────────────────────────────────────────────────
def test_document_loader_txt_md_docx_and_errors():
    txt_doc = load_document(b"Hello plain text", "notes.txt")
    assert txt_doc.doc_type == "txt"
    assert txt_doc.pages[0].page_number is None
    assert "Hello plain text" in txt_doc.full_text

    md_doc = load_document(b"# Heading\n\nBody text", "readme.markdown")
    assert md_doc.doc_type == "md"
    assert "# Heading" in md_doc.full_text

    docx = Document()
    docx.add_paragraph("First paragraph")
    table = docx.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Key"
    table.cell(0, 1).text = "Value"
    buf = io.BytesIO()
    docx.save(buf)

    docx_doc = load_document(buf.getvalue(), "report.docx")
    assert docx_doc.doc_type == "docx"
    assert "First paragraph" in docx_doc.full_text
    assert "Key | Value" in docx_doc.full_text

    with pytest.raises(UnsupportedFileTypeError):
        load_document(b"123", "archive.zip")


def test_document_loader_pdf_mocked_reader():
    mock_page_1 = MagicMock()
    mock_page_1.extract_text.return_value = "Page one content"
    mock_page_2 = MagicMock()
    mock_page_2.extract_text.return_value = "   "  # blank page skipped
    mock_reader = MagicMock()
    mock_reader.pages = [mock_page_1, mock_page_2]

    with patch("document_loader.PdfReader", return_value=mock_reader):
        pdf_doc = load_document(b"%PDF-1.4", "sample.pdf")

    assert pdf_doc.doc_type == "pdf"
    assert len(pdf_doc.pages) == 1
    assert pdf_doc.pages[0].page_number == 1
    assert pdf_doc.pages[0].text == "Page one content"


# ── text_processor.py ─────────────────────────────────────────────────────────
def test_text_processor_clean_text():
    raw = "informa-\ntion\r\n\r\n\r\n\r\nNext   line\x00\x07  "
    cleaned = clean_text(raw)
    assert cleaned == "information\n\nNext line"
    assert clean_text("") == ""


# ── chunker.py ────────────────────────────────────────────────────────────────
def test_chunker_splitting_overlap_and_metadata():
    p1 = "Sentence one is short. Sentence two is also short."
    p2 = "Sentence three starts a new paragraph. Sentence four ends it."
    doc = LoadedDocument(
        filename="manual.pdf",
        doc_type="pdf",
        pages=[PageContent(page_number=3, text=f"{p1}\n\n{p2}")],
    )
    chunks = chunk_document(doc, chunk_size=60, chunk_overlap=15)
    assert len(chunks) >= 2
    assert chunks[0].document_name == "manual.pdf"
    assert chunks[0].page_number == 3
    assert chunks[0].source == "manual.pdf (p. 3)"
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    # Hard-cut fallback on very long single token without spaces/punctuation
    long_doc = LoadedDocument(
        filename="long.txt",
        doc_type="txt",
        pages=[PageContent(page_number=None, text="A" * 130)],
    )
    long_chunks = chunk_document(long_doc, chunk_size=50, chunk_overlap=0)
    assert len(long_chunks) == 3
    assert long_chunks[0].source == "long.txt"


# ── embeddings.py ─────────────────────────────────────────────────────────────
def test_embeddings_normalization_and_shapes():
    fake_st = MagicMock()
    fake_st.get_sentence_embedding_dimension.return_value = 4
    fake_st.encode.side_effect = lambda texts, **kw: np.array(
        [[3.0, 4.0, 0.0, 0.0] for _ in texts], dtype="float32"
    )

    with patch("sentence_transformers.SentenceTransformer", return_value=fake_st):
        model = EmbeddingModel("all-MiniLM-L6-v2")

    empty = model.embed_texts([])
    assert empty.shape == (0, 4)

    vecs = model.embed_texts(["hello", "world"])
    assert vecs.shape == (2, 4)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)

    q = model.embed_query("hello")
    assert q.shape == (4,)
    assert np.isclose(np.linalg.norm(q), 1.0)


# ── vector_store.py & retriever.py ────────────────────────────────────────────
def test_vector_store_and_retriever_operations(tmp_path):
    store = VectorStore(dimension=3)
    assert store.search(np.array([1.0, 0.0, 0.0], dtype="float32"), top_k=3) == []

    c1 = Chunk("id1", "a.txt", 1, 0, "alpha text")
    c2 = Chunk("id2", "b.txt", None, 0, "beta text")
    vecs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="float32")
    store.add(vecs, [c1, c2])

    assert store.list_documents() == ["a.txt", "b.txt"]
    assert store.stats()["total_chunks"] == 2

    # Filter by min_score
    hits = store.search(np.array([1.0, 0.0, 0.0], dtype="float32"), top_k=2, min_score=0.5)
    assert len(hits) == 1
    assert hits[0].chunk.document_name == "a.txt"

    # Remove one document
    removed = store.remove_document("a.txt")
    assert removed == 1
    assert store.list_documents() == ["b.txt"]

    # Save & load
    store.save(str(tmp_path))
    reloaded = VectorStore.load(str(tmp_path), dimension=3)
    assert reloaded.list_documents() == ["b.txt"]

    # Retriever integration
    fake_embedder = MagicMock()
    fake_embedder.embed_query.return_value = np.array([0.0, 1.0, 0.0], dtype="float32")
    retriever = Retriever(fake_embedder, reloaded)
    ret = retriever.retrieve("beta", top_k=2, min_score=0.1)
    assert ret.trace.num_results_returned == 1
    assert ret.trace.query_embedding_dim == 3
    assert ret.time_query_embedding >= 0
    assert ret.time_retrieval >= 0

    reloaded.clear()
    assert reloaded.stats()["total_chunks"] == 0


# ── context_builder.py ────────────────────────────────────────────────────────
def test_context_builder_respects_max_chars():
    items = [
        RetrievedChunk(Chunk("1", "a.txt", 1, 0, "X" * 100), 0.95),
        RetrievedChunk(Chunk("2", "b.txt", 2, 1, "Y" * 100), 0.85),
    ]
    built = build_context(items, max_context_chars=160)
    assert len(built.used_chunks) == 1
    assert "[Source 1: a.txt (p. 1) | similarity=0.950]" in built.context_text
    assert "b.txt" not in built.context_text
