"""Test RAGLite's eval functionality."""

import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from sqlmodel import Session

from raglite import Document, RAGLiteConfig, answer_evals
from raglite._database import ChunkSpan, Eval, create_database_engine


@pytest.fixture
def eval_config(tmp_path: Path) -> RAGLiteConfig:
    """Create a config with a database that contains a few evals."""
    config = RAGLiteConfig(
        db_url=f"duckdb:///{tmp_path / 'evals.db'}",
        llm="gpt-4o-mini",
        embedder="text-embedding-3-small",  # Its embedding dimension is known without an API call.
    )
    document = Document.from_text("A document to attach the evals to.")
    with Session(create_database_engine(config)) as session:
        session.add(document)
        session.add_all(
            Eval(
                id=f"eval-{i}",
                document_id=document.id,
                question=f"Question {i}?",
                ground_truth=f"Answer {i}.",
            )
            for i in range(6)
        )
        session.commit()
    return config


@dataclass
class FakeRAG:
    """A fake RAG that records the threads it runs in."""

    thread_ids: list[int] = field(default_factory=list)
    barrier: threading.Barrier | None = None


@pytest.fixture
def fake_rag(monkeypatch: pytest.MonkeyPatch) -> FakeRAG:
    """Replace retrieval and generation in `answer_evals` with a fake RAG."""
    pytest.importorskip("pandas")
    fake_rag = FakeRAG()

    def retrieve_context(query: str, *, config: RAGLiteConfig) -> list[ChunkSpan]:
        return []

    def add_context(
        user_prompt: str, context: list[ChunkSpan], *, config: RAGLiteConfig
    ) -> dict[str, str]:
        return {"role": "user", "content": user_prompt}

    def rag(messages: list[dict[str, str]], *, config: RAGLiteConfig) -> Iterator[str]:
        fake_rag.thread_ids.append(threading.get_ident())
        if fake_rag.barrier is not None:
            fake_rag.barrier.wait()
        # Let earlier questions finish later, so that answers complete out of order.
        question_index = int(messages[0]["content"].split()[1].rstrip("?"))
        time.sleep(0.01 * (6 - question_index))
        yield f"Answer to {messages[0]['content']}"

    monkeypatch.setattr("raglite._eval.retrieve_context", retrieve_context)
    monkeypatch.setattr("raglite._eval.add_context", add_context)
    monkeypatch.setattr("raglite._eval.rag", rag)
    return fake_rag


def test_answer_evals_parallel(eval_config: RAGLiteConfig, fake_rag: FakeRAG) -> None:
    """Test that evals are answered concurrently and that the answers preserve the eval order."""
    # Only release the fake RAG when two answers are being generated at the same time.
    fake_rag.barrier = threading.Barrier(2, timeout=10)
    answered_evals_df = answer_evals(num_evals=6, max_workers=2, config=eval_config)
    assert len(set(fake_rag.thread_ids)) == 2  # noqa: PLR2004
    assert answered_evals_df["answer"].tolist() == [
        f"Answer to {question}" for question in answered_evals_df["question"]
    ]
    assert answered_evals_df["ground_truth"].tolist() == [
        f"Answer {question.split()[1].rstrip('?')}." for question in answered_evals_df["question"]
    ]


def test_answer_evals_llama_cpp_python_is_sequential(
    eval_config: RAGLiteConfig, fake_rag: FakeRAG
) -> None:
    """Test that evals are answered sequentially with a local llama-cpp-python LLM."""
    config = RAGLiteConfig(
        db_url=eval_config.db_url,
        llm="llama-cpp-python/unsloth/Qwen3-4B-GGUF/*Q4_K_M.gguf@8192",
        embedder=eval_config.embedder,
    )
    answered_evals_df = answer_evals(num_evals=6, max_workers=4, config=config)
    assert len(set(fake_rag.thread_ids)) == 1
    assert len(answered_evals_df) == 6  # noqa: PLR2004
