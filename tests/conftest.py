"""Shared pytest fixtures using isolated temp storage and fast offline backends."""

from __future__ import annotations

from pathlib import Path

import pytest

from preppilot.api.state import AppContainer
from preppilot.config import Settings
from preppilot.retrieval.embeddings import LocalHashEmbedder
from preppilot.retrieval.reranker import LexicalReranker


@pytest.fixture
def temp_settings(tmp_path: Path) -> Settings:
    return Settings(
        preppilot_data_dir=str(tmp_path / "data"),
        groq_api_key="",
        preppilot_embedder="local_hash",
        preppilot_reranker="lexical",
        auto_fallback_local_models=True,
    )


@pytest.fixture
def container(temp_settings: Settings) -> AppContainer:
    return AppContainer.build(
        temp_settings,
        embedder=LocalHashEmbedder(dimension=384),
        reranker=LexicalReranker(),
    )


@pytest.fixture
def seeded_container(container: AppContainer) -> AppContainer:
    from scripts.seed_samples import generate_sample_pdfs

    created = generate_sample_pdfs(container.settings.sample_docs_dir)
    for subject, path in created["study_docs"]:
        container.ingestion.ingest_file(file_path=path, subject=subject)
    return container
