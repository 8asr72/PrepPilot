"""CLI benchmark comparing vector-only, BM25, hybrid RRF, and hybrid+rerank retrieval."""

from __future__ import annotations

import json

from preppilot.api.state import AppContainer
from preppilot.config import Settings
from scripts.seed_samples import generate_sample_pdfs


def main() -> None:
    cfg = Settings()
    container = AppContainer.build(cfg)

    if not container.store.list_documents():
        print("No documents indexed yet; seeding sample technical PDFs...")
        created = generate_sample_pdfs(cfg.sample_docs_dir)
        for subject, path in created["study_docs"]:
            container.ingestion.ingest_file(file_path=path, subject=subject)

    run = container.benchmark.run(
        name="CLI Retrieval Comparison",
        top_k=5,
        include_rag_quality=True,
        use_ragas=False,
    )
    print(json.dumps(run["summary"], indent=2))


if __name__ == "__main__":
    main()
