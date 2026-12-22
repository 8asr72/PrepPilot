"""Unit and API tests for Prefix Trie autocomplete and general AI fallback toggle."""

from __future__ import annotations

from fastapi.testclient import TestClient

from preppilot.api.main import create_app
from preppilot.api.state import AppContainer
from preppilot.llm.groq_client import LLMResponse
from preppilot.rag.autocomplete import PrefixTrie


def test_prefix_trie_ranking_and_history_priority() -> None:
    trie = PrefixTrie()
    trie.insert("explain python libraries", source="seed", count=1, last_used_ts=1.0)
    trie.insert("explain python frameworks", source="seed", count=2, last_used_ts=2.0)
    trie.insert("explain python and concepts?", source="history", count=1, last_used_ts=5.0)

    hist = trie.prefix_search("explain python", source_filter="history", limit=3)
    assert len(hist) == 1
    assert hist[0].text == "explain python and concepts?"

    preds = trie.prefix_search("explain python", source_filter="non_history", limit=3)
    assert [p.text for p in preds[:2]] == [
        "explain python frameworks",
        "explain python libraries",
    ]


def test_autocomplete_engine_history_first_and_caching(container: AppContainer) -> None:
    container.autocomplete.record_query("explain python and concepts?")
    suggestions = container.autocomplete.suggest("explain python", limit=3)

    assert len(suggestions) == 3
    assert suggestions[0]["source"] == "history"
    assert suggestions[0]["text"] == "explain python and concepts?"
    assert suggestions[1]["source"] != "history"
    assert suggestions[2]["source"] != "history"
    assert container.autocomplete.stats["cache_entries"] == 1

    # Cache hit returns identical items
    cached = container.autocomplete.suggest("explain python", limit=3)
    assert cached == suggestions


def test_suggestions_endpoint_and_general_ai_fallback(seeded_container: AppContainer) -> None:
    app = create_app(seeded_container)
    with TestClient(app) as client:
        # Record a question through /api/chat/ask
        ask_resp = client.post(
            "/api/chat/ask",
            json={
                "question": "explain python and concepts?",
                "mode": "hybrid_rrf_rerank",
                "top_k": 3,
                "allow_general_knowledge": False,
            },
        )
        assert ask_resp.status_code == 200

        sug_resp = client.get("/api/chat/suggestions", params={"q": "explain python", "limit": 3})
        assert sug_resp.status_code == 200
        items = sug_resp.json()["suggestions"]
        assert len(items) == 3
        assert items[0]["source"] == "history"
        assert items[0]["text"] == "explain python and concepts?"

        # Strict mode abstains on off-topic question
        strict = client.post(
            "/api/chat/ask",
            json={
                "question": "What is Docker containerization compared to a virtual machine?",
                "allow_general_knowledge": False,
            },
        ).json()
        assert strict["source_mode"] == "notes_missing"
        assert strict["insufficient_context"] is True

        # With allow_general_knowledge=True and no Groq key, explains key requirement cleanly
        no_key = client.post(
            "/api/chat/ask",
            json={
                "question": "What is Docker containerization compared to a virtual machine?",
                "allow_general_knowledge": True,
            },
        ).json()
        assert no_key["source_mode"] == "notes_missing"
        assert "GROQ_API_KEY" in no_key["answer"]

        # With Groq mocked configured, fallback answers cleanly with source_mode='general_ai'
        seeded_container.llm.api_key = "test-key"
        seeded_container.llm.generate = lambda **kwargs: LLMResponse(  # type: ignore[method-assign]
            text="From general AI knowledge: Docker shares the host OS kernel while VMs run separate guest kernels.",
            model="openai/gpt-oss-120b",
            provider="groq",
            latency_ms=12.0,
        )
        fallback = client.post(
            "/api/chat/ask",
            json={
                "question": "What is Docker containerization compared to a virtual machine?",
                "allow_general_knowledge": True,
            },
        ).json()
        assert fallback["source_mode"] == "general_ai"
        assert fallback["citations"] == []
        assert "Docker" in fallback["answer"]
