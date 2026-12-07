from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_observability_metrics_endpoint_returns_expected_structure() -> None:
    client = TestClient(app)
    resp = client.get("/api/settings/metrics", params={"limit": 10})
    assert resp.status_code == 200
    body = resp.json()
    overview = body["overview"]
    for key in (
        "total_turns",
        "total_llm_calls",
        "total_input_tokens",
        "total_output_tokens",
        "total_tokens",
        "avg_llm_latency_ms",
        "p95_llm_latency_ms",
        "total_api_calls",
        "api_success_rate",
        "avg_api_latency_ms",
        "self_correction_count",
        "fallback_count",
        "avg_context_tokens",
        "avg_context_window",
        "avg_memory_tokens",
        "avg_context_utilization_pct",
    ):
        assert key in overview
    assert overview["avg_context_window"] > 0
    assert isinstance(body["model_breakdown"], list)
    assert isinstance(body["operation_breakdown"], list)
    assert isinstance(body["conversations"], list)
    assert isinstance(body["turns"], list)
    for t in body["turns"]:
        assert "peak_prompt_tokens" in t
        assert "model_context_window" in t
    # Never expose sensitive fields
    raw_text = resp.text.lower()
    assert "auth_token" not in raw_text
    assert "p6_password" not in raw_text
