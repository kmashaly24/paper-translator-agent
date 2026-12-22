def test_metrics_endpoint_exposes_prometheus_text(client) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "http_requests_total" in response.text
    assert "text/plain" in response.headers["content-type"]
