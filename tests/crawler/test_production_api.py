from fastapi.testclient import TestClient

from flockform.crawler.monitoring.api import public


def test_dashboard_does_not_leak_credentials_or_allow_unauthenticated_data(monkeypatch):
    monkeypatch.setenv("MANAGEMENT_TOKEN", "private-test-token")
    client = TestClient(public)
    assert client.get("/").status_code == 200
    assert "private-test-token" not in client.get("/").text
    assert client.get("/private/api/status").status_code == 401
    assert client.get("/private/api/status", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_reference_metadata_drops_expiring_urls_and_access_tokens():
    from flockform.crawler.discovery.mapillary import sanitize

    value = sanitize(
        {"id": "123", "thumb_2048_url": "signed-secret", "access_token": "secret", "paging": {"next": "secret"}}
    )
    assert value == {"id": "123"}
