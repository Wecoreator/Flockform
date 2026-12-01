import os

import certifi

from flockform.crawler.db import configure_tls


def test_verified_tls_automatically_uses_public_ca_bundle(monkeypatch):
    monkeypatch.delenv('PGSSLROOTCERT', raising=False)
    configure_tls('postgresql://example.invalid/db?sslmode=verify-full')
    assert os.environ['PGSSLROOTCERT'] == certifi.where()


def test_explicit_ca_settings_are_preserved(monkeypatch):
    monkeypatch.setenv('PGSSLROOTCERT', 'custom.pem')
    configure_tls('postgresql://example.invalid/db?sslmode=verify-full')
    assert os.environ['PGSSLROOTCERT'] == 'custom.pem'
    monkeypatch.delenv('PGSSLROOTCERT')
    configure_tls('postgresql://example.invalid/db?sslmode=verify-full&sslrootcert=custom.pem')
    assert 'PGSSLROOTCERT' not in os.environ
