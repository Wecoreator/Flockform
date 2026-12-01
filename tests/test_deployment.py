"""Container boundaries, managed-schema startup, and credential-safe entry points."""
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import unquote, urlsplit

import pytest
import yaml

from flockform.config import load_pipeline_config
from flockform.database import ExtractionStore, processing_version
from flockform.deployment.bootstrap import initialize
from flockform.deployment.run import database_url, main

ROOT = Path(__file__).resolve().parents[1]


def pg_environment():
    return {"PGHOST": "db", "PGDATABASE": "graffiti_results", "PGUSER": "graffiti_ingestion",
            "PGPASSWORD": "a secret:@/?#%with punctuation", "PGPORT": "5432"}


def test_passwords_are_uri_encoded_not_interpolated_raw():
    env = pg_environment()
    uri = urlsplit(database_url(env))
    assert uri.hostname == "db" and uri.port == 5432
    assert unquote(uri.password) == env["PGPASSWORD"]
    assert uri.path == "/graffiti_results"
    assert env["PGPASSWORD"] not in database_url(env)


def test_ipv6_and_sslmode():
    env = {**pg_environment(), "PGHOST": "::1", "PGSSLMODE": "verify-full"}
    uri = urlsplit(database_url(env))
    assert uri.hostname == "::1" and uri.query == "sslmode=verify-full"


@pytest.mark.parametrize("change", [{"PGPASSWORD": ""}, {"PGDATABASE": "wrong/name"},
                                   {"PGPORT": "0"}, {"PGSSLMODE": "invalid"}])
def test_bad_connection_environment_is_rejected(change):
    with pytest.raises(ValueError):
        database_url({**pg_environment(), **change})


def test_container_exec_preserves_arguments_and_never_prints_secrets(capsys):
    import os
    args = ["python", "-m", "flockform.ingestion_worker", "/app/data/images/one photo.jpg"]
    with patch.dict(os.environ, pg_environment(), clear=True), patch("os.execvp") as execute:
        main(args)
        execute.assert_called_once_with("python", args)
        assert os.environ["DATABASE_SCHEMA_MANAGED"] == "1"
        assert os.environ["DATABASE_URL"] == database_url(pg_environment())
    assert capsys.readouterr().out == ""


def test_managed_store_never_creates_database_or_schema():
    conn = Mock()
    conn.execute.side_effect = [Mock(fetchone=Mock(return_value=(None,))),
                                Mock(fetchone=Mock(return_value=(True,)))]
    with patch.dict("os.environ", {"DATABASE_SCHEMA_MANAGED": "1"}):
        with patch("flockform.database.psycopg.connect", return_value=conn) as connect:
            with patch.object(ExtractionStore, "_connect_or_create") as create:
                with patch.object(ExtractionStore, "_ensure_schema") as ensure:
                    store = ExtractionStore("postgresql://unused/test")
    create.assert_not_called()
    ensure.assert_not_called()
    connect.assert_called_once_with("postgresql://unused/test", autocommit=True, connect_timeout=5)
    assert store.conn is conn


def test_missing_managed_schema_closes_connection():
    conn = Mock()
    conn.execute.side_effect = [Mock(fetchone=Mock(return_value=(None,))),
                                Mock(fetchone=Mock(return_value=(False,)))]
    with patch("flockform.database.psycopg.connect", return_value=conn):
        with pytest.raises(RuntimeError, match="init service"):
            ExtractionStore("postgresql://unused/test", initialize_schema=False)
    conn.close.assert_called_once()


def test_container_device_override_does_not_change_extraction_fingerprint():
    with patch.dict("os.environ", {"BIREFNET_DEVICE": "cpu"}):
        cpu, _ = load_pipeline_config(ROOT / "flockform/config.yaml")
    with patch.dict("os.environ", {"BIREFNET_DEVICE": "cuda"}):
        gpu, _ = load_pipeline_config(ROOT / "flockform/config.yaml")
    assert cpu.birefnet.device == "cpu" and gpu.birefnet.device == "cuda"
    assert processing_version(cpu) == processing_version(gpu)


class FakeAdmin:
    info = SimpleNamespace(dbname="test")

    def __init__(self, *, legacy=False, privileged=False, unsafe=False):
        self.queries = []
        self.legacy, self.privileged, self.unsafe = legacy, privileged, unsafe

    def execute(self, query, params=None):
        text = query.as_string() if hasattr(query, "as_string") else str(query)
        self.queries.append(text)
        result = None
        if "SELECT to_regclass('processed_images')" in text:
            result = ("processed_images" if self.legacy else None,)
        elif "FROM pg_roles WHERE rolname" in text:
            result = (True,) if self.privileged else None
        elif "SELECT has_any_column_privilege" in text:
            result = (self.unsafe,)
        return Mock(fetchone=Mock(return_value=result))


def passwords():
    return {"graffiti_ingestion": "i" * 64, "graffiti_web": "w" * 64,
            "graffiti_synthesis": "s" * 64}


def test_bootstrap_rejects_placeholder_or_reused_passwords():
    bad = {**passwords(), "graffiti_web": "CHANGE_ME"}
    with pytest.raises(ValueError):
        initialize(FakeAdmin(), bad)
    with pytest.raises(ValueError, match="different"):
        initialize(FakeAdmin(), {key: "x" * 64 for key in passwords()})


def test_bootstrap_grants_web_no_originals_or_admin_privileges():
    conn = FakeAdmin()
    initialize(conn, passwords())
    grants = [q for q in conn.queries if q.strip().startswith("GRANT") and "graffiti_web" in q]
    assert grants
    assert not any("original_assets" in q or "original_filename" in q or "photo_sources" in q for q in grants)
    assert not any("SUPERUSER" in q and "NOSUPERUSER" not in q for q in conn.queries)
    assert any("CREATE EXTENSION IF NOT EXISTS postgis" in q for q in conn.queries)
    assert not any("DROP" in q for q in conn.queries)


@pytest.mark.parametrize("kwargs", [{"legacy": True}, {"privileged": True}, {"unsafe": True}])
def test_bootstrap_refuses_unsafe_existing_state(kwargs):
    with pytest.raises(RuntimeError):
        initialize(FakeAdmin(**kwargs), passwords())


def test_compose_keeps_sources_and_admin_credentials_out_of_web():
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text())
    services = compose["services"]
    assert set(services) == {"db", "init", "api", "ingestion", "synthesis"}
    assert "ports" not in services["db"]
    for name in ("api",):
        service = services[name]
        assert service["environment"]["PGUSER"] == "graffiti_web"
        assert "POSTGRES_PASSWORD" not in str(service["environment"])
        assert service["depends_on"]["init"]["condition"] == "service_completed_successfully"
        assert service["read_only"] is True
        assert all("images" not in str(v) and "model_cache" not in str(v) for v in service["volumes"])
    private = services["ingestion"]
    source = next(v for v in private["volumes"] if isinstance(v, dict))
    assert source["read_only"] is True and source["bind"]["create_host_path"] is False
    assert private["environment"]["PGUSER"] == "graffiti_ingestion"
    assert services["synthesis"]["environment"]["PGUSER"] == "graffiti_synthesis"


def test_gpu_override_only_requests_gpu_for_ingestion():
    gpu = yaml.safe_load((ROOT / "compose.gpu.yaml").read_text())
    assert set(gpu["services"]) == {"ingestion"}
    assert gpu["services"]["ingestion"]["environment"]["BIREFNET_DEVICE"] == "cuda"
    assert "cu126" in gpu["services"]["ingestion"]["build"]["args"]["PYTORCH_INDEX"]


def test_setup_script_generates_private_credentials_without_overwriting(tmp_path):
    powershell = shutil.which("powershell")
    if not powershell:
        pytest.skip("Windows PowerShell is not installed")
    scripts = tmp_path / "docker"
    scripts.mkdir()
    script = scripts / "setup-env.ps1"
    shutil.copyfile(ROOT / "docker/setup-env.ps1", script)
    shutil.copyfile(ROOT / ".env.docker.example", tmp_path / ".env.docker.example")
    existing_local = tmp_path / ".env"
    existing_local.write_text("DATABASE_URL=existing-user-configuration\n")
    command = [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    created = (tmp_path / ".env.docker").read_text()
    values = dict(line.split("=", 1) for line in created.splitlines() if line and not line.startswith("#"))
    secret_keys = ["POSTGRES_PASSWORD", "INGESTION_DB_PASSWORD", "WEB_DB_PASSWORD",
                   "SYNTHESIS_DB_PASSWORD", "WEB_RATE_LIMIT_SECRET"]
    assert all(len(values[key]) == 64 and int(values[key], 16) > 0 for key in secret_keys)
    assert len({values[key] for key in secret_keys}) == len(secret_keys)
    assert all(values[key] not in result.stdout for key in secret_keys)
    assert existing_local.read_text() == "DATABASE_URL=existing-user-configuration\n"
    again = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert again.returncode != 0
    assert (tmp_path / ".env.docker").read_text() == created
