from unittest.mock import patch
import os
import pytest

from flockform.environment import load_project_environment
from flockform.web.settings import WebSettings


def test_root_env_takes_precedence_over_legacy_and_interpolates(tmp_path):
    (tmp_path / "flockform").mkdir()
    (tmp_path / "flockform/.env").write_text("DATABASE_URL=legacy\nWEB_CACHE_DAYS=2\n")
    (tmp_path / ".env").write_text("DATABASE_URL=project\nTEST_DATABASE_COPY=${DATABASE_URL}\nWEB_CACHE_DAYS=7\n")
    with patch.dict(os.environ, {}, clear=True):
        load_project_environment(tmp_path)
        assert os.environ["DATABASE_URL"] == "project"
        assert os.environ["TEST_DATABASE_COPY"] == "project"
        assert os.environ["WEB_CACHE_DAYS"] == "7"


def test_explicit_environment_is_never_overwritten(tmp_path):
    (tmp_path / ".env").write_text("DATABASE_URL=project\nTEST_DATABASE_COPY=${DATABASE_URL}\n")
    with patch.dict(os.environ, {"DATABASE_URL": "explicit"}, clear=True):
        load_project_environment(tmp_path)
        assert os.environ["DATABASE_URL"] == "explicit"
        assert os.environ["TEST_DATABASE_COPY"] == "explicit"


def test_legacy_env_still_works_without_root_env(tmp_path):
    (tmp_path / "flockform").mkdir()
    (tmp_path / "flockform/.env").write_text("DATABASE_URL=legacy\n")
    with patch.dict(os.environ, {}, clear=True):
        load_project_environment(tmp_path)
        assert os.environ["DATABASE_URL"] == "legacy"


@pytest.mark.parametrize("dsn", [
    "postgresql://user:password@localhost:5432/graffiti_results",
    "postgres://user:password@remote.example:5432/graffiti_results?sslmode=require",
])
def test_web_uses_single_database_url(dsn):
    with patch.dict(os.environ, {"DATABASE_URL": dsn}, clear=True), \
            patch("flockform.environment.load_project_environment"):
        assert WebSettings.from_environment().database_url == dsn


@pytest.mark.parametrize("dsn", ["host=localhost dbname=test", "https://example.com/db",
                                  "postgresql://localhost", "postgresql:///db"])
def test_web_requires_postgresql_url(dsn):
    with pytest.raises(ValueError, match="DATABASE_URL"):
        WebSettings(dsn)


def test_web_requires_database_url():
    with patch.dict(os.environ, {}, clear=True), patch("flockform.environment.load_project_environment"):
        with pytest.raises(ValueError, match="DATABASE_URL is required"):
            WebSettings.from_environment()
