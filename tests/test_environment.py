import os
from unittest.mock import patch

from flockform.environment import load_project_environment


def test_root_env_takes_precedence_over_legacy_and_interpolates(tmp_path):
    (tmp_path / "flockform").mkdir()
    (tmp_path / "flockform/.env").write_text("DATABASE_URL=legacy\nFLOCKFORM_MAX_RADIUS_KM=2\n")
    (tmp_path / ".env").write_text("DATABASE_URL=project\nTEST_DATABASE_COPY=${DATABASE_URL}\nFLOCKFORM_MAX_RADIUS_KM=7\n")
    with patch.dict(os.environ, {}, clear=True):
        load_project_environment(tmp_path)
        assert os.environ["DATABASE_URL"] == "project"
        assert os.environ["TEST_DATABASE_COPY"] == "project"
        assert os.environ["FLOCKFORM_MAX_RADIUS_KM"] == "7"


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
