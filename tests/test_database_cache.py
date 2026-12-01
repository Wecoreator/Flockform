from unittest.mock import patch

import psycopg
import pytest

from flockform.storage.database import ExtractionStore


def test_unreachable_database_fails_fast_with_actionable_error():
    with patch("flockform.storage.database.psycopg.connect", side_effect=psycopg.OperationalError("unreachable")) as connect:
        with pytest.raises(ConnectionError, match="DATABASE_URL host, port and credentials"):
            ExtractionStore("postgresql://localhost:5433/graffiti_results")
        assert connect.call_count == 2
        assert all(call.kwargs["connect_timeout"] == 5 for call in connect.call_args_list)
