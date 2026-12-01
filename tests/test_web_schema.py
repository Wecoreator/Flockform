from unittest.mock import MagicMock

import pytest

from flockform.web.schema import SCHEMA_SQL, ensure_web_schema


def test_existing_tables_do_not_trigger_ddl():
    conn = MagicMock()
    conn.execute.return_value.fetchone.return_value = ('web_generations', 'web_rate_limits')
    ensure_web_schema(conn)
    assert conn.execute.call_count == 1
    conn.transaction.assert_called_once()


@pytest.mark.parametrize('present', [(None, None), ('web_generations', None), (None, 'web_rate_limits')])
def test_missing_tables_are_created_in_transaction_without_destructive_sql(present):
    conn = MagicMock()
    conn.execute.return_value.fetchone.return_value = present
    ensure_web_schema(conn)
    commands = [call.args[0] for call in conn.execute.call_args_list]
    assert 'SELECT pg_advisory_xact_lock(712438902)' in commands
    assert commands[-1] == SCHEMA_SQL
    assert 'CREATE TABLE IF NOT EXISTS' in SCHEMA_SQL
    assert not any(word in SCHEMA_SQL.upper().split() for word in ('DROP', 'DELETE', 'TRUNCATE', 'UPDATE', 'ALTER'))
    conn.transaction.return_value.__exit__.assert_called_once_with(None, None, None)


def test_creation_failure_is_not_hidden():
    conn = MagicMock()
    conn.execute.return_value.fetchone.return_value = (None, None)

    def execute(query):
        if query == SCHEMA_SQL:
            raise RuntimeError('permission denied')
        return MagicMock(fetchone=lambda: (None, None))

    conn.execute.side_effect = execute
    with pytest.raises(RuntimeError, match='permission denied'):
        ensure_web_schema(conn)
    assert conn.transaction.return_value.__exit__.call_args.args[0] is RuntimeError
