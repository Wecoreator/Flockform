from contextlib import nullcontext
from io import StringIO

from rich.console import Console

from flockform.crawler.config import Config
from flockform.crawler.discovery import mapping
from flockform.crawler.discovery.mapping_console import MappingConsole


def test_registration_batches_all_cells_and_announces_work(monkeypatch):
    statements = []
    messages = []

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def transaction(self):
            return nullcontext()

        def execute(self, sql, params):
            statements.append((sql, params))

    monkeypatch.setattr(mapping.db, "connect", lambda: Conn())
    config = Config.model_validate({"area": {"name": "test", "bbox": [2, 48, 2.02, 48.02]}})
    mapping.register(config, notify=messages.append)
    assert len(statements) == 2  # Area + all initial task cells, not one per cell.
    assert len(statements[1][1][1].obj) == len(mapping.tile_cells(config))
    assert all("tile" in r["payload"] for r in statements[1][1][1].obj)
    payloads = [r["payload"] for r in statements[1][1][1].obj]
    assert all(p["selection_version"] == 3 for p in payloads)
    assert all(p["metadata_budget"] is None and p["gpu_budget"] is None for p in payloads)
    assert "one database batch" in messages[0]


def test_console_reports_durable_counts_without_a_terminal():
    stream = StringIO()
    progress = MappingConsole()
    progress.console = Console(file=stream, force_terminal=False)

    class Rows:
        def fetchall(self):
            return [{"status": "done", "n": 2}, {"status": "retry", "n": 1}]

        def fetchone(self):
            return {"n": 1234}

    class Conn:
        def execute(self, *args):
            return Rows()

    progress.refresh(Conn(), "area")
    text = stream.getvalue()
    assert "Cells 2/3" in text
    assert "1,234" in text
    assert "retry 1" in text
