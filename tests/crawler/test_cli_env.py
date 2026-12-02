import pytest

from flockform.crawler.cli import main


def test_cli_loads_local_dotenv_without_overriding_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("MAPILLARY_ACCESS_TOKEN", "injected")
    (tmp_path / ".env").write_text(
        "DATABASE_URL=postgresql://example.invalid/test\nMAPILLARY_ACCESS_TOKEN=file-value\n"
    )
    monkeypatch.setattr("sys.argv", ["graffiti", "--help"])
    with pytest.raises(SystemExit) as exit:
        main()
    assert exit.value.code == 0
    import os

    assert os.environ["DATABASE_URL"] == "postgresql://example.invalid/test"
    assert os.environ["MAPILLARY_ACCESS_TOKEN"] == "injected"


def test_worker_device_override_is_passed_without_changing_saved_policy(monkeypatch):
    from flockform.crawler import cli
    from flockform.crawler.worker import runner as worker

    calls = []
    monkeypatch.setattr(cli.db, "initialize", lambda: None)
    monkeypatch.setattr(cli, "area_id", lambda value: "saved-area")
    monkeypatch.setattr(worker, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr("sys.argv", ["graffiti", "worker", "--area", "test", "--device", "cpu", "--limit", "1"])
    cli.main()
    assert calls == [(("saved-area",), {"region": None, "limit": 1, "device_override": "cpu"})]


def test_worker_timing_option_is_scoped_and_keeps_saved_policy(monkeypatch):
    from contextlib import contextmanager

    from flockform.crawler import cli
    from flockform.crawler.worker import runner as worker
    from flockform.crawler.worker import timings

    calls = []

    @contextmanager
    def enabled(every):
        calls.append(("enter", every))
        yield
        calls.append(("exit", every))

    monkeypatch.setattr(cli.db, "initialize", lambda: None)
    monkeypatch.setattr(cli, "area_id", lambda value: "saved-area")
    monkeypatch.setattr(timings, "enabled", enabled)
    monkeypatch.setattr(worker, "run", lambda *args, **kwargs: calls.append(("run", args, kwargs)))
    monkeypatch.setattr(
        "sys.argv",
        [
            "graffiti",
            "worker",
            "--area",
            "test",
            "--device",
            "cuda",
            "--limit",
            "150",
            "--timings",
            "--timings-every",
            "50",
        ],
    )
    cli.main()
    assert calls == [
        ("enter", 50),
        ("run", ("saved-area",), dict(region=None, limit=150, device_override="cuda")),
        ("exit", 50),
    ]


@pytest.mark.parametrize(
    "flags,expected",
    [
        (["--optimize-io"], dict(rate_limit=True, pipeline_writes=True)),
        (["--optimize-rate-limit"], dict(rate_limit=True, pipeline_writes=False)),
        (["--pipeline-writes"], dict(rate_limit=False, pipeline_writes=True)),
    ],
)
def test_io_options_are_opt_in_and_timings_wrap_them_last(monkeypatch, flags, expected):
    from contextlib import contextmanager

    from flockform.crawler import cli
    from flockform.crawler.worker import io_optimizations, timings
    from flockform.crawler.worker import runner as worker

    calls = []

    @contextmanager
    def optimize(**kwargs):
        calls.append(("io", kwargs))
        yield
        calls.append("io exit")

    @contextmanager
    def measure(every):
        calls.append(("timings", every))
        yield
        calls.append("timings exit")

    monkeypatch.setattr(cli.db, "initialize", lambda: None)
    monkeypatch.setattr(cli, "area_id", lambda value: "saved-area")
    monkeypatch.setattr(io_optimizations, "enabled", optimize)
    monkeypatch.setattr(timings, "enabled", measure)
    monkeypatch.setattr(worker, "run", lambda *args, **kwargs: calls.append("run"))
    monkeypatch.setattr("sys.argv", ["graffiti", "worker", "--area", "test", "--timings", *flags])
    cli.main()
    assert calls == [("io", expected), ("timings", 100), "run", "timings exit", "io exit"]


def test_run_accepts_a_device_override_for_cuda_areas_on_cpu_hosts():
    from flockform.crawler.cli import _build_parser

    args = _build_parser().parse_args(["run", "--area", "berlin-ring", "--device", "cpu"])
    assert args.command == "run" and args.device == "cpu"
    assert _build_parser().parse_args(["run"]).device is None
