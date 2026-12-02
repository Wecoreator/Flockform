import json
import os
import subprocess
import sys
import zipfile
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from deploy_modules import load_deploy_module

setup = load_deploy_module("host_setup")
package = load_deploy_module("build_bundle").package


def test_dependency_timeout_reports_diagnostics_without_recommending_reinstall(monkeypatch):
    def timeout(command, **kwargs):
        assert kwargs["timeout"] == 120
        raise subprocess.TimeoutExpired(command, 120, stderr=b"torch import stack")

    monkeypatch.setattr(setup.subprocess, "run", timeout)
    with pytest.raises(RuntimeError, match="torch import stack") as error:
        setup.dependency_check(["python", "-c", "pass"], label="Probe", capture_output=True)
    assert "No dependencies were installed" in str(error.value)


@pytest.fixture
def fake_runtime(tmp_path, monkeypatch):
    archive = tmp_path / "source.zip"
    package(archive)
    python = tmp_path / "old-environment/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    calls, locks = [], []

    @contextmanager
    def lock(path, *, exclusive):
        locks.append(exclusive)
        yield

    monkeypatch.setattr(setup, "environment_lock", lock)
    monkeypatch.setattr(setup, "probe_dependencies", lambda state: [])
    monkeypatch.setattr(
        setup.subprocess,
        "check_output",
        lambda *a, **kw: json.dumps(dict(python=[3, 12], platform="linux", machine="x86_64", venv=True)),
    )

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(setup.subprocess, "run", run)
    return archive, python, calls, locks


def test_adopt_then_code_update_never_invokes_pip_or_recreates_environment(fake_runtime, tmp_path):
    archive, python, calls, locks = fake_runtime
    state = setup.prepare(archive, tmp_path, existing_python=python)
    first_release = Path(state["project"])
    stamp_file = python.parent.parent / "flockform-dependencies.json"
    original_stamp = stamp_file.read_text()
    with zipfile.ZipFile(archive) as source:
        files = {name: source.read(name) for name in source.namelist()}
    manifest = json.loads(files["manifest.json"])
    name = "flockform/crawler/worker/runner.py"
    files[name] += b"\n# Code-only release test.\n"
    manifest["files"][name] = sha256(files[name]).hexdigest()
    manifest["release"] = "new-test-release"
    files["manifest.json"] = json.dumps(manifest).encode()
    update = tmp_path / "update.zip"
    with zipfile.ZipFile(update, "w") as output:
        for name, data in files.items():
            output.writestr(name, data)
    updated = setup.prepare(update, tmp_path)
    assert updated["python"] == str(python)
    assert updated["project"] != state["project"] and first_release.is_dir()
    assert stamp_file.read_text() == original_stamp
    assert all(command[1] == "-c" for command in calls)
    assert locks == [False, False]
    assert setup.runtime_environment(updated)["PYTHONPATH"].split(os.pathsep)[0] == updated["project"]
    assert updated["project"] == str(tmp_path.resolve() / "releases" / Path(updated["project"]).name)
    assert (tmp_path / ".runtime/host-state.json").is_file()


def test_dependency_drift_refuses_silent_install(fake_runtime, tmp_path, monkeypatch):
    archive, python, calls, _ = fake_runtime
    monkeypatch.setattr(setup, "probe_dependencies", lambda state: ["numpy: locked version differs"])
    with pytest.raises(RuntimeError, match="--install-dependencies"):
        setup.prepare(archive, tmp_path, existing_python=python)
    assert calls == []


def test_explicit_dependency_update_is_exclusively_locked(fake_runtime, tmp_path, monkeypatch):
    archive, python, calls, locks = fake_runtime
    probes = iter([["torch: missing"], []])
    monkeypatch.setattr(setup, "probe_dependencies", lambda state: next(probes))
    setup.prepare(archive, tmp_path, existing_python=python, install_dependencies=True)
    assert locks == [True]
    assert any(command[-1].endswith("install.py") for command in calls)


def test_modified_existing_release_is_not_overwritten(fake_runtime, tmp_path):
    archive, _, _, _ = fake_runtime
    release, _ = setup.extract_release(archive, tmp_path)
    (release / "README.md").write_text("user changes")
    with pytest.raises(ValueError, match="Existing release was modified"):
        setup.extract_release(archive, tmp_path)


@pytest.mark.parametrize(
    "bad_name",
    [
        "../escape",
        "/escape",
        "flockform/.env",
        ".env",
        "elsewhere/file.py",
        "flockform/../../escape",
        r"flockform\escape",
    ],
)
def test_archive_rejects_unsafe_paths(fake_runtime, tmp_path, bad_name):
    archive, _, _, _ = fake_runtime
    with zipfile.ZipFile(archive) as source:
        files = {name: source.read(name) for name in source.namelist()}
    manifest = json.loads(files["manifest.json"])
    files[bad_name] = b"not safe"
    manifest["files"][bad_name] = sha256(files[bad_name]).hexdigest()
    files["manifest.json"] = json.dumps(manifest).encode()
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as output:
        for name, data in files.items():
            output.writestr(name, data)
    with pytest.raises(ValueError):
        setup.extract_release(bad, tmp_path)


def test_current_release_imports_override_old_installed_sources_without_install(tmp_path):
    archive = tmp_path / "source.zip"
    package(archive)
    release, manifest = setup.extract_release(archive, tmp_path)
    state = dict(
        project=str(release),
        python=sys.executable,
        model_cache=str(tmp_path / "models"),
        torch_index="https://download.pytorch.org/whl/cpu",
    )
    code = """
import json,flockform,flockform.crawler
print(json.dumps(dict(paths=[flockform.__file__,flockform.crawler.__file__])))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=state["project"],
        env=setup.runtime_environment(state),
        capture_output=True,
        text=True,
        check=True,
    )
    imported = json.loads(result.stdout)
    assert all(Path(path).is_relative_to(release) for path in imported["paths"])


def test_actual_dependency_probe_checks_markers_versions_and_cuda_build():
    import importlib.metadata

    import torch

    payload = dict(
        requirements="numpy==" + importlib.metadata.version("numpy") + '\nnot-a-real-package==1; python_version < "2"',
        torch={name: importlib.metadata.version(name).split("+")[0] for name in ("torch", "torchvision")},
        build="cpu" if torch.version.cuda is None else "cu" + torch.version.cuda.replace(".", ""),
    )
    result = subprocess.run(
        [sys.executable, "-c", setup.PROBE], input=json.dumps(payload), text=True, capture_output=True, check=True
    )
    assert json.loads(result.stdout) == []
    payload["requirements"] = "numpy==0.0.0"
    result = subprocess.run(
        [sys.executable, "-c", setup.PROBE], input=json.dumps(payload), text=True, capture_output=True, check=True
    )
    assert json.loads(result.stdout) == ["numpy: locked version differs"]


def test_virtual_environment_python_is_not_resolved_to_base_interpreter(fake_runtime, tmp_path, monkeypatch):
    archive, python, _, _ = fake_runtime
    original = Path.resolve

    def resolve(path, *args, **kwargs):
        assert path != python, "Resolving bin/python would lose pyvenv.cfg selection"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    state = setup.prepare(archive, tmp_path, existing_python=python)
    assert state["python"] == str(python)


@pytest.mark.skipif(os.name != "posix", reason="Linux flock integration requires POSIX")
def test_running_managed_process_blocks_dependency_upgrade(tmp_path):
    lock = tmp_path / "dependencies.lock"
    code = """
import fcntl,sys
handle=open(sys.argv[1], 'a')
fcntl.flock(handle, fcntl.LOCK_SH)
print('ready',flush=True)
input()
"""
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(lock)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        assert child.stdout.readline().strip() == "ready"
        with pytest.raises(RuntimeError, match="Environment is in use"):
            with setup.environment_lock(lock, exclusive=True):
                pytest.fail("Dependency update entered a running worker environment")
        with setup.environment_lock(lock, exclusive=False):
            pass  # Code-only source updates are safe while the old release runs.
    finally:
        child.communicate("\n", timeout=10)


def worker_state(tmp_path):
    (tmp_path / ".runtime").mkdir(parents=True)
    return dict(
        root=str(tmp_path),
        project=str(tmp_path / "release"),
        python=str(tmp_path / "venv/bin/python"),
        model_cache=str(tmp_path / "models"),
        lock=str(tmp_path / ".runtime/dependencies.lock"),
        env_file=str(tmp_path / ".runtime/.env"),
        log=str(tmp_path / ".runtime/worker.log"),
        torch_index="https://download.pytorch.org/whl/cpu",
    )


def test_start_launches_one_detached_worker_with_extra_flags_and_refuses_a_second(tmp_path, monkeypatch):
    state = worker_state(tmp_path)
    launched = []

    class Process:
        pid = 4242

    def popen(command, **kwargs):
        launched.append((command, kwargs))
        return Process()

    monkeypatch.setattr(setup.subprocess, "Popen", popen)
    monkeypatch.setattr(setup.os, "kill", lambda pid, sig: None)
    assert setup.start_worker(state, "area1", device="cuda", extra=["--timings"]) == 4242
    command, kwargs = launched[0]
    assert command[-6:] == ["worker", "--area", "area1", "--device", "cuda", "--timings"]
    assert kwargs["start_new_session"] is True and kwargs["cwd"] == state["project"]
    assert json.loads((tmp_path / ".runtime/worker.json").read_text())["pid"] == 4242
    with pytest.raises(RuntimeError, match="already running"):
        setup.start_worker(state, "area1")
    assert len(launched) == 1


@pytest.mark.parametrize("drains", [True, False])
def test_stop_asks_for_a_graceful_exit_and_never_force_kills(tmp_path, monkeypatch, drains):
    state = worker_state(tmp_path)
    events, alive = [], iter([4242, 4242, None] if drains else [4242] * 100)
    monkeypatch.setattr(setup, "worker_pid", lambda state: next(alive))
    monkeypatch.setattr(setup.os, "kill", lambda pid, sig: events.append((pid, sig)))
    monkeypatch.setattr(setup.time, "sleep", lambda seconds: None)
    clock = iter(range(0, 10000, 100))
    monkeypatch.setattr(setup.time, "monotonic", lambda: next(clock))
    if drains:
        setup.stop_worker(state)
    else:
        with pytest.raises(RuntimeError, match="not killed"):
            setup.stop_worker(state)
    assert events == [(4242, setup.signal.SIGTERM)]


def test_command_line_interface_exposes_the_documented_commands():
    parser = setup.build_parser()
    assert parser.parse_args(["prepare", "--bundle", "b.zip", "--install-dependencies"]).install_dependencies
    assert parser.parse_args(["map", "--profile", "areas/x.yaml"]).profile == "areas/x.yaml"
    args = parser.parse_args(["start", "--area", "ID", "--device", "cuda", "--", "--timings"])
    assert (args.area, args.device, args.worker_args) == ("ID", "cuda", ["--", "--timings"])
    assert parser.parse_args(["status"]).command == "status"
    assert setup.DEFAULT_ROOT == "~/flockform-crawler"
