"""Set up and run a Flockform crawler worker on any Linux/POSIX GPU host, typically over SSH.

Standard library only. The host keeps immutable releases extracted from a bundle built with
deploy/build_bundle.py, plus one persistent virtual environment that is reused as long as the
dependency fingerprint is unchanged, so code-only updates never run pip.

    python host_setup.py prepare --bundle crawler-bundle.zip [--install-dependencies]
    python host_setup.py map --profile areas/example.yaml
    python host_setup.py start --area AREA_ID [--device cuda]
    python host_setup.py status [--area AREA_ID]
    python host_setup.py stop

Layout under --root (default ~/flockform-crawler):
    releases/<id>/                 immutable extracted bundles
    .runtime/venv/                 persistent virtual environment
    .runtime/host-state.json       current release, interpreter and paths
    .runtime/.env                  DATABASE_URL, MAPILLARY_ACCESS_TOKEN, ... (create it yourself)
    .runtime/worker.log            output of the background worker

prepare never maps, starts a worker or touches credentials.
"""

import argparse
import json
import os
import runpy
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path, PurePosixPath

DEFAULT_ROOT = "~/flockform-crawler"
DEFAULT_TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
STATE_NAME = "host-state.json"
SUPPORTED_PYTHON = ([3, 12], [3, 13])
TOP_LEVEL = {"pyproject.toml", "README.md", "LICENSE", "flockform", "areas", "deploy", "docs"}
REQUIRED_FILES = {"pyproject.toml", "deploy/install.py", "deploy/constraints.txt", "flockform/__init__.py"}


def atomic_json(path: str | Path, value: object) -> None:
    """Write JSON so readers see either the old or the new file, never a partial one."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + "-", suffix=".tmp", delete=False
    ) as handle:
        temp = Path(handle.name)
        handle.write(json.dumps(value, indent=2))
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def environment_lock(path: str | Path, *, exclusive: bool):
    """Shared lock for running workers, exclusive lock for dependency changes."""
    if os.name != "posix":
        raise RuntimeError("The host setup helper requires Linux/POSIX")
    import fcntl

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a") as handle:
        try:
            fcntl.flock(handle, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Environment is in use. Stop its worker before changing dependencies.") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def extract_release(archive_path: str | Path, root: str | Path) -> tuple[Path, dict]:
    """Verify a bundle against its manifest and extract it into ``root/releases/<id>``."""
    root = Path(root).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate archive entries")
        if sum(info.file_size for info in archive.infolist()) > 64 * 1024**2:
            raise ValueError("Source archive unexpectedly large")
        manifest_bytes = archive.read("manifest.json")
        manifest = json.loads(manifest_bytes)
        files = manifest["files"]
        if set(archive.namelist()) != set(files) | {"manifest.json"}:
            raise ValueError("Archive does not match its source manifest")
        if not REQUIRED_FILES <= set(files):
            raise ValueError("Incomplete source bundle")
        release = root / "releases" / sha256(manifest_bytes).hexdigest()[:20]
        contents = {}
        for name, digest in files.items():
            relative = PurePosixPath(name)
            if (
                not relative.parts
                or relative.is_absolute()
                or ".." in relative.parts
                or "\\" in name
                or ":" in name
                or relative.parts[0] not in TOP_LEVEL
            ):
                raise ValueError("Unsafe archive path")
            if relative.name.startswith(".env"):
                raise ValueError("Credentials do not belong in a source archive")
            data = archive.read(name)
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Corrupt archive file: {name}")
            contents[name] = data
        if release.exists():
            for name, digest in files.items():
                path = release / name
                if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Existing release was modified: {name}; use a fresh release")
        else:
            release.mkdir(parents=True)
            for name, data in contents.items():
                path = release / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            (release / "manifest.json").write_bytes(manifest_bytes)
    return release, manifest


def dependency_fingerprint(project: str | Path, index: str, interpreter: dict) -> str:
    """Hash of everything that decides which packages the venv needs; code changes do not alter it."""
    import tomllib

    project = Path(project)
    metadata = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    value = dict(
        format=2,
        constraints=sha256((project / "deploy/constraints.txt").read_bytes()).hexdigest(),
        dependencies={key: metadata.get(key) for key in ("dependencies", "optional-dependencies", "requires-python")},
        torch_index=index,
        interpreter=interpreter,
    )
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def runtime_environment(state: dict) -> dict:
    """Environment for subprocesses: the release on PYTHONPATH, the venv first on PATH, no colour output."""
    env = os.environ.copy()
    project = Path(state["project"])
    env["PYTHONPATH"] = os.pathsep.join([str(project)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["PATH"] = str(Path(state["python"]).parent) + os.pathsep + env.get("PATH", "")
    env["VIRTUAL_ENV"] = str(Path(state["python"]).parent.parent)
    env["PYTHONNOUSERSITE"] = "1"
    env["NO_COLOR"] = "1"
    env.pop("FORCE_COLOR", None)
    env.pop("CLICOLOR_FORCE", None)
    env.setdefault("HF_HOME", state["model_cache"])
    env["PYTORCH_INDEX"] = state["torch_index"]
    return env


PROBE = r"""
import faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(60, repeat=False)
import importlib.metadata as metadata
import json, sys
try:
    from packaging.requirements import Requirement
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
payload = json.load(sys.stdin)
problems = []
for line in payload['requirements'].splitlines():
    line = line.strip()
    if not line or line.startswith('#'):
        continue
    try:
        requirement = Requirement(line)
        if requirement.marker and not requirement.marker.evaluate():
            continue
        if requirement.url:
            problems.append(requirement.name + ': direct URL requires explicit installation')
            continue
        if not requirement.specifier.contains(metadata.version(requirement.name), prereleases=True):
            problems.append(requirement.name + ': locked version differs')
    except Exception:
        problems.append(line.split(';')[0] + ': missing or unverifiable')
for name, version in payload['torch'].items():
    try:
        if metadata.version(name).split('+')[0] != version:
            problems.append(name + ': locked version differs')
    except metadata.PackageNotFoundError:
        problems.append(name + ': missing')
try:
    print('Dependency probe: importing torch...', file=sys.stderr, flush=True)
    import torch
    print('Dependency probe: torch import OK', file=sys.stderr, flush=True)
    build = payload['build']
    if build == 'cpu' and torch.version.cuda is not None:
        problems.append('CPU wheel requested but CUDA wheel installed')
    elif build.startswith('cu') and build[2:].isdigit():
        expected = build[2:-1] + '.' + build[-1]
        if torch.version.cuda != expected:
            problems.append('CUDA wheel build differs')
except Exception:
    problems.append('torch import failed')
print(json.dumps(problems))
faulthandler.cancel_dump_traceback_later()
"""


def dependency_check(command, *, label: str, **kwargs):
    """Bound validation subprocesses; a timeout is not a dependency mismatch."""
    print(label, flush=True)
    try:
        return subprocess.run(command, timeout=120, **kwargs)
    except subprocess.TimeoutExpired as exc:
        detail = exc.stderr or exc.stdout or ""
        if isinstance(detail, bytes):
            detail = detail.decode("utf-8", errors="replace")
        raise RuntimeError(
            f"{label} timed out after 120 seconds. No dependencies were installed. "
            "Do not enable dependency installation to bypass this timeout.\n" + detail
        ) from exc


def probe_dependencies(state: dict) -> list[str]:
    """Compare the installed packages and the torch build with deploy/constraints.txt."""
    from urllib.parse import urlparse

    project, python = Path(state["project"]), state["python"]
    installer = runpy.run_path(str(project / "deploy/install.py"))
    constraints = (project / "deploy/constraints.txt").read_text(encoding="utf-8")
    payload = dict(
        requirements=installer["application_requirements"](constraints),
        torch=installer["torch_pins"](constraints),
        build=urlparse(state["torch_index"]).path.rstrip("/").split("/")[-1],
    )
    probe = dependency_check(
        [python, "-c", PROBE],
        label="Checking installed packages and torch import (120 s timeout)...",
        cwd=project,
        env=runtime_environment(state),
        input=json.dumps(payload),
        text=True,
        capture_output=True,
    )
    if probe.returncode:
        return ["Dependency validation failed; run explicit dependency setup"]
    try:
        problems = json.loads(probe.stdout)
    except ValueError:
        return ["Dependency probe output invalid; inspect the environment before updating"]
    checked = dependency_check(
        [python, "-m", "pip", "check"],
        label="Checking dependency conflicts...",
        env=runtime_environment(state),
        capture_output=True,
        text=True,
    )
    if checked.returncode:
        problems.append("pip check found dependency conflicts")
    return problems


def prepare(
    archive_path,
    root,
    *,
    existing_python=None,
    install_dependencies: bool = False,
    torch_index: str = DEFAULT_TORCH_INDEX,
) -> dict:
    """Extract a release and make the environment match it. Code-only updates run ZERO pip installs.

    ``existing_python`` adopts a previously working venv without moving it; otherwise one stable
    ``.runtime/venv`` is created on the first run with ``install_dependencies=True``.
    """
    root = Path(root).resolve()
    release, manifest = extract_release(archive_path, root)
    runtime = root / ".runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    state_file = runtime / STATE_NAME
    previous = json.loads(state_file.read_text()) if state_file.exists() else {}
    # Do NOT resolve the venv's python symlink to its base interpreter: invoking
    # the symlink path is what selects pyvenv.cfg and the virtual environment.
    python = Path(os.path.abspath(existing_python or previous.get("python") or runtime / "venv/bin/python"))
    state = dict(
        root=str(root),
        project=str(release),
        python=str(python),
        release=manifest["release"],
        env_file=str(runtime / ".env"),
        model_cache=previous.get("model_cache", os.environ.get("HF_HOME", str(runtime / "huggingface"))),
        torch_index=torch_index,
        lock=str(runtime / "dependencies.lock"),
        log=str(runtime / "worker.log"),
    )
    with environment_lock(state["lock"], exclusive=install_dependencies):
        if not python.exists():
            if not install_dependencies:
                raise RuntimeError("No runtime yet: rerun with --install-dependencies once")
            if list(sys.version_info[:2]) not in SUPPORTED_PYTHON:
                raise RuntimeError("Initial setup requires Python 3.12 or 3.13")
            subprocess.run([sys.executable, "-m", "venv", str(python.parent.parent)], check=True)
        interpreter = json.loads(
            subprocess.check_output(
                [
                    str(python),
                    "-c",
                    "import json,sys,platform;print(json.dumps(dict(python=list(sys.version_info[:2]),"
                    "platform=sys.platform,machine=platform.machine(),venv=sys.prefix!=sys.base_prefix)))",
                ],
                text=True,
            )
        )
        if not interpreter.pop("venv") or interpreter["python"] not in SUPPORTED_PYTHON:
            raise RuntimeError("Select a supported Python 3.12/3.13 virtual environment")
        fingerprint = dependency_fingerprint(state["project"], torch_index, interpreter)
        stamp_file = python.parent.parent / "flockform-dependencies.json"
        stamp = json.loads(stamp_file.read_text()) if stamp_file.exists() else {}
        # Both first adoption and subsequent updates verify the actual installed
        # versions/build; a stale marker cannot hide manual pip modifications.
        problems = probe_dependencies(state)
        if problems or (stamp and stamp.get("fingerprint") != fingerprint):
            if not install_dependencies:
                detail = "; ".join(problems[:5]) or "Dependency constraints/metadata changed"
                raise RuntimeError(detail + ". Stop workers, then use --install-dependencies.")
            env = runtime_environment(state)
            pip = subprocess.run([str(python), "-m", "pip", "--version"], env=env, capture_output=True, text=True)
            if pip.returncode:
                subprocess.run([str(python), "-m", "ensurepip", "--upgrade"], env=env, check=True)
            subprocess.run(
                [str(python), str(Path(state["project"]) / "deploy/install.py")],
                cwd=state["project"],
                env=env,
                check=True,
            )
            problems = probe_dependencies(state)
            if problems:
                raise RuntimeError("Installed environment failed validation: " + "; ".join(problems[:5]))
            print("Dependencies installed/updated; future code-only updates skip installation.")
        else:
            print("Existing dependencies verified; no pip installs or environment recreation.")
        atomic_json(stamp_file, dict(fingerprint=fingerprint, interpreter=interpreter))
        verification = (
            "import flockform.crawler, flockform; from pathlib import Path;"
            f"assert Path(flockform.__file__).resolve().is_relative_to(Path({state['project']!r}).resolve()),"
            ' "Wrong source imports";'
            'print("Current release imports verified")'
        )
        subprocess.run(
            [str(python), "-c", verification], cwd=state["project"], env=runtime_environment(state), check=True
        )
        atomic_json(state_file, state)
    print("Release ready:", state["project"])
    print("No mapping or worker was started.")
    return state


def cli_command(state: dict, *arguments: str) -> list[str]:
    """Command line for any ``flockform-crawl`` subcommand in this environment.

    The launcher holds a shared environment lock for the whole lifetime of the process, so
    ``prepare --install-dependencies`` cannot change the packages of a running worker.
    """
    launcher = """
import fcntl, sys, os
from pathlib import Path
project = sys.argv.pop(1)
sys.path[:0] = [project]
os.environ['PYTHONPATH'] = os.pathsep.join([project] + ([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH') else []))
os.environ.setdefault('HF_HOME', sys.argv.pop(1))
from dotenv import load_dotenv
guard = open(sys.argv.pop(1), 'a')
fcntl.flock(guard, fcntl.LOCK_SH | fcntl.LOCK_NB)
load_dotenv(sys.argv.pop(1), override=False)
from flockform.crawler.cli import main
main()
"""
    return [
        state["python"],
        "-u",
        "-c",
        launcher,
        state["project"],
        state["model_cache"],
        state["lock"],
        state["env_file"],
        *arguments,
    ]


def _run_json(state: dict, command: list[str], env: dict) -> dict:
    """Run a command inside the release directory and parse its stdout as JSON."""
    return json.loads(subprocess.check_output(command, cwd=state["project"], env=env, text=True))


def map_area(state: dict, profile: str, *, refresh: bool = False, env: dict | None = None) -> str:
    """EXPLICIT mapping operation; never called by prepare(). Uses the Mapillary API and the database."""
    env = dict(env) if env is not None else runtime_environment(state)
    if refresh:
        subprocess.run(cli_command(state, "init"), cwd=state["project"], env=env, check=True)
        register = """
import sys
from dotenv import load_dotenv
load_dotenv(sys.argv[1], override=False)
from flockform.crawler.config import load
from flockform.crawler.discovery.mapping import register
print(register(load(sys.argv[2]), refresh=True))
"""
        area_id = subprocess.check_output(
            [state["python"], "-c", register, state["env_file"], profile], cwd=state["project"], env=env, text=True
        ).strip()
        subprocess.run(
            cli_command(state, "map", "--area", area_id, "--max-tasks", "0"), cwd=state["project"], env=env, check=True
        )
        report = _run_json(state, cli_command(state, "status", "--area", area_id, "--json"), env)
        if not report["areas"] or report["areas"][0]["status"] != "ready":
            raise RuntimeError("Mapping incomplete; resume with map --area " + area_id)
        print("Additive refresh mapping ready:", area_id)
        return area_id
    identify = """
import sys
from flockform import config_path
from flockform.crawler.config import load
from flockform.crawler.discovery.mapping import key
cfg = load(sys.argv[1])
print(key(dict(config=cfg.model_dump(mode='json'),
               avg_yaml=config_path().read_text(encoding='utf-8'))))
"""
    area_id = subprocess.check_output(
        [state["python"], "-c", identify, profile], cwd=state["project"], env=env, text=True
    ).strip()
    subprocess.run(
        cli_command(state, "map", "--config", profile, "--max-tasks", "0"), cwd=state["project"], env=env, check=True
    )
    report = _run_json(state, cli_command(state, "status", "--area", area_id, "--json"), env)
    if not report["areas"] or report["areas"][0]["status"] != "ready":
        raise RuntimeError("Mapping incomplete; rerun the map command to resume")
    print("Mapping ready:", area_id)
    return area_id


def worker_file(state: dict) -> Path:
    """JSON file that records the PID of the background worker."""
    return Path(state["root"]) / ".runtime/worker.json"


def worker_pid(state: dict) -> int | None:
    """PID of the background worker started by ``start``, or None when it is not running."""
    path = worker_file(state)
    if not path.exists():
        return None
    pid = json.loads(path.read_text())["pid"]
    try:
        os.kill(pid, 0)
    except OSError:
        return None
    return pid


def start_worker(state: dict, area_id: str, *, device: str | None = None, extra=()) -> int:
    """Launch ``flockform-crawl worker`` in the background; refuses to start a second one."""
    if (pid := worker_pid(state)) is not None:
        raise RuntimeError(f"A worker is already running (PID {pid}); run stop first")
    arguments = ["worker", "--area", area_id, *(["--device", device] if device else []), *extra]
    log_path = Path(state["log"])
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"--- worker start: area={area_id} device={device or 'saved'} ---\n")
        log.flush()
        process = subprocess.Popen(
            cli_command(state, *arguments),
            cwd=state["project"],
            env={**runtime_environment(state), "PYTHONUNBUFFERED": "1"},
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    atomic_json(worker_file(state), dict(pid=process.pid, area_id=area_id, log=str(log_path)))
    print(f"Worker started: PID {process.pid}, log {log_path}")
    return process.pid


def stop_worker(state: dict, *, timeout: float = 300) -> None:
    """Ask the worker to stop (SIGTERM: no new claims, in-flight work is saved) and wait for it."""
    pid = worker_pid(state)
    if pid is None:
        print("No worker running.")
        return
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while worker_pid(state) is not None:
        if time.monotonic() > deadline:
            raise RuntimeError("Worker is still draining; check the log and run stop again. It was not killed.")
        time.sleep(2)
    print("Worker stopped.")


def load_state(root: str | Path) -> dict:
    """Read the state written by ``prepare``; exit with a hint when nothing was prepared yet."""
    path = Path(root).expanduser().resolve() / ".runtime" / STATE_NAME
    if not path.exists():
        raise SystemExit(f"No prepared release under {path.parent.parent}; run prepare first")
    return json.loads(path.read_text())


def resolve_profile(profile: str) -> str:
    """A path that exists relative to the current directory wins; otherwise it is relative to the release."""
    candidate = Path(profile).expanduser()
    return str(candidate.resolve()) if candidate.exists() else profile


def build_parser() -> argparse.ArgumentParser:
    """Command line: prepare, map, start, status and stop."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=DEFAULT_ROOT, help=f"host directory (default: {DEFAULT_ROOT})")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_cmd = commands.add_parser("prepare", help="extract a bundle and verify or install dependencies")
    prepare_cmd.add_argument("--bundle", required=True, help="zip from deploy/build_bundle.py")
    prepare_cmd.add_argument(
        "--install-dependencies", action="store_true", help="create/update the venv (workers stopped)"
    )
    prepare_cmd.add_argument("--python", help="adopt an existing virtual environment's interpreter")
    prepare_cmd.add_argument("--torch-index", default=DEFAULT_TORCH_INDEX, help="torch wheel index (cpu or cuXXX)")
    map_cmd = commands.add_parser("map", help="map an area (Mapillary API + database), without starting a worker")
    map_cmd.add_argument("--profile", required=True, help="area YAML, e.g. areas/berlin-ring.yaml")
    map_cmd.add_argument("--refresh", action="store_true", help="additive refresh of an already mapped area")
    start_cmd = commands.add_parser("start", help="start a background worker")
    start_cmd.add_argument("--area", required=True, help="area ID printed by map")
    start_cmd.add_argument("--device", choices=["cpu", "cuda", "auto"], help="override the saved device policy")
    start_cmd.add_argument(
        "worker_args", nargs=argparse.REMAINDER, help="extra worker flags after --, e.g. -- --timings"
    )
    status_cmd = commands.add_parser("status", help="show the release, the worker and database progress")
    status_cmd.add_argument("--area")
    commands.add_parser("stop", help="gracefully stop the background worker")
    return parser


def main(argv=None) -> None:
    """Dispatch the selected subcommand."""
    args = build_parser().parse_args(argv)
    root = Path(args.root).expanduser()
    if args.command == "prepare":
        prepare(
            args.bundle,
            root,
            existing_python=args.python,
            install_dependencies=args.install_dependencies,
            torch_index=args.torch_index,
        )
        return
    state = load_state(root)
    if args.command == "map":
        map_area(state, resolve_profile(args.profile), refresh=args.refresh)
    elif args.command == "start":
        extra = [a for a in args.worker_args if a != "--"]
        start_worker(state, args.area, device=args.device, extra=extra)
    elif args.command == "stop":
        stop_worker(state)
    elif args.command == "status":
        pid = worker_pid(state)
        print(f"Release: {state['release'][:12]}  ({state['project']})")
        print(f"Worker: {'running, PID ' + str(pid) if pid else 'not running'}  log: {state['log']}")
        command = cli_command(state, "status", *(["--area", args.area] if args.area else []))
        result = subprocess.run(command, cwd=state["project"], env=runtime_environment(state))
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
